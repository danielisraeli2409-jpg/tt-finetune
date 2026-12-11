"""Checkpoint-bound continuation of the same Native numerical engine."""
from pathlib import Path
from copy import deepcopy
from hashlib import sha256
import json

from .native_input_tape import digest


def checkpoint_identity(path, *, accumulation):
    import torch
    path=Path(path).expanduser().absolute()
    if path.is_dir():path=path/"checkpoints/final_model.pth" if (path/"checkpoints/final_model.pth").is_file() else path/"final_model.pth"
    before=digest(path)
    payload=torch.load(path,map_location="cpu",weights_only=False)
    if digest(path)!=before:raise ValueError("Resume checkpoint changed while reading")
    step=payload.get("step")
    state=payload.get("optimizer_state_dict") or {}
    typed=('native_typed_terminal_layout'in payload or 'optimizer_state_lanes'in state)
    if typed:
        if path.is_symlink():raise ValueError('Typed resume checkpoint cannot redirect to a different authority')
        from .dense_mixed_lane_update import MixedLaneTerminalLayout
        from .native_typed_checkpoint import validate_typed_checkpoint
        terminal=MixedLaneTerminalLayout.from_document(payload.get('native_typed_terminal_layout'))
        states,payload=validate_typed_checkpoint(payload,terminal_layout=terminal)
        if digest(path)!=before:raise ValueError('Typed resume checkpoint changed while validating physical words')
        trainer=payload['metrics']['trainer_state'];micro=trainer['micro_step']
        data=trainer.get('prepared_data')
        if (not isinstance(data,dict)or data.get('schema')!='tt-native-prepared-data-v1'
                or data.get('completed_optimizer_updates')!=step
                or data.get('completed_microbatches')!=micro):
            raise ValueError('Typed Native resume requires the exact saved data/update/microbatch boundary')
        manifest=terminal.document()
        identity = dict(checkpoint=dict(path=str(path),sha256=before),initial_optimizer_step=step,
            initial_micro_step=micro,prepared_data=deepcopy(data),
            typed_optimizer_layout=dict(schema=manifest['schema'],source_identity=manifest['source_identity'],
                                        terminal_layout_sha256=manifest['sha256']),
            physical_optimizer_lanes=[dict(lane=lane['lane'],tensor_key=lane['tensor_key'],dtype=lane['dtype'],
                shape=lane['shape'],sha256=state['optimizer_state_lane_sha256'][lane['tensor_key']])for lane in manifest['lanes']],
            dropout_state=deepcopy(state.get('dense_dropout_state')))
        if 'native_packed_resume_digest' in state:
            identity['native_packed_resume_digest'] = state['native_packed_resume_digest']
        return identity
    tensor=state.get("optimizer_state")
    trainer=payload.get("metrics",{}).get("trainer_state",{})
    micro=trainer.get("micro_step",step if accumulation==1 else None)
    if (type(step)is not int or step<=0 or type(micro)is not int or micro<step
            or state.get("optimizer_step")!=step or state.get("learning_rate_index")!=step
            or not isinstance(tensor,torch.Tensor) or tensor.dtype not in(torch.bfloat16,torch.float32)
            or tensor.ndim!=2 or tensor.shape[1]!=32 or tensor.shape[0]%96):
        raise ValueError("Resume requires complete physical AdamW state and exact update/microbatch clocks")
    if tensor.dtype==torch.float32:
        from .native_state_dtype import source_state_precision
        precision=source_state_precision(dict(state_dtype='torch.float32',state_itemsize=4,
            state_data_type_enum=0,state_tile_page_bytes=4096))
        if state.get('native_state_precision')!=precision or tensor.shape[0]%768:
            raise ValueError('FP32 resume requires its explicit source precision and full bank-aligned state')
    data=trainer.get("prepared_data")
    if not isinstance(data,dict) or data.get("schema")!="tt-native-prepared-data-v1":
        raise ValueError("Native resume requires its saved prepared-data cursor")
    if "completed_optimizer_updates"in data and data["completed_optimizer_updates"]!=step:
        raise ValueError("Resume data optimizer clock differs from saved physical state")
    if "completed_microbatches"in data and data["completed_microbatches"]!=micro:
        raise ValueError("Resume data microbatch clock differs from saved stochastic clock")
    if state.get("completed_micro_steps",step if accumulation==1 else None)!=micro:
        raise ValueError("Resume optimizer and trainer microbatch clocks differ")
    identity = dict(checkpoint=dict(path=str(path),sha256=before),initial_optimizer_step=step,
        initial_micro_step=micro,prepared_data=deepcopy(data),
        physical_optimizer_shape=list(tensor.shape),physical_optimizer_dtype="FP32"if tensor.dtype==torch.float32 else"BF16",
        dropout_state=deepcopy(state.get("dense_dropout_state")))
    if "native_packed_resume_digest" in state:
        identity["native_packed_resume_digest"] = state["native_packed_resume_digest"]
    return identity


def prepare_resume_request(trainer,resume):
    from .native_launch import launch_profile
    if trainer._backend_name=="blackhole_xla" or launch_profile(trainer.args)is None:return resume
    previous=getattr(trainer.data_config,"_native_resume_identity",None)
    identity=(checkpoint_identity(trainer.args.output_dir if resume is True else resume,
        accumulation=trainer.args.gradient_accumulation_steps) if resume else None)
    if identity and trainer.args.max_steps is not None and identity["initial_optimizer_step"]>=trainer.args.max_steps:
        raise ValueError("Resume checkpoint already reached the requested training horizon")
    if identity!=previous:
        object.__setattr__(trainer.data_config,"_native_resume_identity",identity)
        trainer._prepared_for_engine=False;trainer._native_binding=None;trainer._backend=None
    return identity["checkpoint"]["path"] if identity else False


def validate_resume(identity):
    if identity is not None and digest(identity["checkpoint"]["path"])!=identity["checkpoint"]["sha256"]:
        raise ValueError("Native resume checkpoint changed after selection")
    return identity


def direct_packed_resume_digest(*, layout, compiler_options, request, learning_rates=None):
    """Seal the packed lanes and invocation-independent numerical inputs."""
    model_config = dict(request["model_config"])
    model_config.pop("model_name")
    fields = ("learning_rate", "weight_decay", "adam_beta1", "adam_beta2",
              "adam_epsilon", "max_grad_norm", "gradient_accumulation_steps",
              "lr_scheduler_type", "optim")
    payload = dict(schema="DIRECT_FIXED_PACKED_ADAMW_RESUME_V1",
        model_config=model_config, model_files=request["checkpoint_files"],
        geometry=request["geometry"], layout=layout, compiler_options=compiler_options,
        training={name: request["training"][name] for name in fields})
    selected_adapter = request.get("selected_adapter")
    if selected_adapter is not None:
        root = Path(model_config.pop("initial_adapter_path"))
        payload["selected_adapter_files"] = {
            str(Path(path).relative_to(root)): digest
            for path, digest in selected_adapter["files"].items()
        }
    training = request["training"]
    if training.get("gradient_checkpointing"):
        payload["gradient_checkpointing"] = True
    if training["lr_scheduler_type"] != "constant" or training["warmup_steps"] or training["warmup_ratio"]:
        if learning_rates is None or len(learning_rates) != training["max_steps"]:
            raise ValueError("Direct scheduled resume needs its exact optimizer rate sequence")
        payload["learning_rate_schedule"] = dict(values=learning_rates, warmup_steps=training["warmup_steps"],
                                                 warmup_ratio=training["warmup_ratio"])
    if payload["training"]["optim"] not in ("adamw_torch", "adamw"):
        raise ValueError("Direct resume requires the original AdamW optimizer")

    def seal(optimizer_name):
        payload["training"]["optim"] = optimizer_name
        return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                 allow_nan=False).encode()).hexdigest()

    canonical = seal("adamw_torch")
    resume = request.get("resume")
    if resume is not None:
        recorded = resume["native_packed_resume_digest"]
        # Preserve an existing checkpoint's identity only when every sealed
        # input matches under the previous spelling of the same optimizer.
        if recorded != canonical and recorded == seal("adamw"):
            return recorded
    return canonical


def load_direct_packed_state(identity, *, expected_dtype="BF16", accumulation=1, expected_micro_step=None):
    """Return exact signed checkpoint words for the original initializer."""
    import torch

    dtypes = {"BF16": torch.bfloat16, "FP32": torch.float32}
    if expected_dtype not in dtypes or identity.get("physical_optimizer_dtype") != expected_dtype:
        raise ValueError("Direct resume checkpoint precision differs from the optimizer contract")
    validate_resume(identity)
    state = torch.load(identity["checkpoint"]["path"], map_location="cpu",
                       weights_only=True)["optimizer_state_dict"]
    validate_resume(identity)
    tensor = state["optimizer_state"]
    step = identity["initial_optimizer_step"]
    micro = identity["initial_micro_step"]
    expected = step * accumulation if expected_micro_step is None else expected_micro_step
    if (state.get("native_packed_resume_digest") != identity["native_packed_resume_digest"]
            or state["optimizer_step"] != step or state["learning_rate_index"] != step
            or not step <= micro <= step * accumulation or micro != expected
            or state["completed_micro_steps"] != micro
            or list(tensor.shape) != identity["physical_optimizer_shape"]
            or tensor.dtype != dtypes[expected_dtype] or not tensor.is_contiguous()
            or not bool(tensor.isfinite().all())):
        raise ValueError(f"Direct resume requires the complete saved {expected_dtype} parameters and AdamW moments")
    if expected_dtype == "FP32":
        from .native_state_dtype import source_state_precision

        precision = source_state_precision(dict(state_dtype="torch.float32", state_itemsize=4,
            state_data_type_enum=0, state_tile_page_bytes=4096))
        if state.get("native_state_precision") != precision or tensor.shape[0] % 768:
            raise ValueError("Direct FP32 resume requires the source-sealed bank-aligned state")
    return tensor


def load_direct_typed_state(identity, *, accumulation, expected_micro_step):
    """Restore the exact typed checkpoint words for symbolic initialization."""
    import torch
    from .dense_mixed_lane_update import MixedLaneTerminalLayout
    from .native_typed_checkpoint import validate_typed_checkpoint

    validate_resume(identity)
    payload = torch.load(identity["checkpoint"]["path"], map_location="cpu", weights_only=True)
    terminal = MixedLaneTerminalLayout.from_document(payload["native_typed_terminal_layout"])
    states, _ = validate_typed_checkpoint(payload, terminal_layout=terminal)
    validate_resume(identity)
    manifest = terminal.document()
    metadata = payload["optimizer_state_dict"]
    expected_lanes = [
        dict(lane=lane["lane"], tensor_key=lane["tensor_key"], dtype=lane["dtype"], shape=lane["shape"],
             sha256=metadata["optimizer_state_lane_sha256"][lane["tensor_key"]])
        for lane in manifest["lanes"]
    ]
    step = identity["initial_optimizer_step"]
    micro = identity["initial_micro_step"]
    if (payload["step"] != step or metadata["completed_micro_steps"] != micro
            or micro != expected_micro_step or not step <= micro <= step * accumulation
            or metadata.get("dense_dropout_state") != identity["dropout_state"]
            or metadata.get("native_packed_resume_digest") != identity["native_packed_resume_digest"]
            or identity["physical_optimizer_lanes"] != expected_lanes
            or identity["typed_optimizer_layout"] != dict(schema=manifest["schema"],
                source_identity=manifest["source_identity"], terminal_layout_sha256=manifest["sha256"])):
        raise ValueError("Direct typed resume differs from its sealed lanes or completed clocks")
    return states
