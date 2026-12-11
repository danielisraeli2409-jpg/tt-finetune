"""Verify the existing token-row fixture through the Direct HOST preparation."""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def read(path):
    return json.loads(path.read_bytes())


def fixture_request(reference, dataset, *, output_dir):
    from native_engine.request import TrainingRequest
    from tt_finetune import DataConfig, FastTTModel, TokenRowsConfig, TrainingArguments

    binding = read(reference / "training/NATIVE_BINDING.json")
    request = binding["request"]
    model = FastTTModel.from_pretrained(
        request["model"]["name_or_path"], dtype=request["model"]["dtype"],
        max_seq_length=request["training"]["max_seq_length"])
    args = TrainingArguments(output_dir=str(output_dir), max_steps=binding["planned_optimizer_steps"],
                             **request["training"])
    adapter = TokenRowsConfig.from_object(request["adapter"])
    return TrainingRequest(model=model, args=args, adapter_config=adapter,
                           data_config=DataConfig(**request["data"]), train_dataset=read(dataset))


def check(reference, dataset, directory):
    import torch
    from blacksmith.experiments.torch.qwen.configs import TrainingConfig
    from blacksmith.models.torch.huggingface.hf_models import get_model
    from blacksmith.tools.reproducibility_manager import ReproducibilityManager
    from native_engine.direct_fit import direct_request
    from native_engine.direct_preparation import _configure_dense_source_inputs, _prepare_token_row_sdk_repairs
    from native_engine.request import RequestContext, prepare_context_data
    from tt_finetune._runtime_bootstrap import bundled_site_packages
    from tt_finetune.runtime.dense_trainable_bridge import collect_dense_module_state, pack_dense_module_state
    from tt_finetune.runtime.native_optimizer_inputs import direct_optimizer_uses_typed_inputs
    from tt_finetune.runtime.native_qualified_sdk_repairs import validate
    from tt_finetune.runtime.native_source_capture import _source_frame
    from tt_finetune.runtime.native_token_rows import validate_token_row_roster
    from tt_finetune.runtime.public_attention_memory_policy import public_native_attention_memory_scope

    request = fixture_request(reference, dataset, output_dir=directory)
    context = RequestContext(request)
    plan = prepare_context_data(context, stop_after=2)
    capture = Path(read(reference / "SOURCE_REUSE.json")["original_capture"])
    original = read(capture / "request.json")
    original_frames = torch.load(original["batches"], map_location="cpu", weights_only=True)
    with plan.batches(epoch=0) as batches:
        for expected in original_frames[:2]:
            frame = _source_frame(next(batches), plan, ())
            assert frame.keys() == expected.keys()
            assert all(torch.equal(frame[name], expected[name]) for name in frame)
    program = read(reference / "training/PROGRAM.json")
    declines = []
    selection = direct_request(context, plan, resume=False, declines=declines)
    assert selection is not None, [item.to_dict() for item in declines]
    _, configuration, geometry, *_ = selection
    assert geometry == program["geometry"] and geometry["R"] is None
    config = TrainingConfig(**configuration)
    assert direct_optimizer_uses_typed_inputs(
        context.args, adapter_type=config.adapter_type, use_dora=config.lora_use_dora,
        lora_plus_ratio=config.lora_plus_lr_ratio, lora_dropout=config.lora_dropout)
    for changed in (replace(request, args=replace(request.args, max_grad_norm=1.0)),
                    replace(request, adapter_config=replace(request.adapter_config, token_row_mode="output_tied"))):
        declines = []
        assert direct_request(RequestContext(changed), plan, resume=False, declines=declines) is None
        assert declines[0].stage == "token_row_training"
    assert direct_request(context, plan, resume=True) is None

    ReproducibilityManager(config).setup()
    assert _configure_dense_source_inputs(config) == (False, True, False)
    with public_native_attention_memory_scope(config):
        model = get_model(config, torch.device("cpu"), compile_model=False)
    assert model._tt_public_resident_admission.admitted
    assert model._tt_architecture_report.plan.adapter_kind == "modules"
    canonical = collect_dense_module_state(model, allow_projection_expressions=model._tt_dense_projection_expressions)
    validate_token_row_roster(model, canonical)
    assert canonical.compact_bf16_joint_endpoints
    packed = pack_dense_module_state(canonical, sequence_length=geometry["S"], batch_size=geometry["B"])
    state = packed.logical_state()
    assert packed.abi_version == "typed_matrix_parameters_v1"
    assert [dict(name=name, shape=list(tensor.shape), dtype=str(tensor.dtype), semantic_role="module_parameter")
            for name, tensor in state.items()] == program["adapter_geometry"]["parameters"]
    assert all(torch.count_nonzero(tensor).item() == 0 for tensor in state.values())

    binding = _prepare_token_row_sdk_repairs(model, config, directory,
                                             sdk_root=bundled_site_packages() / "pjrt_plugin_tt")
    original_repair = read(capture / "SOURCE_SDK_REPAIR_REQUIREMENTS.json")
    actual_repair = validate(binding)
    assert read(Path(actual_repair["observation"]["path"]))["topology"] == original_repair["topology"]
    assert actual_repair["selection"] == original_repair["selection"]
    print("Token-row Direct HOST proof matched two physical inputs, rankless BF16 roots and SDK repair.",
          flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("dataset", type=Path)
    options = parser.parse_args()
    if Path("/dev/tenstorrent").exists():
        raise RuntimeError("Run this HOST verification with Blackhole devices hidden")
    with TemporaryDirectory(prefix="tt-token-row-verification-") as temporary:
        check(options.reference, options.dataset, Path(temporary))
