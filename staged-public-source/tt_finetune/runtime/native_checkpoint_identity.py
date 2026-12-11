"""Resolve mutable checkpoint names before preparing data or selecting code."""
from dataclasses import replace
from pathlib import Path
import re
from types import SimpleNamespace

from .native_input_tape import digest


def local_checkpoint_files(model, *, logical_paths=False):
    directory = Path(model.name_or_path).expanduser()
    if not directory.is_dir():
        return {}
    # Standard pretrained files, including shard indexes and trusted local
    # modeling code. Outputs outside the checkpoint directory are not scanned.
    suffixes = {'.safetensors', '.json', '.model', '.txt', '.tiktoken', '.jinja'}
    files = [p for p in directory.rglob('*') if p.is_file() and (
        p.suffix in suffixes or p.name.startswith('pytorch_model') and p.suffix == '.bin'
        or model.trust_remote_code and p.suffix == '.py')]
    return {str(path.relative_to(directory) if logical_paths else path.resolve()): digest(path)
            for path in sorted(files)}



def selected_adapter_identity(model):
    """Identity of the selected PEFT slot, including its consumed file roster."""
    import json
    if not model.adapter_path:
        return None
    directory=Path(model.adapter_path).expanduser().absolute()
    if not directory.is_dir():
        raise ValueError("Selected adapter must resolve to one local immutable snapshot")
    if (getattr(getattr(model,'adapter_config',None),'adapter_type',None)=='token_rows'
            or (directory/'token_row_config.json').is_file()):
        if (directory/'adapter_config.json').exists():
            raise ValueError('Selected artifact ambiguously contains both PEFT and token-row metadata')
        names={"token_row_config.json","token_row_model.safetensors","token_contract.json"}
        files={str(directory/name):digest(directory/name)for name in sorted(names)if(directory/name).is_file()}
        if len(files)!=len(names):raise ValueError("Selected token-row adapter lacks its exact saved source artifacts")
        resolved={name:str(Path(name).resolve(strict=True))for name in files}
        return dict(requested_name=model.adapter_name,materialized_name="token_rows",
            requested_path=model.adapter_requested_path or model.adapter_path,adapter_revision=model.adapter_revision,
            resolved_path=str(directory),files=files,resolved_files=resolved,kind="SOURCE_EXACT_COMPACT_TOKEN_ROWS_V1")
    names={"adapter_config.json","adapter_model.safetensors","adapter_model.bin",
           "adapter_model.safetensors.index.json","adapter_model.bin.index.json",
           "tt_finetune_training.json","tt_sparse_moe_config.json"}
    for index in ("adapter_model.safetensors.index.json","adapter_model.bin.index.json"):
        path=directory/index
        if path.is_file():names.update(json.loads(path.read_text()).get("weight_map",{}).values())
    extension=directory/"tt_sparse_moe_config.json"
    if extension.is_file():
        weights=json.loads(extension.read_text()).get("extension_weights","tt_sparse_moe_adapter.safetensors")
        if weights:names.add(weights)
    files={};resolved={}
    for name in sorted(names):
        relative=Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Selected adapter file escapes its declared directory")
        path=directory/relative
        if path.is_file():files[str(path)]=digest(path);resolved[str(path)]=str(path.resolve(strict=True))
    if str(directory/"adapter_config.json")not in files:
        raise ValueError("Selected adapter is missing its PEFT metadata")
    return dict(requested_name=model.adapter_name,materialized_name="default",
        requested_path=model.adapter_requested_path or model.adapter_path,
        resolved_path=str(directory),adapter_revision=model.adapter_revision,
        files=files,resolved_files=resolved)


def verify_selected_adapter_identity(expected):
    """Verify that the selected artifact still resolves to the same files and bytes."""
    current = selected_adapter_identity(SimpleNamespace(
        adapter_path=expected["resolved_path"], adapter_name=expected["requested_name"],
        adapter_requested_path=expected["requested_path"], adapter_revision=expected["adapter_revision"]))
    if current != expected:
        raise ValueError("Native selected adapter contents or file roster changed")


def pin_trainer_checkpoint(trainer, *, resolve_snapshot=False):
    from .native_launch import launch_profile
    if trainer._backend_name == 'blackhole_xla':
        return
    profile = launch_profile(trainer.args)
    if profile is None:
        return
    model = trainer.model
    local_model = Path(model.name_or_path).expanduser().is_dir()
    pinned = re.fullmatch('[0-9a-fA-F]{40}', model.revision or '') is not None
    if not resolve_snapshot and (local_model or pinned):
        return
    from .native_source_capture import pinned_checkpoint
    checkpoint, revision = pinned_checkpoint(model, profile, require_weights=resolve_snapshot)
    if not local_model and not re.fullmatch('[0-9a-fA-F]{40}', revision or ''):
        raise ValueError('Native checkpoint resolution did not produce an immutable Hub commit')
    if not local_model and revision != model.revision:
        from ..model import _replace_plan
        trainer.model = _replace_plan(model, revision=revision)
        # A separately selected tokenizer keeps its own saved identity/revision.
        if trainer._worker_tokenizer is None:
            trainer.tokenizer = replace(trainer.tokenizer, revision=revision)
    if resolve_snapshot:
        return checkpoint, revision
