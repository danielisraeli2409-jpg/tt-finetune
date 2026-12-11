"""Lazy public appended-row plans and source-exact inference reload."""
from pathlib import Path
import hashlib
import json


def token_contract(path):
    path=Path(path).expanduser().absolute()
    raw=path.read_bytes();value=json.loads(raw)
    base=value.get('base_vocab_size');full=value.get('foundation_vocab_size')
    interval=value.get('added_token_interval')
    extra={}
    if interval is not None:
        if not isinstance(interval,dict)or interval.get('contract')!='SOURCE_EXACT_ADDED_TOKEN_INTERVAL_V2':
            raise ValueError('Added-token interval has no explicit source boundary contract')
        begin=interval.get('start');end=interval.get('end');original=interval.get('original_model_vocab_size')
        if (any(type(item)is not int for item in(begin,end,original,full,base))
                or not 0<begin<end or end!=full or original!=base or original<begin
                or value.get('base_tokenizer_size')!=begin or value.get('new_token_count')!=end-begin
                or interval.get('token_ids')!=list(range(begin,end))
                or sorted(item.get('token_id',-1)for item in value.get('new_tokens',[])if isinstance(item,dict))!=list(range(begin,end))):
            raise ValueError('Added-token interval differs from actual original tokenizer IDs/model rows')
        base=begin
        extra=dict(added_token_interval_contract=interval['contract'],original_model_vocab_size=original)
    if type(base)is not int or type(full)is not int or not 0<base<full:
        raise ValueError('Token-row contract needs exact positive original/appended vocabulary boundaries')
    return dict(path=str(path),sha256=hashlib.sha256(raw).hexdigest(),base_vocab_size=base,
        foundation_vocab_size=full,new_token_count=full-base,**extra)


def token_row_training_model(model,*,token_contract_path,token_row_mode='joint',adapter_path=None):
    """Return a lazy Native plan for compact appended rows, without LoRA.

    The foundation must already contain the correctly initialized appended
    tokens. This preserves the existing base-plus-delta source expression;
    it does not turn selected-row training into full embedding training.
    """
    from .config import TokenRowsConfig
    from .model import BlackholeModel,_replace_plan
    if not isinstance(model,BlackholeModel)or model.adapter_config is not None:
        raise ValueError('Token-row training starts from an unadapted saved foundation plan')
    config=TokenRowsConfig(token_contract_path=str(token_contract_path),token_row_mode=token_row_mode)
    return _replace_plan(model,lora=config,adapter_path=None if adapter_path is None else str(Path(adapter_path).absolute()),
        adapter_name='token_rows',adapter_requested_path=None if adapter_path is None else str(adapter_path))


def load_token_row_model(path,*,foundation=None):
    """Reload exact compact-delta callables on CPU for inference/export use.

    This is not a CPU training fallback. Native training always uses the
    public model plan and original leased device execution path.
    """
    from types import SimpleNamespace
    from .config import TokenRowsConfig
    from .runtime.native_token_rows import load_row_artifact
    from blacksmith.models.torch.huggingface.hf_models import _apply_token_rows
    from transformers import AutoModelForCausalLM
    import torch
    path=Path(path).expanduser().absolute()
    metadata=json.loads((path/'token_row_config.json').read_text())
    base=foundation or metadata['base_model']
    config=TokenRowsConfig(str(path/'token_contract.json'),token_row_mode=metadata['token_row_mode'])
    # Reload the actual compact source precision. Hardcoding BF16 here would
    # silently change a valid FP32 row foundation before checking its deltas.
    from safetensors import safe_open
    from .runtime.native_input_tape import digest
    weights=path/'token_row_model.safetensors'
    if digest(weights)!=metadata.get('row_weights_sha256'):
        raise ValueError('Token-row saved parameter words changed before model initialization')
    with safe_open(str(weights),framework='pt',device='cpu')as reader:
        dtypes={reader.get_slice(name).get_dtype()for name in reader.keys()}
    if len(dtypes)!=1 or not dtypes<={'BF16','F32'}:
        raise ValueError('Token-row reload needs an explicit homogeneous BF16 or FP32 source precision')
    dtype={'BF16':torch.bfloat16,'F32':torch.float32}[next(iter(dtypes))]
    model=AutoModelForCausalLM.from_pretrained(base,dtype=dtype,local_files_only=True)
    _apply_token_rows(model,SimpleNamespace(token_contract_path=config.token_contract_path,
        token_contract_sha256=config.token_contract_sha256))
    if config.token_row_mode=='output_tied':model.get_input_embeddings().new_delta.requires_grad_(False)
    load_row_artifact(model,path,config=config)
    model.requires_grad_(False);model.eval()
    return model
