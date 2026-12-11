"""Compact appended-row training on the existing Native module/state owners.

No LoRA factor, dense trainable embedding, replacement arithmetic or executor
is introduced. The original row wrappers remain the mathematical authority.
"""
from collections import Counter
from copy import copy
from pathlib import Path
import hashlib
import json


from ..token_rows import token_contract


def validate_token_row_roster(model,canonical=None):
    import torch
    from blacksmith.models.torch.huggingface.hf_models import TrainableTailEmbedding,TrainableTailLMHead
    embedding=model.get_input_embeddings();head=model.get_output_embeddings()
    if not isinstance(embedding,TrainableTailEmbedding)or not isinstance(head,TrainableTailLMHead):
        raise ValueError('Token-row Native execution requires its actual source compact-delta modules')
    base=embedding.base_vocab_size;full=model.config.vocab_size
    if (embedding.base_weight.requires_grad or head.base_weight.requires_grad
            or embedding.base_weight.ndim!=2 or head.base_weight.ndim!=2
            or embedding.base_weight.shape[0]!=full or head.base_weight.shape[0]!=full
            or tuple(embedding.new_delta.shape)!=(full-base,embedding.base_weight.shape[1])
            or tuple(head.new_delta.shape)!=(full-base,head.base_weight.shape[1])
            or not head.new_delta.requires_grad
            or any(value.dtype not in(torch.bfloat16,torch.float32)for value in(embedding.new_delta,head.new_delta))):
        raise ValueError('Token-row source changed its frozen foundation, compact shape or update authority')
    expected={id(value)for value in(embedding.new_delta,head.new_delta)if value.requires_grad}
    parameters=[(name,value)for name,value in model.named_parameters()if value.requires_grad]
    if {id(value)for _,value in parameters}!=expected or len(parameters)!=len(expected):
        raise ValueError('Row-only warmup must not introduce LoRA or full-matrix trainable parameters')
    if canonical is not None:
        if (canonical.trainable_roster is None or tuple(name for name,_ in parameters)!=canonical.parameter_order
                or any(p.logical_rank is not None or p.ia3_source_module is not None for p in canonical.projections)):
            raise ValueError('Row-only source roster differs from the actual rank-free Native roots')
    return dict(contract='ACTUAL_COMPACT_APPENDED_ROW_DELTAS_V1',base_vocab_size=base,
        foundation_vocab_size=full,mode='joint'if embedding.new_delta.requires_grad else'output_tied',
        parameter_names=[name for name,_ in parameters],trainable_elements=sum(value.numel()for _,value in parameters),
        full_embedding_training=False,lora_training=False)


def dense_module_typed_geometry(canonical):
    from .execution_planner import TypedTrainableGeometry,ProjectionGeometry
    values=canonical.logical_state()
    if (getattr(canonical,'trainable_roster',None)is None or tuple(values)!=tuple(canonical.parameter_order)
            or any(p.logical_rank is not None or p.ia3_source_module is not None for p in canonical.projections)):
        raise ValueError('Rank-free module planning requires its real complete source roster without adapter factors')
    typed=tuple(TypedTrainableGeometry(name,tuple(values[name].shape),str(values[name].dtype),'module_parameter')
        for name in canonical.parameter_order)
    counts=Counter((p.role,p.weight_out_in.shape[1],p.weight_out_in.shape[0])for p in canonical.projections)
    targets=tuple(ProjectionGeometry(*key,count)for key,count in sorted(counts.items()))
    return typed,targets


def plan_token_row_source(model,config):
    """Cold Source preparation only; the existing Native compiler owns launch."""
    if (getattr(config,'_tt_native_trainable_module_candidate',False)is not True
            or config.training_model_type not in('token_rows','token_rows_output_tied')):
        raise ValueError('Token-row Native capability still requires its explicit unqualified Source admission')
    contract=validate_token_row_roster(model)
    selected=copy(config);selected.adapter_type='token_rows'
    # Every decoder projection is actually frozen, so reuse its existing
    # source-callable projection owner; no dummy LoRA factors are created.
    selected._tt_native_projection_expression_candidate=True
    from ..integration.dense_public import plan_public_native_candidate
    result=plan_public_native_candidate(model,selected)
    if result is None or not result[1].admitted:
        raise ValueError('Actual token-row source has no represented Native module/attention owner')
    architecture,admission=result
    model._tt_architecture_report=architecture;model._tt_public_resident_admission=admission
    model._tt_dense_projection_expressions=True
    model._tt_token_row_native_contract=dict(contract,numerical_accepted=False,physical_accepted=False)
    return result


def export_row_checkpoint(*,checkpoint,output,foundation,config,tokenizer=None):
    """Save source-exact compact deltas; never silently merge rounded matrices.

    Loading this artifact restores the literal base-linear + delta-linear and
    base-embedding + masked-delta expressions. Merging BF16 rows would change
    those arithmetic boundaries and is deliberately a separate user action.
    """
    import torch
    from safetensors.torch import save_file
    from ..text_data.core import write_json
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    identity=token_contract(config.token_contract_path)
    if identity['sha256']!=config.token_contract_sha256:
        raise ValueError('Token-row boundary contract changed after public preparation')
    payload=torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
    state=payload['model_state_dict']
    weights={name:value.detach().contiguous()for name,value in state.items()}
    if (not weights or any(not name.endswith('.new_delta')or value.ndim!=2
            or tuple(value.shape)[0]!=identity['new_token_count']for name,value in weights.items())):
        raise ValueError('Token-row export requires only the actual compact source deltas')
    if len(weights)!=(2 if config.token_row_mode=='joint'else 1):
        raise ValueError('Token-row export omitted or invented a compact source parameter')
    from .native_input_tape import digest
    import os,uuid
    temporary=output/('.pending-rows-'+uuid.uuid4().hex)
    try:
        save_file(weights,str(temporary))
        with temporary.open('rb')as stream:os.fsync(stream.fileno())
        os.link(temporary,output/'token_row_model.safetensors')
    finally:temporary.unlink(missing_ok=True)
    metadata=dict(schema='tt-finetune-source-exact-token-rows-v1',base_model=str(foundation),
        foundation_files=_foundation_identity(foundation),
        row_weights_sha256=digest(output/'token_row_model.safetensors'),
        token_contract=identity,token_row_mode=config.token_row_mode,parameter_names=list(weights),
        merged_full_embedding=False,standard_PEFT_adapter=False,
        arithmetic_contract='ORIGINAL_FROZEN_BASE_PLUS_COMPACT_DELTA_CALLABLES_V1')
    write_json(output/'token_row_config.json',metadata,overwrite=False)
    # Keep the input boundary contract independent of the original source path.
    from ..text_data.core import atomic_file
    with atomic_file(output/'token_contract.json',binary=True,overwrite=False)as stream:
        stream.write(Path(config.token_contract_path).read_bytes())
    if tokenizer is not None:tokenizer.load().save_pretrained(output)
    return output


def load_row_artifact(model,path,*,config):
    """CPU initialization for actual Source modules, before Native preparation."""
    import torch
    from safetensors.torch import load_file
    path=Path(path);metadata=json.loads((path/'token_row_config.json').read_text())
    identity=token_contract(config.token_contract_path)
    if (metadata.get('schema')!='tt-finetune-source-exact-token-rows-v1'
            or metadata.get('token_row_mode')!=config.token_row_mode
            or metadata.get('token_contract',{}).get('sha256')!=identity['sha256']
            or metadata.get('merged_full_embedding')is not False
            or metadata.get('arithmetic_contract')!='ORIGINAL_FROZEN_BASE_PLUS_COMPACT_DELTA_CALLABLES_V1'):
        raise ValueError('Token-row adapter changed its original source callable or vocabulary boundary')
    if metadata.get('foundation_files')!=_foundation_identity(getattr(model.config,'_name_or_path','')):
        raise ValueError('Token-row reload changed the exact initialized foundation files')
    roster=validate_token_row_roster(model)
    from .native_input_tape import digest
    if digest(path/'token_row_model.safetensors')!=metadata.get('row_weights_sha256'):
        raise ValueError('Token-row saved parameter words changed after export')
    weights=load_file(str(path/'token_row_model.safetensors'),device='cpu')
    if set(weights)!=set(roster['parameter_names'])or list(weights)!=metadata['parameter_names']:
        # Safetensors key iteration need not preserve Source order; the saved
        # roster itself still must agree with the original current model.
        if set(weights)!=set(roster['parameter_names'])or metadata['parameter_names']!=roster['parameter_names']:
            raise ValueError('Token-row reload changed original parameter identity/order')
    parameters=dict(model.named_parameters())
    with torch.no_grad():
        for name,value in weights.items():
            actual=parameters[name]
            if actual.shape!=value.shape or actual.dtype!=value.dtype or actual.device.type!='cpu':
                raise ValueError('Token-row reload requires exact source shapes/precision before device preparation')
            actual.copy_(value)
    return roster


def _foundation_identity(directory):
    from types import SimpleNamespace
    from .native_checkpoint_identity import local_checkpoint_files
    directory=Path(directory).expanduser().resolve(strict=True)
    files=local_checkpoint_files(SimpleNamespace(name_or_path=str(directory),trust_remote_code=False))
    if not files:raise ValueError('Source-exact token-row export/reload needs the pinned local foundation files')
    return {str(Path(name).relative_to(directory)):sha for name,sha in files.items()}
