"""Rank is meaningful for LoRA; source-typed IA3 has real matrix scales."""
import json
from pathlib import Path

from .native_input_tape import digest
from .native_state_dtype import source_state_precision


def adapter_rank(model):
    adapter=model.adapter_config
    kind=getattr(adapter,'adapter_type','lora')
    if kind in('ia3','token_rows'):return None
    rank=getattr(adapter,'r',None)
    validate_rank(rank)
    return rank


def validate_rank(rank,contract=None):
    if type(rank)is int and rank>0:
        if contract is not None:raise ValueError('LoRA rank cannot borrow a typed IA3 geometry contract')
        return
    if rank is not None or not isinstance(contract,dict):
        raise ValueError('Native geometry requires actual LoRA rank or explicit source-typed IA3 geometry')
    module_only=contract.get('contract')=='SOURCE_TYPED_MODULE_PARAMETERS_V1'
    if module_only:
        _validate_module_geometry(contract)
        return
    mixed=contract.get('contract')=='SOURCE_TYPED_IA3_MODULE_PARAMETERS_V1'
    if (contract.get('contract')not in('SOURCE_TYPED_IA3_MATRIX_PARAMETERS_V1','SOURCE_TYPED_IA3_MODULE_PARAMETERS_V1')
            or contract.get('adapter_kind')!='ia3' or contract.get('rank')is not None
            or contract.get('state_dtype')not in(('torch.float32','source_typed_lanes')if mixed else('torch.float32',))):
        raise ValueError('Native non-LoRA geometry lacks its actual source-typed IA3 contract')
    parameters=contract.get('parameters')
    if not isinstance(parameters,list)or not parameters:raise ValueError('IA3 geometry requires actual matrix parameters')
    seen=set();scales=0
    for item in parameters:
        shape=item.get('shape');name=item.get('name');role=item.get('semantic_role')
        if (not isinstance(name,str)or not name or name in seen
                or not isinstance(shape,list)or len(shape)not in((1,2)if mixed else(2,))
                or any(type(n)is not int or n<1 for n in shape)
                or item.get('dtype')not in(('torch.bfloat16','torch.float32')if mixed else('torch.float32',))
                or role not in(('ia3_scale','module_parameter')if mixed else('ia3_scale',))):
            raise ValueError('IA3 geometry changed original names, module shape or precision')
        if role=='ia3_scale':
            if len(shape)!=2 or min(shape)!=1 or item['dtype']!='torch.float32':
                raise ValueError('IA3 geometry changed original names, orientation or FP32 precision')
            scales+=1
        seen.add(name)
    if not scales:raise ValueError('IA3 geometry cannot replace actual scale roots with module-only state')
    source=contract.get('source_layout',{})
    if not isinstance(source.get('path'),str)or not source['path']or len(source.get('sha256',''))!=64:
        raise ValueError('IA3 geometry requires its sealed source layout')
    if contract['state_dtype']=='source_typed_lanes':
        if any(not isinstance(contract.get(k),str)or len(contract[k])!=64 for k in('source_identity','terminal_layout_sha256')):
            raise ValueError('Mixed IA3 geometry requires its original source lane identities')


def source_adapter_geometry(layout_path,rank):
    if rank is not None:
        validate_rank(rank)
        return None
    path=Path(layout_path);layout=json.loads(path.read_text())
    parameters=[];extra={}
    if 'source_typed_optimizer_lanes'in layout:
        from .dense_mixed_lane_update import MixedLaneTerminalLayout
        manifest=MixedLaneTerminalLayout.from_document(layout['source_typed_optimizer_lanes']).document()
        by_name={}
        for lane in manifest['lanes']:
            for row in lane['regions']:
                if row['parameter_name']is not None:
                    by_name[row['parameter_name']]=dict(name=row['parameter_name'],
                        shape=(row['parameter_shape']if'parameter_shape'in row else row['logical_shape']),semantic_role=row.get('semantic_role','module_parameter'),dtype=lane['dtype'])
        if set(by_name)!=set(manifest['source_global_parameter_order']):
            raise ValueError('Mixed IA3 geometry omits an original source root')
        parameters=[by_name[name]for name in manifest['source_global_parameter_order']]
        dtype='source_typed_lanes'
        extra=dict(source_identity=manifest['source_identity'],terminal_layout_sha256=manifest['sha256'])
    else:
        dtype=source_state_precision(layout)['dtype']
        if dtype not in('torch.bfloat16','torch.float32'):
            raise ValueError('Native non-LoRA source state must preserve its original BF16/FP32 precision')
        parameters=[dict(name=row['parameter_name'],shape=(row['parameter_shape']if'parameter_shape'in row else row['logical_shape']),
            semantic_role=row.get('semantic_role','module_parameter'),dtype=dtype)
            for row in layout['regions']if row['parameter_name']is not None]
    module_only=all(row['semantic_role']=='module_parameter'for row in parameters)
    modules=bool(extra)or any(row['semantic_role']!='ia3_scale'for row in parameters)
    contract=dict(contract='SOURCE_TYPED_MODULE_PARAMETERS_V1'if module_only else
            'SOURCE_TYPED_IA3_MODULE_PARAMETERS_V1'if modules else'SOURCE_TYPED_IA3_MATRIX_PARAMETERS_V1',
        adapter_kind='modules'if module_only else'ia3',rank=None,state_dtype=dtype,source_layout=dict(path=str(path),sha256=digest(path)),
        parameters=parameters,**extra)
    validate_rank(None,contract)
    return contract


def _validate_module_geometry(contract):
    if (contract.get('adapter_kind')!='modules'or contract.get('rank')is not None
            or contract.get('state_dtype')not in('torch.bfloat16','torch.float32','source_typed_lanes')):
        raise ValueError('Rank-free module geometry needs its actual source precision and no invented adapter')
    parameters=contract.get('parameters');seen=set()
    if not isinstance(parameters,list)or not parameters:raise ValueError('Module geometry requires actual source roots')
    for row in parameters:
        name=row.get('name');shape=row.get('shape')
        if (not isinstance(name,str)or not name or name in seen or row.get('semantic_role')!='module_parameter'
                or not isinstance(shape,list)or len(shape)not in(1,2)or any(type(n)is not int or n<1 for n in shape)
                or row.get('dtype')not in('torch.bfloat16','torch.float32')
                or contract['state_dtype']!='source_typed_lanes'and row['dtype']!=contract['state_dtype']):
            raise ValueError('Module geometry changed source root names, compact shapes or precision')
        seen.add(name)
    source=contract.get('source_layout',{})
    if not isinstance(source.get('path'),str)or not source['path']or len(source.get('sha256',''))!=64:
        raise ValueError('Module geometry requires its sealed original state layout')
    if contract['state_dtype']=='source_typed_lanes'and any(not isinstance(contract.get(k),str)or len(contract[k])!=64
            for k in('source_identity','terminal_layout_sha256')):
        raise ValueError('Mixed module geometry requires its exact original source-lane identities')
