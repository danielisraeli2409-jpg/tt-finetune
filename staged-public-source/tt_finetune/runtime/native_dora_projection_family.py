"""Fixed original DoRA source graph relation; no numerical execution.

The entire literal forward/VJP graph is checked, including detached norm,
source-first A/B reductions and the separate original/dropped base branches.
Independent arithmetic, live RNG, physical words and lifetime gates remain
separate. Unknown caller/storage/precision/bias-training variants stay pending.
"""
import hashlib
import inspect
import json
import math

from .native_owner_families import fail
from .native_dora_source_grammars import DORA_SOURCE_GRAMMARS

FAMILY='ORIGINAL_TYPED_DORA_SOURCE_PROJECTION_AND_VJP_V1'
EXPRESSION='ORIGINAL_DORA_OUT_IN_BF16_BASE_CALLER_MAGNITUDE_DETACHED_NORM_AND_SOURCE_FIRST_AB_V1'
OWNER=('tt_finetune.runtime.dense_dora_projection','DenseDoRAProjection')
PORT=('tt_finetune.runtime.dense_joint_stochastic','JointTypedProjectionPort')
REPLAY=('tt_finetune.runtime.dense_projection_expression','ProjectionExpressionOwner')
CLASSES={OWNER,PORT,REPLAY}
BF16='torch.bfloat16';F32='torch.float32'


def _normal(value):
    if isinstance(value,dict):
        if set(value)=={'torch_dtype'}:
            if value['torch_dtype']not in(BF16,F32):raise ValueError('Unknown DoRA dtype')
            return value['torch_dtype']
        return {key:_normal(item)for key,item in value.items()}
    if isinstance(value,(tuple,list)):return [_normal(item)for item in value]
    if value is None or type(value)in(str,int,float,bool):return value
    raise ValueError('DoRA expression contains non-metadata objects')


def _same(left,right):return json.dumps(_normal(left),sort_keys=True,separators=(',',':'),allow_nan=False)==json.dumps(
    _normal(right),sort_keys=True,separators=(',',':'),allow_nan=False)


def _expand(value,bindings):
    if isinstance(value,dict):return {k:_expand(v,bindings)for k,v in value.items()}
    if isinstance(value,list):return [_expand(v,bindings)for v in value]
    return bindings.get(value,value)if isinstance(value,str)else value


def _scale_values(template,actual):
    if template=='$SCALE':return [actual]
    if isinstance(template,dict):
        if not isinstance(actual,dict)or set(template)!=set(actual):raise ValueError('DoRA graph fields differ')
        return [v for k,x in template.items()for v in _scale_values(x,actual[k])]
    if isinstance(template,list):
        if not isinstance(actual,list)or len(template)!=len(actual):raise ValueError('DoRA graph node/port roster changed')
        return [v for x,y in zip(template,actual,strict=True)for v in _scale_values(x,y)]
    return []


def dora_projection_expression_relation(graph):
    graph=_normal(graph);roots=graph.get('roots')
    if not isinstance(roots,list)or not roots or roots[0].get('name')!='input':
        raise ValueError('Actual DoRA input root missing')
    shape=roots[0].get('shape')
    if not isinstance(shape,list)or len(shape)not in(2,3)or any(type(n)is not int or n<=0 for n in shape):
        raise ValueError('DoRA caller must retain its actual 2D/3D positive geometry')
    names=[row.get('name')for row in roots];stochastic='dropout_coefficient'in names;bias='bias'in names
    key=f'{"ordinal"if stochastic else"deterministic"}_{len(shape)}D_{"bias"if bias else"no_bias"}'
    template=DORA_SOURCE_GRAMMARS[key]
    try:weight=roots[names.index('weight')]['shape'];a=roots[names.index('a')]['shape']
    except(ValueError,KeyError,IndexError):raise ValueError('DoRA original parameter roots missing')
    if (len(weight)!=2 or len(a)!=2 or any(type(n)is not int or n<=0 for n in weight+a)):
        raise ValueError('DoRA weight/rank physical geometry changed')
    outputs,inputs=weight;rank=a[0];batch=shape[0]if len(shape)==3 else 1
    sequence=shape[-2];rows=math.prod(shape[:-1]);scales=_scale_values(template,graph)
    if (len(scales)!=3 or any(type(v)is not float or not math.isfinite(v)or v<=0 for v in scales)
            or any(v!=scales[0]for v in scales)):
        raise ValueError('DoRA denominator, adapter output and incoming VJP must retain identical positive finite source scale')
    bindings={'$B':batch,'$S':sequence,'$N':rows,'$I':inputs,'$O':outputs,'$R':rank,'$SCALE':scales[0]}
    if not _same(graph,_expand(template,bindings)):
        raise ValueError('DoRA source arithmetic, reduction/cast order, detached denominator, ports or VJP changed')
    return dict(contract=EXPRESSION,caller_shape=shape,batch_size=batch,sequence=sequence,
        inputs=inputs,outputs=outputs,rank=rank,source_scale=scales[0],reduction_rows=rows,
        source_storage_layout='out_in',input_base_and_magnitude_dtype=BF16,
        adapter_dtype=F32 if stochastic else BF16,bias_present=bias,trainable_bias=False,
        ordinal_FP32_coefficient=stochastic,original_and_dropped_base_branches_distinct=stochastic,
        denominator_has_original_detached_source_weight_norm=True,
        all_forward_backward_edges_shapes_scalars_precision_and_reduction_order_verified=True,
        graph_hash_model_name_or_R_B_S_allowlist_used=False)


def _callable_pin(value):
    value=inspect.unwrap(getattr(value,'__func__',value))
    return dict(module=value.__module__,qualname=value.__qualname__,
        source_sha256=hashlib.sha256(inspect.getsource(value).encode()).hexdigest())


def source_dora_projection_metadata(value):
    """Observe actual current owner/source only; no tensor bytes/copies or RNG."""
    owner=getattr(value,'owner',value)
    if(type(owner).__module__,type(owner).__qualname__)!=OWNER:return None
    p=owner.projection;source=p.dora_source_module
    if source is None or p.dora_magnitude is None:raise ValueError('Actual DoRA source/magnitude owner missing')
    from .packed_state import _active_adapter
    adapter=_active_adapter(source);base=source.get_base_layer();magnitude=source.lora_magnitude_vector[adapter]
    rank=source.r[adapter];alpha=source.lora_alpha[adapter];rslora=source.use_rslora[adapter];scale=source.scaling[adapter]
    if(type(rank)is not int or rank<=0 or type(alpha)not in(int,float)or not math.isfinite(alpha)or alpha<=0
            or type(rslora)is not bool or type(scale)is not float or not math.isfinite(scale)or scale<=0
            or rank!=p.logical_rank or scale!=p.lora_scale
            or scale!=alpha/(math.sqrt(rank)if rslora else rank)):
        raise ValueError('DoRA canonical rank/scale differs from actual original PEFT')
    roles=[('weight',base.weight,None),('a',source.lora_A[adapter].weight,p.a_parameter_name),
        ('b',source.lora_B[adapter].weight,p.b_parameter_name),
        ('magnitude',magnitude.weight,p.dora_magnitude_parameter_name)]
    if base.bias is not None:roles.append(('bias',base.bias,p.trainable_bias_parameter_name))
    dropout=source.lora_dropout[adapter];stochastic=p.lora_dropout_source_module is not None
    runtime=None
    if stochastic:
        from .training_dropout import ExplicitMaskDropout
        if type(dropout)is not ExplicitMaskDropout:raise ValueError('DoRA must retain its actual explicit source coefficient callable')
        coefficient=getattr(owner,'coefficient',None);frame=getattr(owner,'coefficient_frame',None)
        runtime=dict(source_path=p.lora_dropout_source_path,probability=dropout.p,
            shape=list(dropout.shape),dtype=str(dropout.mask.dtype),
            bound_coefficient=None if coefficient is None else dict(shape=list(coefficient.shape),dtype=str(coefficient.dtype),
                requires_grad=coefficient.requires_grad),
            actual_frame=None if frame is None else dict(seed=frame.seed,microstep=frame.microstep,training=frame.training),
            rng_contract='original-tt-lifted-ordinal-fp32-inputs-v1')
    return dict(schema='ACTUAL_SOURCE_DORA_TYPED_PROJECTION_V1',path=p.path,active_adapter=adapter,
        source_storage_layout=p.source_storage_layout,caller_shape=list(owner.caller_shape),
        actual_base_class=type(base).__module__+'.'+type(base).__qualname__,
        actual_source_callables=dict(projection=_callable_pin(source.forward),base=_callable_pin(base.forward),
            magnitude=_callable_pin(magnitude.forward),denominator=_callable_pin(magnitude.get_weight_norm)),
        rank=rank,alpha=alpha,use_rslora=rslora,source_scale=scale,canonical_scale=p.lora_scale,
        source_use_dora=source.use_dora[adapter],source_merged=bool(source.merged),
        source_disable_adapters=source.disable_adapters,
        parameter_roots=[dict(role=role,name=name,shape=list(tensor.shape),dtype=str(tensor.dtype),
            requires_grad=tensor.requires_grad)for role,tensor,name in roles],
        original_ordinal_runtime=runtime,metadata_only_NOT_physical_alias_or_numerical_acceptance=True)


def _key(owner):return owner.get('module'),owner.get('qualname')


def dora_projection_selector_matches(owner,rule):
    kind=_key(owner)
    if (kind not in CLASSES or rule.get('family')!=FAMILY or rule.get('expression_contract')!=EXPRESSION
            or rule.get('requires_actual_source_parameter_layout_and_owner_replay_pair')is not True):return False
    if kind==PORT:
        meta=owner.get('actual_source_dora_projection')
        if not isinstance(meta,dict):return False
        expected=dict(actual_adapter_operands=dict(lora_a=True,lora_b=True,ia3_scale=False,
            dora_magnitude=True,lora_dropout_source_module=meta.get('original_ordinal_runtime')is not None))
        return owner.get('actual_expression')is None and _same(owner.get('selector'),expected)
    graph=owner.get('actual_expression')
    if not isinstance(graph,dict):return False
    try:relation=dora_projection_expression_relation(graph)
    except(ValueError,KeyError,TypeError):return False
    expected={}if kind==REPLAY else dict(actual_adapter_operands=dict(lora_a=True,lora_b=True,
        ia3_scale=False,dora_magnitude=True,lora_dropout_source_module=relation['ordinal_FP32_coefficient']))
    return _same(owner.get('selector'),expected)


def _verify_metadata(meta,relation,rule,parameters):
    if (not isinstance(meta,dict)or meta.get('schema')!='ACTUAL_SOURCE_DORA_TYPED_PROJECTION_V1'
            or not isinstance(meta.get('path'),str)or not meta['path']or not meta.get('active_adapter')
            or meta.get('source_storage_layout')!='out_in'
            or meta.get('actual_base_class')!='torch.nn.modules.linear.Linear'
            or meta.get('source_use_dora')is not True or meta.get('source_merged')is not False
            or meta.get('source_disable_adapters')is not False
            or not _same(meta.get('actual_source_callables'),rule.get('actual_original_source_callables'))
            or meta.get('caller_shape')!=relation['caller_shape']or meta.get('rank')!=relation['rank']
            or type(meta.get('alpha'))not in(int,float)or not math.isfinite(meta['alpha'])or meta['alpha']<=0
            or type(meta.get('use_rslora'))is not bool
            or meta.get('source_scale')!=relation['source_scale']or meta.get('canonical_scale')!=relation['source_scale']
            or meta['alpha']/(math.sqrt(meta['rank'])if meta['use_rslora']else meta['rank'])!=relation['source_scale']):
        raise ValueError('Actual DoRA source implementation/geometry/scale/active state changed')
    expected={'weight':([relation['outputs'],relation['inputs']],BF16,False),
        'a':([relation['rank'],relation['inputs']],relation['adapter_dtype'],True),
        'b':([relation['outputs'],relation['rank']],relation['adapter_dtype'],True),
        'magnitude':([relation['outputs']],BF16,True)}
    if relation['bias_present']:expected['bias']=([relation['outputs']],BF16,False)
    roots=meta.get('parameter_roots');names=[]
    if not isinstance(roots,list)or [r.get('role')for r in roots]!=list(expected):
        raise ValueError('DoRA actual original parameter roster changed')
    for root in roots:
        shape,dtype,trainable=expected[root['role']]
        if(root.get('shape'),root.get('dtype'),root.get('requires_grad'))!=(shape,dtype,trainable):
            raise ValueError('DoRA actual source parameter shape/precision/trainability differs')
        name=root.get('name')
        if trainable:
            if not isinstance(name,str)or not name or name in names or parameters.get(name)!=(dtype,shape):
                raise ValueError('DoRA named parameter does not match its sole actual typed optimizer region')
            names.append(name)
        elif name is not None:raise ValueError('Frozen DoRA root cannot claim mutable parameter binding')
    runtime=meta.get('original_ordinal_runtime')
    if relation['ordinal_FP32_coefficient']:
        if not isinstance(runtime,dict):raise ValueError('Actual DoRA coefficient owner/frame missing')
        frame=runtime.get('actual_frame');bound=runtime.get('bound_coefficient')
        if (runtime.get('rng_contract')!='original-tt-lifted-ordinal-fp32-inputs-v1'
                or not isinstance(runtime.get('source_path'),str)or not runtime['source_path']
                or type(runtime.get('probability'))not in(int,float)or not math.isfinite(runtime['probability'])
                or not 0<runtime['probability']<1 or runtime.get('shape')!=relation['caller_shape']
                or runtime.get('dtype')!=F32
                or bound!=dict(shape=relation['caller_shape'],dtype=F32,requires_grad=False)
                or not isinstance(frame,dict)or type(frame.get('seed'))is not int or frame['seed']<0
                or type(frame.get('microstep'))is not int or frame['microstep']<0 or frame.get('training')is not True):
            raise ValueError('DoRA coefficient is not the actual source-typed original ordinal frame')
    elif runtime is not None:raise ValueError('Deterministic DoRA cannot conceal a runtime stochastic port')
    return names


def verify_dora_projection_composition(owners,rules,*,layout,current_source_files):
    selected=[i for i,row in enumerate(owners)if _key(row)==OWNER]
    if not selected:return None
    from .native_scheduled_optimizer_family import _lanes
    _,lanes=_lanes(layout);parameters={}
    for lane in lanes:
        for r in lane['regions']:
            if r['parameter_name']is not None:
                name=r['parameter_name']
                if name in parameters:raise ValueError('Repeated actual DoRA optimizer parameter')
                parameters[name]=(lane['dtype'],r.get('parameter_shape',r['logical_shape']))
    accepted=[];covered=set()
    for index in selected:
        owner=owners[index];group=[owner]
        if index and _key(owners[index-1])==PORT and owner['role']==owners[index-1]['role']+'.owner':
            group.insert(0,owners[index-1])
        if index+1>=len(owners)or _key(owners[index+1])!=REPLAY or owners[index+1]['role']!=owner['role']+'.replay':
            fail('NATIVE_OWNER_DESCRIPTOR_PENDING','DoRA actual replay child missing')
        group.append(owners[index+1]);families=[];matched_rules=[]
        for actual in group:
            matches=[r for r in rules if r.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
                and(r.get('module'),r.get('qualname'))==_key(actual)and dora_projection_selector_matches(actual,r)]
            if not matches:fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual DoRA full source graph needs independent family review')
            rule=matches[0];seals=rule.get('implementation_sources',{})
            if (not seals or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
                    or rule.get('Source_transport_is_independent_numerical_reference')is not False
                    or any(current_source_files.get(name)!=sha for name,sha in seals.items())
                    or any(seals.get(base['source'])!=base['source_sha256']for base in actual['implementation_mro'])):
                fail('NATIVE_OWNER_CAPABILITY_PENDING','DoRA source/typed replay authority changed')
            families.append(rule['id']);matched_rules.append(rule)
        if not _same(owner['actual_expression'],group[-1]['actual_expression']):
            raise ValueError('DoRA owner and its actual replay execute different literal graphs')
        relation=dora_projection_expression_relation(owner['actual_expression'])
        meta=owner.get('actual_source_dora_projection')
        names=_verify_metadata(meta,relation,matched_rules[0],parameters)
        if len(group)==3 and not _same(group[0].get('actual_source_dora_projection'),meta):
            raise ValueError('DoRA typed parent and numerical owner refer to different original parameters/coefficients')
        accepted.append(dict(role=group[0]['role'],families=families,relation=relation,
            actual_original_parameter_names=names,actual_source_parameter_and_typed_optimizer_binding_verified=True,
            actual_original_owner_and_replay_child_records_required=True))
        covered.update(id(row)for row in group)
    if any(_key(row)==REPLAY and isinstance(row.get('actual_expression'),dict)
            and any(r.get('name')=='magnitude'for r in row['actual_expression'].get('roots',()))
            and id(row)not in covered for row in owners):
        fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Unjoined DoRA replay has no original numerical owner')
    return dict(schema='REVIEWED_ORIGINAL_TYPED_DORA_PROJECTION_COMPOSITION_V1',projections=accepted,
        independent_component_math_separate_from_Source_native_transport=True,
        original_source_RNG_coefficient_words_full_physical_optimizer_CQ_ownership_and_lifecycle_still_required=True,
        whole_model_Native_or_optimizer_acceptance=False,exact_peak_memory='UNKNOWN')
