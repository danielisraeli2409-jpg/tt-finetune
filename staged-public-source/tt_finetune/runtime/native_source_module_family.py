"""Fixed literal BF16 frozen-input and mixed frozen-head composition.

Geometry is symbolic; every root, operation, edge, precision and arrival is
checked. This reuses existing owners and independent mathematical-family
evidence. It does not authorize a new trainable-prefix VJP, trainable head,
raw native LayerNorm, full-model FP32 or Source/Native transport acceptance.
"""
import json
import math

from .native_owner_families import fail

FAMILY='ORIGINAL_FROZEN_BF16_MODULE_PREFIX_AND_MIXED_HEAD_V1'
EXPRESSION='EXACT_LITERAL_BF16_GATHER_ADD_F32_PRODUCT_AND_FROZEN_MIXED_LINEAR_V1'
PREFIX=('tt_finetune.runtime.dense_module_input_owner','DenseSourceInputPrefixOwner')
PRODUCT=('tt_finetune.runtime.dense_source_ordinal_input','SourceOrdinalModuleProduct')
HEAD=('tt_finetune.runtime.dense_module_causal_edges','DenseSourceNormHeadOwner')
MODULE=('tt_finetune.runtime.dense_trainable_modules','TrainableModuleOwner')
REPLAY=('tt_finetune.runtime.dense_trainable_modules','_ModuleReplay')
NORM=('tt_finetune.runtime.dense_trainable_layer_norm','SourceTTTrainableLayerNormBinding')
CLASSES={PREFIX,PRODUCT,HEAD,MODULE,REPLAY}
BF16='torch.bfloat16';F32='torch.float32';I64='torch.int64'


def _normal(value):
    if isinstance(value,dict):
        if set(value)=={'torch_dtype'}:
            if value['torch_dtype']not in(BF16,F32,I64):raise ValueError('Unqualified module dtype')
            return value['torch_dtype']
        return {key:_normal(item)for key,item in value.items()}
    if isinstance(value,(tuple,list)):return [_normal(item)for item in value]
    if value is None or type(value)in(str,int,float,bool):return value
    raise ValueError('A mathematical family requires literal metadata')


def _canonical(value):return json.dumps(_normal(value),sort_keys=True,separators=(',',':'),allow_nan=False)
def _kind(owner):return owner.get('module'),owner.get('qualname')
def _t(index):return ['tensor',index]
def _l(value):return ['literal',value]
def _shape(*values):return ['list',[_l(value)for value in values]]
def _node(index,op,args,dims,dtype,**extra):
    return dict(index=index,operator='aten.'+op,args=args,kwargs=[],shape=list(dims),dtype=dtype,**extra)
def _roots(values):return [dict(name=name,shape=list(shape),dtype=dtype)for name,shape,dtype in values]
def _graph(roots,forward,backward,output,gradients=(),saved=()):
    return dict(contract='ACTUAL_TYPED_MULTI_INPUT_PROJECTION_AND_ADJOINT_V1',roots=roots,
        forward=forward,backward=backward,output=output,gradients=list(gradients),saved=list(saved),
        source_adjoint_contract=[],runtime_PEFT_or_autograd=False,CPU_training_bytes_or_numerical_qualification=False)
def _positive(values):
    if any(type(value)is not int or value<=0 for value in values):raise ValueError('Actual positive symbolic extents required')


def _lookup(b,s,v,h,indices_shape=None):
    indices=(b,s)if indices_shape is None else tuple(indices_shape);dims=(*indices,h)
    return _graph(_roots((('input',indices,I64),('parameter::weight',(v,h),BF16),('output_gradient',dims,BF16))),
        [_node(3,'embedding.default',[_t(1),_t(0)],dims,BF16)],[],3)


def _product(b,s,h):
    dims=(b,s,h)
    value=_graph(_roots((('input',dims,BF16),('buffer::mask',dims,F32),('output_gradient',dims,F32))),
        [_node(3,'mul.Tensor',[_t(0),_t(1)],dims,F32)],
        [_node(4,'mul.Tensor',[_t(2),_t(1)],dims,F32),
         dict(_node(5,'_to_copy.default',[_t(4)],dims,BF16),kwargs=[['dtype',_l(BF16)]])],5,[['input',5]],[1])
    value['output']=3;value['runtime_input_names']=['buffer::mask'];return value


def _prefix(b,s,v,p,h,position_indices_shape=None):
    dims=(b,s,h);positions=(b,s)if position_indices_shape is None else tuple(position_indices_shape)
    return _graph(_roots((('input',(b,s),I64),('parameter::lookups.0.weight',(v,h),BF16),
        ('parameter::lookups.1.weight',(p,h),BF16),('buffer::indices_1',positions,I64),
        ('buffer::dropouts.0.mask',dims,F32),('output_gradient',dims,F32))),
        [_node(6,'embedding.default',[_t(1),_t(0)],dims,BF16),
         _node(7,'embedding.default',[_t(2),_t(3)],(*positions,h),BF16),
         _node(8,'add.Tensor',[_t(6),_t(7)],dims,BF16),
         _node(9,'mul.Tensor',[_t(8),_t(4)],dims,F32)],[],9)


def _linear(b,s,h,v):
    n=b*s;dims=(b,s,h);out=(b,s,v)
    return _graph(_roots((('input',dims,F32),('parameter::head.weight',(v,h),BF16),('output_gradient',out,F32))),
        [_node(3,'t.default',[_t(1)],(h,v),BF16),_node(4,'view.default',[_t(0),_shape(n,h)],(n,h),F32),
         _node(5,'mm.default',[_t(4),_t(3)],(n,v),F32),
         _node(6,'_unsafe_view.default',[_t(5),_shape(b,s,v)],out,F32)],
        [_node(7,'view.default',[_t(2),_shape(n,v)],(n,v),F32),
         _node(8,'t.default',[_t(3)],(v,h),BF16),_node(9,'mm.default',[_t(7),_t(8)],(n,h),F32),
         _node(10,'view.default',[_t(9),_shape(b,s,h)],dims,F32)],6,[['input',10]],[3])


def _norm_head(b,s,h,v,epsilon):
    """Outer metadata only; its raw tuple MUST NOT be the executed norm."""
    n=b*s;dims=(b,s,h);stats=(b,s,1);out=(b,s,v)
    return _graph(_roots((('input',dims,F32),('parameter::norm.weight',(h,),BF16),
        ('parameter::norm.bias',(h,),BF16),('parameter::head.weight',(v,h),BF16),('output_gradient',out,F32))),
        [_node(5,'native_layer_norm.default',[_t(0),_shape(h),_t(1),_t(2),_l(epsilon)],dims,F32,
             outputs=[[5,list(dims),F32],[6,list(stats),F32],[7,list(stats),F32]]),
         _node(8,'t.default',[_t(3)],(h,v),BF16),_node(9,'view.default',[_t(5),_shape(n,h)],(n,h),F32),
         _node(10,'mm.default',[_t(9),_t(8)],(n,v),F32),
         _node(11,'_unsafe_view.default',[_t(10),_shape(b,s,v)],out,F32)],
        [_node(12,'view.default',[_t(4),_shape(n,v)],(n,v),F32),_node(13,'t.default',[_t(8)],(v,h),BF16),
         _node(14,'mm.default',[_t(12),_t(13)],(n,h),F32),
         _node(15,'view.default',[_t(14),_shape(b,s,h)],dims,F32),
         _node(16,'native_layer_norm_backward.default',[_t(15),_t(0),_shape(h),_t(6),_t(7),_t(1),_t(2),
             _shape(True,False,False)],dims,F32,outputs=[[16,list(dims),F32],None,None])],
        11,[['input',16]],[0,1,2,6,7,8])


def source_module_expression_relation(graph):
    """Recognize complete literal graphs, never operation-name subsets."""
    graph=_normal(graph);roots=graph.get('roots',[])
    if not roots:raise ValueError('Actual source module roots missing')
    dims=roots[0].get('shape',[])
    if len(roots)==6 and len(dims)==2:
        b,s=dims;v,h=roots[1]['shape'];p,h2=roots[2]['shape'];_positive((b,s,v,p,h,h2))
        positions=tuple(roots[3]['shape']);_positive(positions)
        if positions not in((s,),(1,s),(b,s)):raise ValueError('Learned position IDs change the actual broadcast axes')
        expected=_prefix(b,s,v,p,h,positions);result=dict(kind='frozen_prefix',batch=b,sequence=s,hidden=h,vocabulary=v,positions=p,position_indices_shape=list(positions))
    elif len(roots)==5 and len(dims)==3:
        b,s,h=dims;v,hw=roots[3]['shape'];_positive((b,s,h,v,hw))
        epsilon=graph['forward'][0]['args'][4][1]
        if type(epsilon)not in(int,float)or not math.isfinite(epsilon)or epsilon<=0:raise ValueError('Norm epsilon changed')
        expected=_norm_head(b,s,h,v,epsilon);result=dict(kind='norm_head',batch=b,sequence=s,hidden=h,vocabulary=v,epsilon=epsilon)
    elif len(roots)==3 and roots[0].get('dtype')==I64 and len(dims)in(1,2):
        b,s=(1,dims[0])if len(dims)==1 else dims;v,h=roots[1]['shape'];_positive((b,s,v,h))
        expected=_lookup(b,s,v,h,dims);result=dict(kind='frozen_lookup',batch=b,sequence=s,hidden=h,vocabulary=v,indices_shape=dims)
    elif len(roots)==3 and len(dims)==3 and roots[1].get('name')=='buffer::mask':
        b,s,h=dims;_positive((b,s,h));expected=_product(b,s,h)
        result=dict(kind='ordinal_product',batch=b,sequence=s,hidden=h,backward_qualified=False)
    elif len(roots)==3 and len(dims)==3:
        b,s,h=dims;v,hw=roots[1]['shape'];_positive((b,s,h,v,hw));expected=_linear(b,s,h,v)
        result=dict(kind='frozen_mixed_head',batch=b,sequence=s,hidden=h,vocabulary=v)
    else:raise ValueError('Unreviewed actual source module grammar')
    if _canonical(graph)!=_canonical(expected):raise ValueError('Changed module root/edge/order/precision/VJP/runtime input graph')
    return dict(result,contract=EXPRESSION,full_graph_verified=True,geometry_allowlist_used=False)


def source_module_selector_matches(owner,rule):
    if rule.get('family')!=FAMILY or rule.get('expression_contract')!=EXPRESSION or _kind(owner)not in CLASSES:return False
    try:relation=source_module_expression_relation(owner['actual_expression'])
    except(ValueError,KeyError,TypeError,IndexError):return False
    required={PREFIX:{'frozen_prefix'},PRODUCT:{'ordinal_product'},HEAD:{'norm_head'},
              MODULE:{'frozen_lookup','frozen_mixed_head'},REPLAY:{'frozen_lookup','ordinal_product','frozen_mixed_head'}}
    if relation['kind']not in required[_kind(owner)]:return False
    expected={}if _kind(owner)==REPLAY else dict(actual_source_root_dtypes=[root['dtype']for root in owner['actual_expression']['roots']],
        actual_stochastic_runtime_port_roles=[])
    return _canonical(owner.get('selector'))==_canonical(expected)


def source_module_composition_metadata(value):
    """Additive actual-object producer; no parameter values or device work."""
    kind=type(value).__module__,type(value).__qualname__
    if kind==PREFIX:
        return dict(contract='ACTUAL_SOURCE_MODULE_INPUT_COMPOSITION_V1',tree=value.plan.tree,
            batch=value.plan.batch_size,sequence=value.plan.sequence_length,hidden=value.plan.hidden_size,
            trainable_parameters=list(value.parameter_names),lookup_slots=list(value.lookups),
            norm_slots=list(value.norms),dropout_slots=list(value.dropouts),
            backward_executes=bool(value.parameter_names),
            child_traversal='actual lookups/dropouts dictionaries; no model tree or graph-hash inference')
    if kind==HEAD:
        return dict(contract='ACTUAL_SOURCE_MODULE_NORM_HEAD_COMPOSITION_V1',
            raw_native_layer_norm_tuple_tape_is_NOT_executed=True,
            norm_implementation=list((type(value.norm).__module__,type(value.norm).__qualname__)),
            head_implementation=list((type(value.head).__module__,type(value.head).__qualname__)),
            actual_head_parameter_ports=list(value.head.observation.parameter_ports))
    return None


def verify_source_module_composition(owners,rules,*,current_source_files):
    """Join actual parent/child records and independently qualified norm ABI."""
    accepted=[];covered=set()
    def reviewed(row):
        matches=[rule for rule in rules if rule.get('module')==row['module']and rule.get('qualname')==row['qualname']
            and source_module_selector_matches(row,rule)and rule.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER']
        if not matches:fail('NATIVE_OWNER_CAPABILITY_PENDING','Frozen module literal family awaits independent review')
        rule=matches[0];seals=rule.get('implementation_sources',{})
        if (not seals or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
                or rule.get('Source_transport_is_independent_numerical_reference')is not False
                or any(current_source_files.get(name)!=digest for name,digest in seals.items())
                or any(seals.get(base['source'])!=base['source_sha256']for base in row['implementation_mro'])):
            fail('NATIVE_OWNER_CAPABILITY_PENDING','Frozen module implementation/math evidence changed')
        return rule['id']
    for index,parent in enumerate(owners):
        kind=_kind(parent)
        if kind not in(PREFIX,HEAD)or not any(source_module_selector_matches(parent,rule)for rule in rules):continue
        relation=source_module_expression_relation(parent['actual_expression']);role=parent['role']
        if kind==PREFIX:
            group=owners[index:index+7]
            if ([_kind(row)for row in group]!=[PREFIX,MODULE,REPLAY,MODULE,REPLAY,PRODUCT,REPLAY]
                    or [row['role']for row in group]!=[role,role+'.lookups',role+'.lookups.replay',
                        role+'.lookups',role+'.lookups.replay',role+'.dropouts',role+'.dropouts.replay']):
                fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual frozen input child roster/order changed')
            b,s,h,v,p=(relation[name]for name in('batch','sequence','hidden','vocabulary','positions'))
            expected=[_lookup(b,s,v,h),_lookup(b,s,p,h,relation['position_indices_shape']),_product(b,s,h)]
            for offset,graph in zip((1,3,5),expected):
                if any(_canonical(row['actual_expression'])!=_canonical(graph)for row in group[offset:offset+2]):
                    raise ValueError('Parent prefix and actual child lookup/coefficient graphs differ')
            meta=parent.get('actual_source_module_composition')
            if meta is None or _canonical(meta)!=_canonical(dict(
                    contract='ACTUAL_SOURCE_MODULE_INPUT_COMPOSITION_V1',tree=['dropout',0,['add',['lookup',0],['lookup',1]]],
                    batch=b,sequence=s,hidden=h,trainable_parameters=[],lookup_slots=[0,1],norm_slots=[],dropout_slots=[0],
                    backward_executes=False,child_traversal='actual lookups/dropouts dictionaries; no model tree or graph-hash inference')):
                raise ValueError('Actual input tree/trainability/child-selection disagrees with observed complete graph')
            qualified=[reviewed(row)for row in group];covered.update(range(index,index+7))
        else:
            group=owners[index:index+4]
            if ([_kind(row)for row in group]!=[HEAD,NORM,MODULE,REPLAY]
                    or [row['role']for row in group]!=[role,role+'.norm',role+'.head',role+'.head.replay']):
                fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual high-level norm and frozen head child roster missing')
            b,s,h,v=(relation[name]for name in('batch','sequence','hidden','vocabulary'))
            if any(_canonical(row['actual_expression'])!=_canonical(_linear(b,s,h,v))for row in group[2:]):
                raise ValueError('Composed output metadata and actual frozen head graphs differ')
            norm=group[1];meta=norm.get('actual_source_norm',{})
            from .native_source_norm_family import source_norm_selector_matches
            if not any(rule.get('module')==norm['module']and rule.get('qualname')==norm['qualname']
                    and rule.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'and source_norm_selector_matches(norm,rule)
                    for rule in rules):fail('NATIVE_OWNER_CAPABILITY_PENDING','Current high-level norm requires its separate independent family')
            if (meta.get('input_shape')!=[b,s,h]or meta.get('epsilon')!=relation['epsilon']
                    or meta.get('affine_dtypes')!={'weight':BF16,'bias':BF16}
                    or meta.get('trainable_affine')!=[]or meta.get('parameter_names')!=[]
                    or meta.get('frozen_only_explicitly_selected')is not True):
                raise ValueError('Actual selected high-level norm differs from the outer frozen norm metadata')
            composition=parent.get('actual_source_module_composition')
            expected=dict(contract='ACTUAL_SOURCE_MODULE_NORM_HEAD_COMPOSITION_V1',
                raw_native_layer_norm_tuple_tape_is_NOT_executed=True,norm_implementation=list(NORM),
                head_implementation=list(MODULE),actual_head_parameter_ports=[])
            if composition is None or _canonical(composition)!=_canonical(expected):
                raise ValueError('Composed norm/head selected a different executed owner or trainable head')
            qualified=[reviewed(group[i])for i in(0,2,3)];covered.update((index,index+2,index+3))
        accepted.append(dict(role=role,relation=relation,owner_families=qualified,
            actual_complete_parent_child_math_relation_verified=True,raw_norm_tuple_execution_granted=False,
            frozen_prefix_VJP_and_trainable_head_qualification_granted=False))
    for index,row in enumerate(owners):
        if index not in covered and any(source_module_selector_matches(row,rule)for rule in rules):
            fail('NATIVE_OWNER_DESCRIPTOR_PENDING','A literal module replay needs its actual qualified parent composition')
    return None if not accepted else dict(schema='REVIEWED_LITERAL_BF16_SOURCE_MODULE_COMPOSITION_V1',compositions=accepted,
        numerical_reference_is_NOT_Source_native_transport=True,physical_and_lifecycle_qualification_still_required=True,
        full_model_FP32_capability_granted=False,exact_peak_memory='UNKNOWN')
