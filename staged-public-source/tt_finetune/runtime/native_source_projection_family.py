"""Fixed source relation for the independently checked Conv1D LoRA grammar.

This validates graph metadata; it does not execute the graph or implement a
second numerical owner. Geometry is symbolic. Unknown arithmetic, scalar,
precision, VJP, alias, or owner variants stay pending. Physical ownership and
Source-to-Native state qualification remain separate mandatory authorities.
"""
import json
import math

from .native_owner_families import fail

FAMILY='ORIGINAL_COMPILED_CONV1D_F32_LORA_COEFFICIENT_PROJECTION_V1'
EXPRESSION='ORIGINAL_CONV1D_IN_OUT_FROZEN_BF16_F32_CALLER_SOURCE_FIRST_LORA_SOURCE_SCALE_V2'
BIAS_FAMILY='ORIGINAL_COMPILED_CONV1D_F32_LORA_TRAINABLE_BIAS_VJP_V1'
BIAS_EXPRESSION='ORIGINAL_CONV1D_BF16_BIAS_FP32_2D_SUM_CAST_VJP_V1'
PORT=('tt_finetune.runtime.dense_joint_stochastic','JointTypedProjectionPort')
OWNER=('tt_finetune.runtime.dense_lora_input_dropout','DenseLoRAInputDropoutProjection')
REPLAY=('tt_finetune.runtime.dense_projection_expression','ProjectionExpressionOwner')
CLASSES={PORT,OWNER,REPLAY}
F32='torch.float32';BF16='torch.bfloat16'


def _normal(value):
    # Both existing metadata encodings carry exact dtype identity. Never
    # stringify an arbitrary object, dtype, scalar, shape or unknown operator.
    if isinstance(value,dict):
        if set(value)=={'torch_dtype'}:
            if value['torch_dtype']not in(F32,BF16):raise ValueError('Unqualified projection dtype')
            return value['torch_dtype']
        return {key:_normal(item)for key,item in value.items()}
    if isinstance(value,(tuple,list)):return [_normal(item)for item in value]
    if value is None or type(value)in(str,int,float,bool):return value
    raise ValueError('Non-metadata object in actual projection graph')


def _canonical(value):return json.dumps(_normal(value),sort_keys=True,separators=(',',':'),allow_nan=False)


def _expected_graph(batch,sequence,inputs,outputs,rank,source_scale,*,trainable_bias=False):
    """Literal original graph, with every shape/reduction extent explicit."""
    n=batch*sequence;i=inputs;o=outputs;r=rank;b=batch;s=sequence
    t=lambda index:['tensor',index]
    literal=lambda value:['literal',value]
    shape=lambda *values:['list',[literal(value)for value in values]]
    def node(index,op,args,dims,*,dtype=F32,kwargs=()):
        return dict(index=index,operator=op,args=args,kwargs=list(kwargs),shape=list(dims),dtype=dtype)
    roots=[dict(name=name,shape=list(dims),dtype=dtype)for name,dims,dtype in(
        ('input',(b,s,i),F32),('weight',(i,o),BF16),('a',(r,i),F32),
        ('b',(o,r),F32),('bias',(o,),BF16),('dropout_coefficient',(b,s,i),F32),
        ('output_gradient',(b,s,o),F32))]
    forward=[
        node(7,'aten.view.default',[t(0),shape(-1,i)],(n,i)),
        node(44,'aten._to_copy.default',[t(4)],(o,),kwargs=[['dtype',literal(F32)]]),
        node(45,'aten._to_copy.default',[t(1)],(i,o),kwargs=[['dtype',literal(F32)]]),
        node(46,'aten.mm.default',[t(7),t(45)],(n,o)),
        node(47,'aten.add.Tensor',[t(46),t(44)],(n,o)),
        node(8,'aten.alias.default',[t(47)],(n,o)),
        node(9,'aten.view.default',[t(8),shape(b,s,o)],(b,s,o)),
        node(10,'aten.mul.Tensor',[t(0),t(5)],(b,s,i)),
        node(11,'aten.t.default',[t(2)],(i,r)),
        node(12,'aten.view.default',[t(10),shape(n,i)],(n,i)),
        node(13,'aten.mm.default',[t(12),t(11)],(n,r)),
        node(14,'aten._unsafe_view.default',[t(13),shape(b,s,r)],(b,s,r)),
        node(15,'aten.t.default',[t(3)],(r,o)),
        node(16,'aten.view.default',[t(14),shape(n,r)],(n,r)),
        node(17,'aten.mm.default',[t(16),t(15)],(n,o)),
        node(18,'aten._unsafe_view.default',[t(17),shape(b,s,o)],(b,s,o)),
        node(19,'aten.mul.Tensor',[t(18),literal(source_scale)],(b,s,o)),
        node(20,'aten.add.Tensor',[t(9),t(19)],(b,s,o))]
    backward=[
        node(21,'aten.mul.Tensor',[t(6),literal(source_scale)],(b,s,o)),
        node(22,'aten.view.default',[t(21),shape(n,o)],(n,o)),
        node(23,'aten.t.default',[t(22)],(o,n)),
        node(24,'original_tt.source_first_linear_weight_gradient',[t(23),t(16)],(o,r)),
        node(25,'aten.t.default',[t(24)],(r,o)),
        node(26,'aten.t.default',[t(15)],(o,r)),
        node(27,'aten.mm.default',[t(22),t(26)],(n,r)),
        node(28,'aten.view.default',[t(27),shape(b,s,r)],(b,s,r)),
        node(29,'aten.t.default',[t(25)],(o,r)),
        node(30,'aten.view.default',[t(28),shape(n,r)],(n,r)),
        node(31,'aten.t.default',[t(30)],(r,n)),
        node(32,'original_tt.source_first_linear_weight_gradient',[t(31),t(12)],(r,i)),
        node(33,'aten.t.default',[t(32)],(i,r)),
        node(34,'aten.t.default',[t(11)],(r,i)),
        node(35,'aten.mm.default',[t(30),t(34)],(n,i)),
        node(36,'aten.view.default',[t(35),shape(b,s,i)],(b,s,i)),
        node(37,'aten.t.default',[t(33)],(r,i)),
        node(38,'aten.mul.Tensor',[t(36),t(5)],(b,s,i)),
        node(39,'aten.view.default',[t(6),shape(n,o)],(n,o)),
        node(40,'aten.t.default',[t(1)],(o,i),dtype=BF16),
        node(41,'aten.mm.default',[t(39),t(40)],(n,i)),
        node(42,'aten.view.default',[t(41),shape(b,s,i)],(b,s,i)),
        node(43,'aten.add.Tensor',[t(38),t(42)],(b,s,i))]
    if trainable_bias:
        # The original CastBackward adds exactly this FP32 2D row reduction,
        # view and BF16 cast. Reindex only the recorder's following SSA names;
        # all existing operations, operands and rounding stay in source order.
        def forward_operand(value):
            if isinstance(value,list):
                if len(value)==2 and value[0]=='tensor'and value[1]>=44:
                    return ['tensor',value[1]+3]
                return [forward_operand(item)for item in value]
            return value
        for item in forward:
            if item['index']>=44:item['index']+=3
            item['args']=forward_operand(item['args'])
        backward=backward[:-2]+[
            node(42,'aten.sum.dim_IntList',[t(39),shape(0),literal(True)],(1,o)),
            node(43,'aten.view.default',[t(42),shape(o)],(o,)),
            node(44,'aten._to_copy.default',[t(43)],(o,),dtype=BF16,kwargs=[['dtype',literal(BF16)]]),
            node(45,'aten.view.default',[t(41),shape(b,s,i)],(b,s,i)),
            node(46,'aten.add.Tensor',[t(38),t(45)],(b,s,i))]
    return dict(contract='ACTUAL_TYPED_MULTI_INPUT_PROJECTION_AND_ADJOINT_V1',
        roots=roots,forward=forward,backward=backward,output=20,
        gradients=([['input',46],['a',37],['b',29],['bias',44]]if trainable_bias
            else[['input',43],['a',37],['b',29]]),saved=[1,5,11,12,15,16],
        source_adjoint_contract=[
            ['a',32,13,2,'SOURCE_FIRST_FP32_LINEAR_WEIGHT_VJP_CANDIDATE_V1'],
            ['b',24,17,3,'SOURCE_FIRST_FP32_LINEAR_WEIGHT_VJP_CANDIDATE_V1'],
            ['base_addmm',8,1,4,'ORIGINAL_TT_FROZEN_BF16_STORAGE_FP32_ADDMM_OPMATH_V1']],
        runtime_PEFT_or_autograd=False,CPU_training_bytes_or_numerical_qualification=False,
        runtime_input_names=['dropout_coefficient'])


def source_projection_expression_relation(graph):
    """No graph hash/name allowlist: check all literal edges and dimensions."""
    graph=_normal(graph)
    roots=graph.get('roots')
    if not isinstance(roots,list)or len(roots)!=7:raise ValueError('Projection source root roster changed')
    shape=roots[0].get('shape');a=roots[2].get('shape');weight=roots[1].get('shape')
    if (not isinstance(shape,list)or len(shape)!=3 or not isinstance(a,list)or len(a)!=2
            or not isinstance(weight,list)or len(weight)!=2):
        raise ValueError('Projection original caller/storage/rank geometry changed')
    batch,sequence,inputs=shape;rank=a[0];outputs=weight[1]
    if any(type(n)is not int or n<=0 for n in(batch,sequence,inputs,outputs,rank)):
        raise ValueError('Projection dimensions must be actual positive integers')
    # The active PEFT source supplies this literal. It remains at the original
    # FP32 adapter-output and incoming-adjoint positions; neither matmul nor
    # reduction may absorb/move it. A separate actual source receipt joins it.
    forward=graph.get('forward');backward=graph.get('backward')
    trainable_bias=any(isinstance(row,list)and row and row[0]=='bias'for row in graph.get('gradients',[]))
    if not isinstance(forward,list)or len(forward)!=18 or not isinstance(backward,list)or len(backward)!=(26 if trainable_bias else 23):
        raise ValueError('Original Conv1D operation roster changed')
    try:source_scale=forward[-2]['args'][1][1]
    except(IndexError,KeyError,TypeError):raise ValueError('Original PEFT scaling literal missing')
    if type(source_scale)is not float or not math.isfinite(source_scale)or source_scale<=0:
        raise ValueError('Original active PEFT scale must remain a positive finite float')
    if _canonical(graph)!=_canonical(_expected_graph(batch,sequence,inputs,outputs,rank,source_scale,trainable_bias=trainable_bias)):
        raise ValueError('Changed Conv1D source arithmetic/rounding/VJP/reduction/shape/runtime-input graph')
    return dict(contract=BIAS_EXPRESSION if trainable_bias else EXPRESSION,batch_size=batch,sequence=sequence,inputs=inputs,
        outputs=outputs,rank=rank,projection_reduction_rows=batch*sequence,
        original_storage_layout='in_out',frozen_base_and_bias_dtype=None if trainable_bias else BF16,
        trainable_bias=trainable_bias,base_storage_dtype=BF16,bias_storage_dtype=BF16,
        input_adapter_output_and_adjoint_dtype=F32,source_lora_scale=source_scale,
        source_coefficient_runtime_root='dropout_coefficient',
        all_forward_backward_nodes_edges_shapes_dtypes_and_order_verified=True,
        model_names_graph_hashes_or_geometry_allowlists_used=False)


def source_projection_scalar_metadata(value):
    """Actual original PEFT/canonical scalar metadata; no values or RNG read."""
    projection=getattr(value,'projection',None)
    source=getattr(projection,'lora_dropout_source_module',None)
    if (source is None or getattr(projection,'lora_a',None)is None
            or getattr(projection,'lora_b',None)is None
            or getattr(projection,'dora_magnitude',None)is not None
            or getattr(projection,'trainable_source_module',None)is not None):return None
    from .packed_state import _active_adapter
    adapter=_active_adapter(source)
    rank=source.r[adapter];alpha=source.lora_alpha[adapter]
    rslora=source.use_rslora[adapter];scale=source.scaling[adapter]
    if (type(rank)is not int or rank<=0 or type(alpha)not in(int,float)
            or not math.isfinite(alpha)or alpha<=0 or type(rslora)is not bool
            or type(scale)is not float or not math.isfinite(scale)or scale<=0
            or rank!=projection.logical_rank or scale!=projection.lora_scale):
        raise ValueError('Original active PEFT and canonical rank/scale authority differ')
    formula=alpha/(math.sqrt(rank)if rslora else rank)
    if scale!=formula:
        raise ValueError('Original public LoRA alpha/r or rsLoRA alpha/sqrt(r) scaling changed')
    result=dict(schema='ACTUAL_ACTIVE_PEFT_PROJECTION_SCALE_V2',path=projection.path,
        active_adapter=adapter,rank=rank,alpha=alpha,use_rslora=rslora,
        source_module_scale=scale,canonical_scale=projection.lora_scale,
        formula='alpha/sqrt(rank)'if rslora else'alpha/rank',
        storage_layout=projection.source_storage_layout,
        source_a_dtype=str(projection.lora_a.dtype),source_b_dtype=str(projection.lora_b.dtype),
        metadata_only_NOT_numerical_or_physical_acceptance=True)
    bias_name=getattr(projection,'trainable_bias_parameter_name',None)
    if bias_name is not None:
        bias=source.get_base_layer().bias
        if (not isinstance(bias_name,str)or not bias_name or bias is None or not bias.requires_grad
                or str(bias.dtype)!=BF16 or len(bias.shape)!=1
                or projection.bias is None or tuple(projection.bias.shape)!=tuple(bias.shape)
                or str(projection.bias.dtype)!=BF16):
            raise ValueError('Actual original trainable bias lost its canonical BF16 vector binding')
        result['trainable_bias']=dict(parameter_name=bias_name,shape=list(bias.shape),dtype=BF16,
            actual_original_source_requires_grad=True)
    return result


def _verify_source_scalar_receipts(group,relation,rules):
    records=[row.get('actual_source_projection_scale')for row in group[:2]]
    scale=relation['source_lora_scale']
    if (records==[None,None]and scale==1.0
            and all(rule.get('preserve_independent_legacy_scalar_one_scope')is True for rule in rules)):
        return dict(scope='PRESERVED_INDEPENDENT_SCALAR_ONE_WITHOUT_NEW_CALLBACK',source_scale=scale)
    if any(not isinstance(row,dict)for row in records)or not _same_scale_records(*records):
        fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual original source scaling receipt missing or changed between port/owner')
    row=records[0]
    if (row.get('schema')!='ACTUAL_ACTIVE_PEFT_PROJECTION_SCALE_V2'
            or row.get('rank')!=relation['rank']or row.get('storage_layout')!='in_out'
            or row.get('source_a_dtype')!=F32 or row.get('source_b_dtype')!=F32
            or not isinstance(row.get('path'),str)or not row['path']
            or not isinstance(row.get('active_adapter'),str)or not row['active_adapter']
            or type(row.get('alpha'))not in(int,float)or not math.isfinite(row['alpha'])or row['alpha']<=0
            or type(row.get('use_rslora'))is not bool
            or _canonical(row.get('source_module_scale'))!=_canonical(scale)
            or _canonical(row.get('canonical_scale'))!=_canonical(scale)):
        raise ValueError('Original source scale/rank/precision receipt differs from actual projection graph')
    formula='alpha/sqrt(rank)'if row['use_rslora']else'alpha/rank'
    expected=row['alpha']/(math.sqrt(row['rank'])if row['use_rslora']else row['rank'])
    if row.get('formula')!=formula or _canonical(expected)!=_canonical(scale):
        raise ValueError('Actual graph does not use original source LoRA or rsLoRA scaling')
    return dict(scope='ACTUAL_ACTIVE_PEFT_SOURCE_SCALE_AND_FORMULA',source_scale=scale,
        actual_source=row,forward_and_adjoint_FP32_placement_unchanged=True)


def _same_scale_records(left,right):return _canonical(left)==_canonical(right)


def source_projection_selector_matches(owner,rule):
    kind=(owner.get('module'),owner.get('qualname'))
    contracts={FAMILY:EXPRESSION,BIAS_FAMILY:BIAS_EXPRESSION}
    if (rule.get('family')not in contracts or rule.get('expression_contract')!=contracts[rule['family']]
            or kind not in CLASSES):return False
    expected={}if kind==REPLAY else dict(actual_adapter_operands=dict(
        lora_a=True,lora_b=True,ia3_scale=False,dora_magnitude=False,lora_dropout_source_module=True))
    if _canonical(owner.get('selector'))!=_canonical(expected):return False
    graph=owner.get('actual_expression')
    if kind==PORT:
        # This exact pure delegate is accepted only together with the two
        # actual child records by verify_source_projection_composition below.
        bias=owner.get('actual_source_projection_scale',{}).get('trainable_bias')
        return (graph is None and rule.get('requires_actual_owner_replay_children')is True
            and bool(bias)==(rule['family']==BIAS_FAMILY))
    if not isinstance(graph,dict):return False
    try:relation=source_projection_expression_relation(graph)
    except(ValueError,KeyError,TypeError):return False
    return relation['contract']==rule['expression_contract']


def _verify_trainable_bias_receipts(group,relation,rules,layout):
    if not relation['trainable_bias']:return None
    if any(rule.get('family')!=BIAS_FAMILY or rule.get('independent_bias_reference_scope')
            !='ORIGINAL_FP32_2D_ROW_SUM_VIEW_BF16_CAST_VJP_ONLY'for rule in rules):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Trainable bias requires its separate independent sum/cast VJP authority')
    values=[row.get('actual_source_projection_scale',{}).get('trainable_bias')for row in group[:2]]
    if not all(isinstance(value,dict)for value in values)or not _same_scale_records(*values):
        fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual trainable bias parent/owner bindings missing')
    value=values[0]
    if (set(value)!={'parameter_name','shape','dtype','actual_original_source_requires_grad'}
            or not isinstance(value['parameter_name'],str)or not value['parameter_name']
            or value['shape']!=[relation['outputs']]or value['dtype']!=BF16
            or value['actual_original_source_requires_grad']is not True):
        raise ValueError('Trainable bias is not the original unscaled BF16 source vector')
    from .native_typed_state_layout import SerializedMixedLaneTerminalLayout
    manifest=(layout or{}).get('source_typed_optimizer_lanes')
    if not isinstance(manifest,dict):fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Bias VJP lacks actual complete typed optimizer layout')
    SerializedMixedLaneTerminalLayout(manifest)
    regions=[region for lane in manifest['lanes']if lane['dtype']==BF16
        for region in lane['regions']if region['parameter_name']==value['parameter_name']]
    if len(regions)!=1 or regions[0]['logical_shape']!=[1,relation['outputs']]:
        raise ValueError('Original bias VJP and sole typed optimizer region do not compose')
    return dict(parameter_name=value['parameter_name'],source_2D_reduction_rows=relation['projection_reduction_rows'],
        source_sum_axis=[0],keepdim=True,cast_after_sum=BF16,
        unscaled_original_output_adjoint=True,actual_complete_typed_optimizer_region_verified=True)


def verify_source_projection_composition(owners,rules,*,current_source_files,layout=None):
    ports=[index for index,row in enumerate(owners)
        if(row.get('module'),row.get('qualname'))==PORT
        and any(source_projection_selector_matches(row,rule)for rule in rules)]
    if not ports:
        if any((row.get('module'),row.get('qualname'))in(OWNER,REPLAY)
                and any(source_projection_selector_matches(row,rule)for rule in rules)
                for row in owners):
            fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Ordinary Conv1D replay has no actual parent/owner composition')
        return None
    accepted=[];covered=set()
    for index in ports:
        group=owners[index:index+3]
        if (len(group)!=3 or [(row.get('module'),row.get('qualname'))for row in group]!=[PORT,OWNER,REPLAY]
                or [row['role']for row in group]!=[group[0]['role'],group[0]['role']+'.owner',group[0]['role']+'.owner.replay']):
            fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual ordinary projection owner/replay child roster missing')
        groups=[];matched_rules=[]
        for owner in group:
            matched=[rule for rule in rules if rule.get('module')==owner['module']
                and rule.get('qualname')==owner['qualname']and source_projection_selector_matches(owner,rule)
                and rule.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER']
            if not matched:fail('NATIVE_OWNER_CAPABILITY_PENDING','Original Conv1D source projection family awaits review')
            rule=matched[0];seals=rule.get('implementation_sources',{})
            if (not seals or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
                    or rule.get('Source_transport_is_independent_numerical_reference')is not False
                    or any(current_source_files.get(name)!=value for name,value in seals.items())
                    or any(seals.get(base['source'])!=base['source_sha256']for base in owner['implementation_mro'])):
                fail('NATIVE_OWNER_CAPABILITY_PENDING','Conv1D source/VJP/selector independent authority changed')
            groups.append(rule['id'])
            matched_rules.append(rule)
        if _canonical(group[1]['actual_expression'])!=_canonical(group[2]['actual_expression']):
            raise ValueError('Projection and actual replay execute different typed graphs')
        relation=source_projection_expression_relation(group[1]['actual_expression'])
        scalar=_verify_source_scalar_receipts(group,relation,matched_rules)
        bias=_verify_trainable_bias_receipts(group,relation,matched_rules,layout)
        accepted.append(dict(role=group[0]['role'],families=groups,
            relation=relation,actual_source_scale_relation=scalar,actual_trainable_bias_relation=bias,
            actual_original_owner_and_replay_child_records_required=True))
        covered.update((index,index+1,index+2))
    if any((row.get('module'),row.get('qualname'))in(OWNER,REPLAY)and i not in covered
            and any(source_projection_selector_matches(row,rule)for rule in rules)
            for i,row in enumerate(owners)):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Unjoined projection replay/owner needs its own source family')
    return dict(schema='REVIEWED_ORIGINAL_CONV1D_SOURCE_PROJECTION_COMPOSITION_V1',projections=accepted,
        independent_OriginalTT_component_math_separate_from_Source_native_transport=True,
        physical_ownership_RNG_and_saved_state_qualification_still_required=True,
        source_lora_scale_domain='POSITIVE_FINITE_ORIGINAL_PEFT_ALPHA_R_OR_ALPHA_RSQRT_V2',
        exact_peak_memory='UNKNOWN')
