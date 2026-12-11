"""Original BF16 embedding VJP and frozen-RMS/trainable-Linear composition.

This is metadata admission for unchanged existing numerical owners. Internal
FP32 RMS moments and unrelated FP32 LoRA/state lanes are not FP32 base mode.
"""
import math

from .native_owner_families import fail
from .native_source_module_family import (_normal as _base_normal,_canonical,_positive,
    _kind,_t,_l,_shape,_node,_roots,_graph,PREFIX,HEAD,NORM,MODULE,REPLAY,BF16,F32,I64)

FAMILY='ORIGINAL_BF16_TRAINABLE_EMBEDDING_AND_RMS_HEAD_V1'
EXPRESSION='ACTUAL_BF16_EMBEDDING_VJP_AND_SOURCE_FIRST_LINEAR_RMS_COMPOSITION_V1'
CLASSES={PREFIX,HEAD,MODULE,REPLAY}


def _normal(value):
    if isinstance(value,dict):
        if set(value)=={'torch_dtype'}:return _base_normal(value)
        if set(value)=={'layout'}:
            if value['layout']!='torch.strided':raise ValueError('Unknown original tensor layout')
            return value['layout']
        return {key:_normal(item)for key,item in value.items()}
    if isinstance(value,(tuple,list)):return [_normal(item)for item in value]
    return _base_normal(value)


def _embedding(b,s,v,h,parameter,padding):
    dims=(b,s,h)
    return _graph(_roots((('input',(b,s),I64),(parameter,(v,h),BF16),('output_gradient',dims,BF16))),
        [_node(3,'embedding.default',[_t(1),_t(0)]+([]if padding==-1 else[_l(padding)]),dims,BF16)],
        [_node(4,'embedding_dense_backward.default',[_t(2),_t(0),_l(v),_l(padding),_l(False)],(v,h),BF16)],
        3,[[parameter,4]],[0])


def _linear(b,s,h,v,parameter):
    n=b*s;dims=(b,s,h);out=(b,s,v)
    forward=[_node(3,'t.default',[_t(1)],(h,v),BF16),
        _node(4,'view.default',[_t(0),_shape(n,h)],(n,h),BF16),
        _node(5,'mm.default',[_t(4),_t(3)],(n,v),BF16),
        _node(6,'_unsafe_view.default',[_t(5),_shape(b,s,v)],out,BF16)]
    backward=[_node(7,'view.default',[_t(2),_shape(n,v)],(n,v),BF16),
        _node(8,'t.default',[_t(7)],(v,n),BF16),
        dict(_node(9,'mm.default',[_t(8),_t(4)],(v,h),BF16),operator='original_tt.source_first_linear_weight_gradient'),
        _node(10,'t.default',[_t(9)],(h,v),BF16),_node(11,'t.default',[_t(3)],(v,h),BF16),
        _node(12,'mm.default',[_t(7),_t(11)],(n,h),BF16),
        _node(13,'view.default',[_t(12),_shape(b,s,h)],dims,BF16),_node(14,'t.default',[_t(10)],(v,h),BF16)]
    result=_graph(_roots((('input',dims,BF16),(parameter,(v,h),BF16),('output_gradient',out,BF16))),
        forward,backward,6,[['input',13],[parameter,14]],[3,4])
    result['source_adjoint_contract']=[[parameter,9,5,1,'SOURCE_FIRST_BF16_LINEAR_WEIGHT_VJP_V1']]
    return result


def _mixed_linear(b,s,h,v,parameter):
    n=b*s;dims=(b,s,h);out=(b,s,v)
    forward=[_node(3,'t.default',[_t(1)],(h,v),BF16),
        _node(4,'view.default',[_t(0),_shape(n,h)],(n,h),F32),
        _node(5,'mm.default',[_t(4),_t(3)],(n,v),F32),
        _node(6,'_unsafe_view.default',[_t(5),_shape(b,s,v)],out,F32)]
    backward=[_node(7,'view.default',[_t(2),_shape(n,v)],(n,v),F32),
        _node(8,'t.default',[_t(7)],(v,n),F32),
        dict(_node(9,'mm.default',[_t(8),_t(4)],(v,h),F32),operator='original_tt.source_first_linear_weight_gradient'),
        _node(10,'t.default',[_t(9)],(h,v),F32),_node(11,'t.default',[_t(3)],(v,h),BF16),
        _node(12,'mm.default',[_t(7),_t(11)],(n,h),F32),
        dict(_node(13,'_to_copy.default',[_t(10)],(h,v),BF16),kwargs=[['dtype',_l(BF16)]]),
        _node(14,'view.default',[_t(12),_shape(b,s,h)],dims,F32),_node(15,'t.default',[_t(13)],(v,h),BF16)]
    result=_graph(_roots((('input',dims,F32),(parameter,(v,h),BF16),('output_gradient',out,F32))),
        forward,backward,6,[['input',14],[parameter,15]],[3,4])
    result['source_adjoint_contract']=[[parameter,9,5,1,'SOURCE_FIRST_FP32_LINEAR_WEIGHT_VJP_TO_BF16_PARAMETER_V1']]
    return result


def _source_norm_mixed_head(b,s,h,v,epsilon,affine_dtype,roles,trainable):
    n=b*s;dims=(b,s,h);stats=(b,s,1);out=(b,s,v);weight,bias,head=roles
    forward=[_node(5,'native_layer_norm.default',[_t(0),_shape(h),_t(1),_t(2),_l(epsilon)],dims,F32,
                  outputs=[[5,list(dims),F32],[6,list(stats),F32],[7,list(stats),F32]]),
        _node(8,'t.default',[_t(3)],(h,v),BF16),_node(9,'view.default',[_t(5),_shape(n,h)],(n,h),F32),
        _node(10,'mm.default',[_t(9),_t(8)],(n,v),F32),
        _node(11,'_unsafe_view.default',[_t(10),_shape(b,s,v)],out,F32)]
    backward=[_node(12,'view.default',[_t(4),_shape(n,v)],(n,v),F32),
        _node(13,'t.default',[_t(12)],(v,n),F32),_node(14,'mm.default',[_t(13),_t(9)],(v,h),F32),
        _node(15,'t.default',[_t(14)],(h,v),F32),_node(16,'t.default',[_t(8)],(v,h),BF16),
        _node(17,'mm.default',[_t(12),_t(16)],(n,h),F32),
        dict(_node(18,'_to_copy.default',[_t(15)],(h,v),BF16),kwargs=[['dtype',_l(BF16)]]),
        _node(19,'view.default',[_t(17),_shape(b,s,h)],dims,F32),_node(20,'t.default',[_t(18)],(v,h),BF16)]
    outputs=[[21,list(dims),F32]];gradients=[['input',21]];cursor=22
    for local,role in zip(('weight','bias'),(weight,bias)):
        if local in trainable:
            outputs.append([cursor,[h],affine_dtype]);gradients.append([role,cursor]);cursor+=1
        else:outputs.append(None)
    backward.append(_node(21,'native_layer_norm_backward.default',
        [_t(19),_t(0),_shape(h),_t(6),_t(7),_t(1),_t(2),_shape(True,'weight'in trainable,'bias'in trainable)],
        dims,F32,outputs=outputs))
    gradients.append([head,20])
    return _graph(_roots((('input',dims,F32),(weight,(h,),affine_dtype),(bias,(h,),affine_dtype),
        (head,(v,h),BF16),('output_gradient',out,F32))),forward,backward,11,gradients,[0,1,2,6,7,8,9])


def _rms_head(b,s,h,v,epsilon,parameter):
    n=b*s;dims=(b,s,h);stats=(b,s,1);out=(b,s,v)
    def node(index,op,args,shape,dtype=F32):return _node(index,op,args,shape,dtype)
    def cast(index,source,dtype,*,layout=False):
        kw=[['dtype',_l(dtype)]]
        if layout:kw.extend([['layout',_l('torch.strided')],['device',['device',None]]])
        return dict(node(index,'_to_copy.default',[_t(source)],dims,dtype),kwargs=kw)
    forward=[cast(4,0,F32),node(5,'pow.Tensor_Scalar',[_t(4),_l(2)],dims),
        node(6,'mean.dim',[_t(5),_shape(-1),_l(True)],stats),node(7,'add.Tensor',[_t(6),_l(epsilon)],stats),
        node(8,'rsqrt.default',[_t(7)],stats),node(9,'detach.default',[_t(8)],stats),
        node(10,'mul.Tensor',[_t(4),_t(8)],dims),cast(11,10,BF16),
        node(12,'mul.Tensor',[_t(1),_t(11)],dims,BF16),node(13,'t.default',[_t(2)],(h,v),BF16),
        node(14,'view.default',[_t(12),_shape(n,h)],(n,h),BF16),
        node(15,'mm.default',[_t(14),_t(13)],(n,v),BF16),
        node(16,'_unsafe_view.default',[_t(15),_shape(b,s,v)],out,BF16)]
    backward=[node(17,'view.default',[_t(3),_shape(n,v)],(n,v),BF16),
        node(18,'t.default',[_t(17)],(v,n),BF16),
        dict(node(19,'mm.default',[_t(18),_t(14)],(v,h),BF16),
            operator='original_tt.source_first_linear_weight_gradient'),
        node(20,'t.default',[_t(19)],(h,v),BF16),node(21,'t.default',[_t(13)],(v,h),BF16),
        node(22,'mm.default',[_t(17),_t(21)],(n,h),BF16),
        node(23,'view.default',[_t(22),_shape(b,s,h)],dims,BF16),node(24,'t.default',[_t(20)],(v,h),BF16),
        node(25,'mul.Tensor',[_t(23),_t(1)],dims,BF16),cast(26,25,F32,layout=True),
        node(27,'mul.Tensor',[_t(26),_t(4)],dims),node(28,'mul.Tensor',[_t(26),_t(8)],dims),
        node(29,'sum.dim_IntList',[_t(27),_shape(2),_l(True)],stats),node(30,'detach.default',[_t(9)],stats),
        node(31,'pow.Tensor_Scalar',[_t(30),_l(3)],stats),node(32,'mul.Scalar',[_t(29),_l(-.5)],stats),
        node(33,'mul.Tensor',[_t(32),_t(31)],stats),node(34,'expand.default',[_t(33),_shape(b,s,h)],dims),
        node(35,'div.Scalar',[_t(34),_l(h)],dims),node(36,'pow.Tensor_Scalar',[_t(4),_l(1.)],dims),
        node(37,'mul.Scalar',[_t(36),_l(2.)],dims),node(38,'mul.Tensor',[_t(35),_t(37)],dims),
        node(39,'add.Tensor',[_t(28),_t(38)],dims),cast(40,39,BF16,layout=True)]
    result=_graph(_roots((('input',dims,BF16),('parameter::norm.weight',(h,),BF16),
        (parameter,(v,h),BF16),('output_gradient',out,BF16))),forward,backward,16,
        [['input',40],[parameter,24]],[1,4,8,9,13,14])
    result['source_adjoint_contract']=[[parameter,19,15,2,'SOURCE_FIRST_BF16_LINEAR_WEIGHT_VJP_V1']]
    return result


def trainable_module_expression_relation(graph):
    graph=_normal(graph);roots=graph.get('roots',[])
    if len(roots)==3 and roots[0].get('dtype')==I64:
        b,s=roots[0]['shape'];v,h=roots[1]['shape'];parameter=roots[1]['name'];_positive((b,s,v,h))
        padding=graph['backward'][0]['args'][3][1]
        if type(padding)is not int or padding< -1 or padding>=v:raise ValueError('Embedding padding index changed')
        expected=_embedding(b,s,v,h,parameter,padding)
        result=dict(kind='trainable_embedding',batch=b,sequence=s,hidden=h,vocabulary=v,padding_idx=padding,parameter_role=parameter)
    elif len(roots)==3 and roots[0].get('dtype')==BF16:
        b,s,h=roots[0]['shape'];v,hw=roots[1]['shape'];parameter=roots[1]['name'];_positive((b,s,h,v,hw))
        expected=_linear(b,s,h,v,parameter)
        result=dict(kind='trainable_BF16_linear',batch=b,sequence=s,hidden=h,vocabulary=v,
                    parameter_role=parameter,source_first_weight_adjoint=True)
    elif len(roots)==3 and roots[0].get('dtype')==F32:
        b,s,h=roots[0]['shape'];v,hw=roots[1]['shape'];parameter=roots[1]['name'];_positive((b,s,h,v,hw))
        expected=_mixed_linear(b,s,h,v,parameter)
        result=dict(kind='trainable_BF16_linear_FP32_caller',batch=b,sequence=s,hidden=h,vocabulary=v,
                    parameter_role=parameter,source_first_weight_adjoint=True,
                    original_single_FP32_to_BF16_gradient_conversion_preserved=True)
    elif len(roots)==5 and roots[0].get('dtype')==F32:
        b,s,h=roots[0]['shape'];v,hw=roots[3]['shape'];parameter=roots[3]['name'];_positive((b,s,h,v,hw))
        epsilon=graph['forward'][0]['args'][4][1];affine_dtype=roots[1]['dtype']
        if (type(epsilon)not in(int,float)or not math.isfinite(epsilon)or epsilon<=0
                or affine_dtype not in(BF16,F32)):raise ValueError('Source norm/mixed-head scalar or affine precision changed')
        gradient_roles={role for role,_ in graph['gradients']}
        trainable=[local for local,root in zip(('weight','bias'),roots[1:3])if root['name']in gradient_roles]
        roles=tuple(root['name']for root in roots[1:4])
        if any(not role.startswith('parameter::')for role in roles):raise ValueError('Actual source affine/head roles required')
        expected=_source_norm_mixed_head(b,s,h,v,epsilon,affine_dtype,roles,trainable)
        result=dict(kind='highlevel_source_norm_trainable_mixed_head_metadata',batch=b,sequence=s,hidden=h,vocabulary=v,
            epsilon=epsilon,parameter_role=parameter,affine_dtype=affine_dtype,trainable_affine=trainable,
            raw_native_LayerNorm_tuple_execution_granted=False)
    elif len(roots)==4 and roots[0].get('dtype')==BF16:
        b,s,h=roots[0]['shape'];v,hw=roots[2]['shape'];parameter=roots[2]['name'];_positive((b,s,h,v,hw))
        epsilon=graph['forward'][3]['args'][1][1]
        if type(epsilon)not in(int,float)or not math.isfinite(epsilon)or epsilon<=0:raise ValueError('RMS epsilon changed')
        expected=_rms_head(b,s,h,v,epsilon,parameter)
        result=dict(kind='frozen_RMS_trainable_BF16_linear_head',batch=b,sequence=s,hidden=h,vocabulary=v,
                    epsilon=epsilon,parameter_role=parameter,source_first_weight_adjoint=True)
    else:raise ValueError('Unknown BF16 trainable module mathematical family')
    if not isinstance(parameter,str)or not parameter.startswith('parameter::'):raise ValueError('Actual named source parameter role required')
    if _canonical(graph)!=_canonical(expected):raise ValueError('Changed trainable module roots/precision/operation order/adjoint graph')
    return dict(result,contract=EXPRESSION,full_graph_verified=True,model_or_graphSHA_or_geometry_allowlists=False,
        actual_output_dtype=next(node['dtype']for node in graph['forward']if node['index']==graph['output']))


def trainable_module_selector_matches(owner,rule):
    if rule.get('family')!=FAMILY or rule.get('expression_contract')!=EXPRESSION or _kind(owner)not in CLASSES:return False
    try:relation=trainable_module_expression_relation(owner['actual_expression'])
    except(ValueError,KeyError,TypeError,IndexError):return False
    if _kind(owner)==PREFIX and relation['kind']!='trainable_embedding':return False
    if (_kind(owner)==HEAD)!=(relation['kind']=='highlevel_source_norm_trainable_mixed_head_metadata'):return False
    expected={}if _kind(owner)==REPLAY else dict(actual_source_root_dtypes=[root['dtype']for root in owner['actual_expression']['roots']],
        actual_stochastic_runtime_port_roles=[])
    return _canonical(owner.get('selector'))==_canonical(expected)


def source_module_parameter_metadata(value):
    if _kind(dict(module=type(value).__module__,qualname=type(value).__qualname__))not in(MODULE,HEAD):return None
    observation=value.observation
    return dict(contract='ACTUAL_SOURCE_MODULE_PARAMETER_BINDINGS_V1',
        parameter_ports=list(observation.parameter_ports),source_parameter_order=list(observation.source_parameter_order),
        frozen_roles=[name for name,_ in observation.frozen_ports],
        parameter_values_or_gradients_read=False)


def verify_trainable_module_composition(owners,rules,*,layout,current_source_files):
    selected=[index for index,owner in enumerate(owners)if any(trainable_module_selector_matches(owner,rule)for rule in rules)]
    if not selected:return None
    if 'source_typed_optimizer_lanes'in layout:
        from .native_typed_state_layout import SerializedMixedLaneTerminalLayout
        manifest=layout['source_typed_optimizer_lanes'];SerializedMixedLaneTerminalLayout(manifest)
        parameters={region['parameter_name']:(lane['dtype'],region)for lane in manifest['lanes']
            for region in lane['regions']if region['parameter_name']is not None}
    else:
        parameters={region['parameter_name']:(layout.get('state_dtype'),region)
            for region in layout['regions']if region['parameter_name']is not None}
    covered=set();accepted=[]
    def reviewed(owner):
        matches=[rule for rule in rules if rule.get('module')==owner['module']and rule.get('qualname')==owner['qualname']
            and rule.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'and trainable_module_selector_matches(owner,rule)]
        if not matches:fail('NATIVE_OWNER_CAPABILITY_PENDING','Trainable BF16 module family awaits review')
        rule=matches[0];seals=rule.get('implementation_sources',{})
        if (not seals or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
                or rule.get('Source_transport_is_independent_numerical_reference')is not False
                or any(current_source_files.get(name)!=digest for name,digest in seals.items())
                or any(seals.get(base['source'])!=base['source_sha256']for base in owner['implementation_mro'])):
            fail('NATIVE_OWNER_CAPABILITY_PENDING','Trainable BF16 module source/math authority changed')
        return rule['id']
    def source_norm_head(index,parent,relation):
        group=owners[index:index+4];role=parent['role']
        if ([_kind(owner)for owner in group]!=[HEAD,NORM,MODULE,REPLAY]
                or [owner['role']for owner in group]!=[role,role+'.norm',role+'.head',role+'.head.replay']):
            fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Trainable source norm/head requires its actual qualified children')
        norm,module,replay=group[1:];norm_meta=norm.get('actual_source_norm',{})
        from .native_source_norm_family import source_norm_selector_matches
        norm_rules=[rule for rule in rules if rule.get('module')==norm['module']and rule.get('qualname')==norm['qualname']
            and rule.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'and source_norm_selector_matches(norm,rule)]
        if not norm_rules:fail('NATIVE_OWNER_CAPABILITY_PENDING','Trainable mixed head requires separate high-level norm authority')
        b,s,h,v=(relation[name]for name in('batch','sequence','hidden','vocabulary'))
        if (norm_meta.get('input_shape')!=[b,s,h]or norm_meta.get('epsilon')!=relation['epsilon']
                or norm_meta.get('affine_dtypes')!={name:relation['affine_dtype']for name in('weight','bias')}
                or norm_meta.get('trainable_affine')!=relation['trainable_affine']):
            raise ValueError('Source norm metadata and actual qualified norm child disagree')
        binding=module.get('actual_source_parameter_bindings',{});parent_binding=parent.get('actual_source_parameter_bindings',{})
        if (binding.get('contract')!='ACTUAL_SOURCE_MODULE_PARAMETER_BINDINGS_V1'
                or binding.get('parameter_values_or_gradients_read')is not False or binding.get('frozen_roles')!=[]
                or len(binding.get('parameter_ports',[]))!=1
                or parent_binding.get('contract')!='ACTUAL_SOURCE_MODULE_PARAMETER_BINDINGS_V1'
                or parent_binding.get('parameter_values_or_gradients_read')is not False):
            fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual composed norm/head canonical parameter binding missing')
        local,name=binding['parameter_ports'][0]
        if binding.get('source_parameter_order')!=[name]or name not in parameters:raise ValueError('Mixed head canonical source order changed')
        dtype,region=parameters[name]
        if dtype!=BF16 or region.get('parameter_shape',region['logical_shape'])!=[v,h]:raise ValueError('Mixed head typed state changed')
        for child in(module,replay):
            if _canonical(_normal(child['actual_expression']))!=_canonical(_mixed_linear(b,s,h,v,local)):
                raise ValueError('Actual mixed head/replay differ from source-qualified complete Linear graph')
        graph=_normal(parent['actual_expression']);roots=graph['roots']
        expected_ports=[];frozen=[]
        names=dict(zip(norm_meta['trainable_affine'],norm_meta['parameter_names'],strict=True))
        for norm_name in names.values():
            if norm_name not in parameters:raise ValueError('Trainable final norm is absent from original typed state')
            norm_dtype,norm_region=parameters[norm_name]
            if norm_dtype!=relation['affine_dtype']or norm_region.get('parameter_shape',norm_region['logical_shape'])!=[h]:
                raise ValueError('Trainable final norm changed original affine shape or dtype')
        for local_norm,root in zip(('weight','bias'),roots[1:3]):
            if local_norm in names:expected_ports.append([root['name'],names[local_norm]])
            else:frozen.append(root['name'])
        expected_ports.append([relation['parameter_role'],name])
        if (parent_binding.get('parameter_ports')!=expected_ports
                or parent_binding.get('source_parameter_order')!=[value for _,value in expected_ports]
                or parent_binding.get('frozen_roles')!=frozen):
            raise ValueError('Composed source norm/head changed original parameter names/order/frozen roots')
        composition=parent.get('actual_source_module_composition')
        expected=dict(contract='ACTUAL_SOURCE_MODULE_NORM_HEAD_COMPOSITION_V1',
            raw_native_layer_norm_tuple_tape_is_NOT_executed=True,norm_implementation=list(NORM),
            head_implementation=list(MODULE),actual_head_parameter_ports=binding['parameter_ports'])
        if _canonical(composition)!=_canonical(expected):fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual norm/head execution-selection proof missing')
        return dict(role=role,relation=relation,parameter_name=name,
            owner_families=[reviewed(parent),norm_rules[0]['id'],reviewed(module),reviewed(replay)],
            actual_named_parameter_and_dtype_layout_verified=True)
    for index in selected:
        if index in covered:continue
        parent=owners[index];role=parent['role'];relation=trainable_module_expression_relation(parent['actual_expression'])
        if _kind(parent)==HEAD:
            accepted.append(source_norm_head(index,parent,relation));covered.update(range(index,index+4));continue
        if _kind(parent)==PREFIX:
            group=owners[index:index+3]
            if ([_kind(owner)for owner in group]!=[PREFIX,MODULE,REPLAY]
                    or [owner['role']for owner in group]!=[role,role+'.lookups',role+'.lookups.replay']):
                fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual trainable embedding prefix/owner/replay composition missing')
            prefix_meta=parent.get('actual_source_module_composition')
            if (not isinstance(prefix_meta,dict)or prefix_meta.get('contract')!='ACTUAL_SOURCE_MODULE_INPUT_COMPOSITION_V1'
                    or _canonical(prefix_meta.get('tree'))!=_canonical(['lookup',0])
                    or prefix_meta.get('lookup_slots')!=[0]or prefix_meta.get('norm_slots')!=[]
                    or prefix_meta.get('dropout_slots')!=[]or prefix_meta.get('backward_executes')is not True
                    or [prefix_meta.get(name)for name in('batch','sequence','hidden')]!=[relation[name]for name in('batch','sequence','hidden')]):
                fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual single trainable input tree selection missing or changed')
            module=group[1]
        elif _kind(parent)==MODULE and relation['kind']in('trainable_BF16_linear','trainable_BF16_linear_FP32_caller','frozen_RMS_trainable_BF16_linear_head'):
            group=owners[index:index+2]
            if [_kind(owner)for owner in group]!=[MODULE,REPLAY]or [owner['role']for owner in group]!=[role,role+'.replay']:
                fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual trainable RMS/head module/replay composition missing')
            module=parent
        else:fail('NATIVE_OWNER_DESCRIPTOR_PENDING','A trainable module replay cannot be admitted without its actual parent')
        binding=module.get('actual_source_parameter_bindings')
        if (not isinstance(binding,dict)or binding.get('contract')!='ACTUAL_SOURCE_MODULE_PARAMETER_BINDINGS_V1'
                or binding.get('parameter_values_or_gradients_read')is not False
                or not isinstance(binding.get('parameter_ports'),list)or len(binding['parameter_ports'])!=1):
            fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Actual trainable module canonical parameter binding missing')
        local,name=binding['parameter_ports'][0]
        module_relation=trainable_module_expression_relation(module['actual_expression'])
        if (local!=module_relation['parameter_role']or not isinstance(name,str)or not name
                or binding.get('source_parameter_order')!=[name]or name not in parameters):
            raise ValueError('Actual trainable module role/order is not the sole original packed authority')
        dtype,region=parameters[name]
        if dtype!=BF16 or region.get('parameter_shape',region['logical_shape'])!=[relation['vocabulary'],relation['hidden']]:
            raise ValueError('Trainable module changed original parameter precision or shape')
        for owner in group:
            graph=_normal(owner['actual_expression']);root=next(root for root in graph['roots']if root['name']==trainable_module_expression_relation(graph)['parameter_role'])
            root['name']=relation['parameter_role']
            for gradient in graph['gradients']:
                if gradient[0]==module_relation['parameter_role']:gradient[0]=relation['parameter_role']
            if _canonical(graph)!=_canonical(_normal(parent['actual_expression'])):
                raise ValueError('Actual parent and child execute different complete trainable module graphs')
        if relation['kind']=='trainable_embedding':
            if binding.get('frozen_roles')!=[]or prefix_meta.get('trainable_parameters')!=[name]:
                raise ValueError('Trainable embedding acquired stale frozen parameter owners')
        elif binding.get('frozen_roles')!=(['parameter::norm.weight']if relation['kind']=='frozen_RMS_trainable_BF16_linear_head'else[]):
            raise ValueError('Trainable head must retain only its actual frozen RMS affine root')
        family_ids=[reviewed(owner)for owner in group];covered.update(range(index,index+len(group)))
        accepted.append(dict(role=role,relation=relation,parameter_name=name,owner_families=family_ids,
            actual_named_parameter_and_dtype_layout_verified=True))
    if any(index not in covered for index in selected):raise ValueError('Unjoined trainable module owner')
    return dict(schema='REVIEWED_BF16_TRAINABLE_MODULE_COMPOSITION_V1',modules=accepted,
        all_gradients_keep_source_names_shapes_dtypes=True,Source_transport_is_independent_math=False,
        FP32_base_qualification_granted=False,
        mixed_FP32caller_BF16parameter_domain_selected=any(row['relation']['kind']in(
            'trainable_BF16_linear_FP32_caller','highlevel_source_norm_trainable_mixed_head_metadata')for row in accepted),
        physical_and_final_full_state_lifecycle_guards_still_required=True)
