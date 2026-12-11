"""Original compact appended-row modules: complete typed DAG and state joins.

Metadata admission only. Source/native transport, independent numerical owners,
SDK repair, initialization and full physical lifecycle remain separate gates.
"""
from copy import deepcopy
import hashlib
import math

from .native_owner_families import fail
from .native_source_module_family import (_canonical,_kind,_t,_l,_shape,_node,_roots,_graph,
    _positive,PREFIX,MODULE,REPLAY,BF16,F32,I64)
from .native_trainable_module_family import _rms_head

FAMILY='ORIGINAL_BF16_COMPACT_APPENDED_TOKEN_ROWS_V1'
EXPRESSION='SOURCE_COMPACT_ROW_GATHER_MASK_AND_SELECTOR_LINEAR_VJP_V1'
SCHEMA='REVIEWED_SOURCE_COMPACT_TOKEN_ROW_ENDPOINTS_V1'
LITERAL='ORIGINAL_SOURCE_COMPACT_ROW_SELECTOR_BITS_V1'
EDGES=('tt_finetune.runtime.dense_trainable_bridge','DenseModuleCausalDeviceEdges')
CLASSES={PREFIX,MODULE,REPLAY,EDGES}
_SOURCE_FIRST='original_tt.source_first_linear_weight_gradient'


def _normal(value):
    if type(value).__module__=='torch'and type(value).__qualname__ in('dtype','layout'):
        from .native_owner_families import _metadata
        return _normal(_metadata(value))
    if isinstance(value,dict):
        if set(value)=={'torch_dtype'}:
            if value['torch_dtype']not in(BF16,F32,I64,'torch.bool'):raise ValueError('Changed compact row dtype')
            return value['torch_dtype']
        if set(value)=={'layout'}:
            if value['layout']!='torch.strided':raise ValueError('Changed compact row tensor layout')
            return value['layout']
        return {k:_normal(v)for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [_normal(v)for v in value]
    if value is None or type(value)in(str,int,float,bool):return value
    raise ValueError('Compact row graph must contain exact literal typed metadata')


def _embedding(b,s,v,h,r,base,delta,padding=-1,*,trainable=True):
    dims=(b,s,h);ids=(b,s)
    result=_graph(_roots((('input',ids,I64),(base,(v,h),BF16),(delta,(r,h),BF16),('output_gradient',dims,BF16))),
        [_node(4,'embedding.default',[_t(1),_t(0)]+([]if padding==-1 else[_l(padding)]),dims,BF16),
         _node(5,'sub.Tensor',[_t(0),_l(v-r)],ids,I64),
         _node(6,'clamp.default',[_t(5),_l(0),_l(r-1)],ids,I64),
         _node(7,'embedding.default',[_t(2),_t(6)],dims,BF16),
         _node(8,'ge.Scalar',[_t(0),_l(v-r)],ids,'torch.bool'),
         _node(9,'unsqueeze.default',[_t(8),_l(-1)],(b,s,1),'torch.bool'),
         _node(10,'mul.Tensor',[_t(7),_t(9)],dims,BF16),
         _node(11,'add.Tensor',[_t(4),_t(10)],dims,BF16)],
        [_node(12,'mul.Tensor',[_t(3),_t(9)],dims,BF16),
         _node(13,'embedding_dense_backward.default',[_t(12),_t(6),_l(r),_l(-1),_l(False)],(r,h),BF16)],
        11,[[delta,13]],[6,9])
    if not trainable:result.update(backward=[],gradients=[],saved=[])
    return result


def _linear(b,s,h,v,r,base,delta,selector,*,selected=True):
    n=b*s;dims=(b,s,h);out=(b,s,v);tail=(b,s,r)
    f=[_node(5,'t.default',[_t(1)],(h,v),BF16),_node(6,'view.default',[_t(0),_shape(n,h)],(n,h),BF16),
       _node(7,'mm.default',[_t(6),_t(5)],(n,v),BF16),_node(8,'_unsafe_view.default',[_t(7),_shape(b,s,v)],out,BF16),
       _node(9,'t.default',[_t(2)],(h,r),BF16),_node(10,'view.default',[_t(0),_shape(n,h)],(n,h),BF16),
       _node(11,'mm.default',[_t(10),_t(9)],(n,r),BF16),_node(12,'_unsafe_view.default',[_t(11),_shape(b,s,r)],tail,BF16),
       _node(13,'view.default',[_t(12),_shape(n,r)],(n,r),BF16),_node(14,'mm.default',[_t(13),_t(3)],(n,v),BF16),
       _node(15,'_unsafe_view.default',[_t(14),_shape(b,s,v)],out,BF16),_node(16,'add.Tensor',[_t(8),_t(15)],out,BF16)]
    backward=[_node(17,'view.default',[_t(4),_shape(n,v)],(n,v),BF16),_node(18,'t.default',[_t(3)],(v,r),BF16),
       _node(19,'mm.default',[_t(17),_t(18)],(n,r),BF16),_node(20,'view.default',[_t(19),_shape(b,s,r)],tail,BF16),
       _node(21,'view.default',[_t(20),_shape(n,r)],(n,r),BF16),_node(22,'t.default',[_t(21)],(r,n),BF16),
       _node(23,'mm.default',[_t(22),_t(10)],(r,h),BF16),_node(24,'t.default',[_t(23)],(h,r),BF16),
       _node(25,'t.default',[_t(9)],(r,h),BF16),_node(26,'mm.default',[_t(21),_t(25)],(n,h),BF16),
       _node(27,'view.default',[_t(26),_shape(b,s,h)],dims,BF16),_node(28,'t.default',[_t(24)],(r,h),BF16),
       _node(29,'view.default',[_t(4),_shape(n,v)],(n,v),BF16),_node(30,'t.default',[_t(5)],(v,h),BF16),
       _node(31,'mm.default',[_t(29),_t(30)],(n,h),BF16),_node(32,'view.default',[_t(31),_shape(b,s,h)],dims,BF16),
       _node(33,'add.Tensor',[_t(27),_t(32)],dims,BF16)]
    result=_graph(_roots((('input',dims,BF16),(base,(v,h),BF16),(delta,(r,h),BF16),
        (selector,(r,v),BF16),('output_gradient',out,BF16))),f,backward,16,[['input',33],[delta,28]],[3,5,9,10])
    if selected:
        backward[6]['operator']=_SOURCE_FIRST
        result['source_adjoint_contract']=[[delta,23,11,2,'SOURCE_FIRST_BF16_LINEAR_WEIGHT_VJP_V1']]
    return result


def _remap(value,indices):
    if isinstance(value,list):
        if len(value)==2 and value[0]=='tensor':return ['tensor',indices[value[1]]]
        return [_remap(v,indices)for v in value]
    if isinstance(value,dict):return {k:_remap(v,indices)for k,v in value.items()}
    return value


def _rms_linear(b,s,h,v,r,epsilon,base,delta,selector,*,selected=True):
    # Reuse the already reviewed literal RMS graph; no norm formula is added.
    original=_rms_head(b,s,h,v,epsilon,delta);tail=_linear(b,s,h,v,r,base,delta,selector,selected=selected)
    roots=_roots((('input',(b,s,h),BF16),('parameter::norm.weight',(h,),BF16),
        (base,(v,h),BF16),(delta,(r,h),BF16),(selector,(r,v),BF16),('output_gradient',(b,s,v),BF16)))
    before={0:0,1:1,**{i:i+2 for i in range(4,13)}}
    prefix=[]
    for node in original['forward'][:9]:
        row=_remap(node,before);row['index']=before[node['index']];prefix.append(row)
    after={0:14,1:2,2:3,3:4,4:5,**{i:i+10 for i in range(5,34)}}
    f=[];back=[]
    for nodes,destination in ((tail['forward'],f),(tail['backward'],back)):
        for node in nodes:
            row=_remap(node,after);row['index']=after[node['index']];destination.append(row)
    normmap={**before,23:43,**{i:i+19 for i in range(25,41)}}
    for node in original['backward'][8:]:
        row=_remap(node,normmap);row['index']=normmap[node['index']];back.append(row)
    result=_graph(roots,prefix+f,back,26,[['input',59],[delta,38]],[1,4,6,10,11,15,19,20])
    if selected:result['source_adjoint_contract']=[[delta,33,21,3,'SOURCE_FIRST_BF16_LINEAR_WEIGHT_VJP_V1']]
    return result


def compact_row_expression_relation(graph,*,historical_observation_only=False):
    graph=_normal(graph);roots=graph.get('roots',[])
    if not roots or len({r['name']for r in roots})!=len(roots):raise ValueError('Compact row roots missing/duplicated')
    if len(roots)==4 and roots[0]['dtype']==I64:
        b,s=roots[0]['shape'];v,h=roots[1]['shape'];r,hr=roots[2]['shape'];base,delta=(roots[i]['name']for i in(1,2))
        padding=graph['forward'][0]['args'][2][1]if len(graph['forward'][0]['args'])==3 else-1
        trainable=bool(graph.get('gradients'))
        expected=_embedding(b,s,v,h,r,base,delta,padding,trainable=trainable);kind='compact_tail_embedding';selector=None;epsilon=None
    elif len(roots)in(5,6)and roots[0]['dtype']==BF16:
        trainable=True
        b,s,h=roots[0]['shape'];offset=1 if len(roots)==5 else 2
        v,hb=roots[offset]['shape'];r,hr=roots[offset+1]['shape'];base,delta,selector=(roots[i]['name']for i in(offset,offset+1,offset+2))
        if hb!=h:raise ValueError('Compact row frozen head input extent changed')
        if len(roots)==6:
            epsilon=graph['forward'][3]['args'][1][1]
            if type(epsilon)not in(int,float)or not math.isfinite(epsilon)or epsilon<=0:raise ValueError('Original frozen RMS epsilon changed')
            expected=_rms_linear(b,s,h,v,r,epsilon,base,delta,selector,selected=not historical_observation_only);kind='frozen_RMS_compact_tail_head'
        else:expected=_linear(b,s,h,v,r,base,delta,selector,selected=not historical_observation_only);kind='compact_tail_head';epsilon=None
    else:raise ValueError('Unknown compact row caller/graph/precision')
    _positive((b,s,h,v,r,hr))
    if hr!=h or not 0<r<v:raise ValueError('Compact appended rows do not fit their actual frozen foundation')
    prefix=delta.removeprefix('parameter::').removesuffix('new_delta')
    if(not delta.startswith('parameter::')or not delta.endswith('new_delta')
            or base!='parameter::'+prefix+'base_weight'
            or(selector is not None and selector!='buffer::'+prefix+'tail_selector')):
        raise ValueError('Compact row frozen/parameter/buffer source role binding changed')
    if _canonical(graph)!=_canonical(expected):raise ValueError('Changed compact row index/mask/root/order/precision/adjoint grammar')
    return dict(kind=kind,batch=b,sequence=s,hidden=h,vocabulary=v,rows=r,base_vocab_size=v-r,
        parameter_role=delta,frozen_base_role=base,selector_role=selector,epsilon=epsilon,trainable_delta=trainable,
        selected_original_linear_adjoint=kind=='compact_tail_embedding'or not historical_observation_only,
        historical_observation_is_NOT_current_callback=historical_observation_only,
        full_graph_verified=True,model_or_graphSHA_or_geometry_allowlist=False)


def compact_row_selector_matches(owner,rule):
    if rule.get('family')!=FAMILY or rule.get('expression_contract')!=EXPRESSION or _kind(owner)not in CLASSES:return False
    if _kind(owner)==EDGES:return owner.get('actual_compact_token_row_edges',{}).get('contract')=='ACTUAL_COMPACT_TOKEN_ROW_CAUSAL_BINDINGS_V1'
    try:relation=compact_row_expression_relation(owner['actual_expression'])
    except(ValueError,KeyError,TypeError,IndexError):return False
    if _kind(owner)==PREFIX and relation['kind']!='compact_tail_embedding':return False
    selector={}if _kind(owner)==REPLAY else dict(actual_source_root_dtypes=[r['dtype']for r in owner['actual_expression']['roots']],actual_stochastic_runtime_port_roles=[])
    return _canonical(owner.get('selector'))==_canonical(selector)


def _selector_digest(rows,vocabulary):
    digest=hashlib.sha256();zero=bytes(65536);base=vocabulary-rows
    def zeros(count):
        while count:
            take=min(count,len(zero));digest.update(zero[:take]);count-=take
    for row in range(rows):
        zeros(2*(base+row));digest.update(b'\x80\x3f');zeros(2*(vocabulary-base-row-1))
    return digest.hexdigest()


def source_literal_contracts(module,*,roles=None):
    """Cold observation only: validate original HOST selector bytes, no device.

    Buffer contents are never inspected by the post-update metadata callback.
    The original tiny selector is retained as an explicit frozen source root.
    """
    import torch,sys
    if sys.byteorder!='little':raise ValueError('Qualified compact selector HOST word ABI is little-endian')
    from blacksmith.models.torch.huggingface.hf_models import TrainableTailLMHead
    result=[]
    for path,child in module.named_modules():
        if type(child)is not TrainableTailLMHead:continue
        role='buffer::'+(path+'.'if path else'')+'tail_selector'
        if roles is not None and role not in roles:continue
        selector=child.tail_selector;v,h=child.base_weight.shape;r,hr=child.new_delta.shape
        if (selector.dtype!=torch.bfloat16 or selector.requires_grad or selector.ndim!=2
                or tuple(selector.shape)!=(r,v)or selector.stride()!=(v,1)or hr!=h or not 0<r<v):
            raise ValueError('Original compact row selector root/precision/layout changed')
        if selector.device.type=='meta':continue # Graph-only metadata is NEVER an accepted literal receipt.
        if selector.device.type!='cpu':raise ValueError('Validate compact selector on its actual cold HOST source before device upload')
        words=selector.detach().view(torch.int16).reshape(-1).numpy();digest=hashlib.sha256()
        for start in range(0,words.size,32768):digest.update(words[start:start+32768].tobytes())
        expected=_selector_digest(r,v)
        if digest.hexdigest()!=expected:raise ValueError('Compact tail selector must preserve exact +0/one-hot appended column words')
        role='buffer::'+(path+'.'if path else'')+'tail_selector'
        result.append(dict(contract=LITERAL,role=role,shape=[r,v],dtype=BF16,base_vocab_size=v-r,
            logical_sha256=expected,actual_cold_HOST_bytes_verified=True,parameter_or_device_values_read=False,
            only_frozen_source_buffer_read_before_upload=True,signed_positive_zero_required=True))
    return tuple(result)


def verify_literal_contracts(observation):
    """Revalidate only retained HOST selector immediately before its upload."""
    contracts=getattr(observation,'source_literal_contracts',())
    ports=dict(observation.frozen_ports)
    import torch
    for contract in contracts:
        role=contract['role'];value=ports.get(role)
        if (value is None or value.device.type!='cpu'or value.dtype!=torch.bfloat16
                or tuple(value.shape)!=tuple(contract['shape'])or value.stride()!=(value.shape[1],1)):
            raise ValueError('Actual source selector lifetime/root changed before upload')
        words=value.detach().view(torch.int16).reshape(-1).numpy();digest=hashlib.sha256()
        for start in range(0,words.size,32768):digest.update(words[start:start+32768].tobytes())
        if digest.hexdigest()!=contract['logical_sha256']:raise ValueError('Actual source selector bytes changed before upload')


def actual_row_edges_metadata(value):
    if _kind(dict(module=type(value).__module__,qualname=type(value).__qualname__))!=EDGES:return None
    inputs=getattr(value,'inputs',None);outputs=getattr(value,'outputs',None)
    if inputs is None or outputs is None:return None
    input_class=(type(inputs).__module__,type(inputs).__qualname__);output_class=(type(outputs).__module__,type(outputs).__qualname__)
    if input_class not in(PREFIX,MODULE)or output_class!=MODULE:return None
    def graph(owner):return owner.observation.expression.provenance()
    try:a=compact_row_expression_relation(graph(inputs));b=compact_row_expression_relation(graph(outputs))
    except(ValueError,KeyError,TypeError,IndexError):return None
    if a['kind']!='compact_tail_embedding'or b['kind']not in('compact_tail_head','frozen_RMS_compact_tail_head'):return None
    return dict(contract='ACTUAL_COMPACT_TOKEN_ROW_CAUSAL_BINDINGS_V1',
        input_class=list((type(inputs).__module__,type(inputs).__qualname__)),
        output_class=list((type(outputs).__module__,type(outputs).__qualname__)),
        packed_ABI=value.packed.abi_version,source_parameter_order=list(value.packed.canonical.parameter_order),
        input_parameter_ports=list(inputs.observation.parameter_ports),
        output_parameter_ports=list(outputs.observation.parameter_ports),
        decoder_trainable_norms=len(value.decoder_norm_bindings),ignored_index=value.ignored_index,
        input_graph=_normal(graph(inputs)),output_graph=_normal(graph(outputs)),
        exact_original_module_owners=True,parameter_or_device_values_read=False)



def original_wrapper_scope():
    """Portable exact original callable bodies, already bound by package seal."""
    import ast,inspect
    from blacksmith.models.torch.huggingface.hf_models import TrainableTailEmbedding,TrainableTailLMHead
    return {cls.__name__:hashlib.sha256(ast.dump(ast.parse(inspect.getsource(cls)),include_attributes=False).encode()).hexdigest()
            for cls in(TrainableTailEmbedding,TrainableTailLMHead)}


def _literal_relation(owner,relation):
    role=relation['selector_role']
    if role is None:return
    entries=owner.get('actual_source_literal_contracts',[])
    expected=dict(contract=LITERAL,role=role,shape=[relation['rows'],relation['vocabulary']],dtype=BF16,
        base_vocab_size=relation['base_vocab_size'],logical_sha256=_selector_digest(relation['rows'],relation['vocabulary']),
        actual_cold_HOST_bytes_verified=True,parameter_or_device_values_read=False,
        only_frozen_source_buffer_read_before_upload=True,signed_positive_zero_required=True)
    if len(entries)!=1 or _canonical(entries[0])!=_canonical(expected):
        fail('NATIVE_OWNER_DESCRIPTOR_PENDING','Compact head needs its actual cold HOST selector-literal proof')


def verify_compact_row_composition(owners,rules,*,layout,current_source_files):
    selected=[i for i,owner in enumerate(owners)if any(compact_row_selector_matches(owner,rule)for rule in rules)]
    if not selected:return None
    if 'source_typed_optimizer_lanes'in layout:
        from .native_typed_state_layout import SerializedMixedLaneTerminalLayout
        manifest=layout['source_typed_optimizer_lanes'];SerializedMixedLaneTerminalLayout(manifest)
        parameters={r['parameter_name']:(lane['dtype'],r)for lane in manifest['lanes']for r in lane['regions']if r['parameter_name']is not None}
        source_order=manifest['source_global_parameter_order']
    else:
        parameters={r['parameter_name']:(layout.get('state_dtype'),r)for r in layout['regions']if r['parameter_name']is not None}
        source_order=list(parameters)
    accepted=[];covered=set();edges=[]
    def reviewed(owner):
        matches=[r for r in rules if r.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
            and (r.get('module'),r.get('qualname'))==_kind(owner)and compact_row_selector_matches(owner,r)]
        if not matches:fail('NATIVE_OWNER_CAPABILITY_PENDING','Compact row mathematical family awaits explicit independent review')
        rule=matches[0];seals=rule.get('implementation_sources',{})
        if rule.get('original_source_wrapper_classes')!=original_wrapper_scope():
            fail('NATIVE_OWNER_CAPABILITY_PENDING','Original compact source wrapper math changed')
        if (not seals or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
                or rule.get('Source_transport_is_independent_numerical_reference')is not False
                or any(current_source_files.get(k)!=v for k,v in seals.items())
                or not owner.get('implementation_mro')
                or any(seals.get(row['source'])!=row['source_sha256']for row in owner['implementation_mro'])):
            fail('NATIVE_OWNER_CAPABILITY_PENDING','Compact row source or independent authority changed')
        return rule['id']
    for i in selected:
        if i in covered:continue
        parent=owners[i];role=parent['role'];kind=_kind(parent)
        if kind==EDGES:edges.append(parent);covered.add(i);continue
        relation=compact_row_expression_relation(parent['actual_expression'])
        if kind==PREFIX:
            group=owners[i:i+3]
            if [_kind(x)for x in group]!=[PREFIX,MODULE,REPLAY]or [x['role']for x in group]!=[role,role+'.lookups',role+'.lookups.replay']:
                raise ValueError('Compact input prefix lost its actual lookup/replay children')
            meta=parent.get('actual_source_module_composition',{})
            if (meta.get('tree')!=['lookup',0]or meta.get('lookup_slots')!=[0]or meta.get('norm_slots')!=[]
                    or meta.get('dropout_slots')!=[]or meta.get('backward_executes')is not relation['trainable_delta']
                    or [meta.get(k)for k in('batch','sequence','hidden')]!=[relation[k]for k in('batch','sequence','hidden')]):
                raise ValueError('Compact input tree/outer geometry changed')
            module=group[1]
        elif kind==MODULE:
            group=owners[i:i+2]
            if [_kind(x)for x in group]!=[MODULE,REPLAY]or [x['role']for x in group]!=[role,role+'.replay']:
                raise ValueError('Compact module lost its selected replay')
            module=parent
        else:raise ValueError('Compact replay cannot be admitted without its actual parent')
        child_relation=compact_row_expression_relation(module['actual_expression'])
        for key in('kind','batch','sequence','hidden','vocabulary','rows','base_vocab_size','epsilon','trainable_delta'):
            if relation[key]!=child_relation[key]:raise ValueError('Compact parent/child geometry or norm differs')
        if _canonical(module['actual_expression'])!=_canonical(group[-1]['actual_expression']):raise ValueError('Compact replay executes a different graph')
        binding=module.get('actual_source_parameter_bindings',{})
        trainable=relation['trainable_delta']
        if (binding.get('contract')!='ACTUAL_SOURCE_MODULE_PARAMETER_BINDINGS_V1'
                or binding.get('parameter_values_or_gradients_read')is not False
                or len(binding.get('parameter_ports',[]))!=int(trainable)):raise ValueError('Compact source parameter authority missing')
        name=None
        if trainable:
            local,name=binding['parameter_ports'][0]
            if(local!=child_relation['parameter_role']or binding.get('source_parameter_order')!=[name]or name not in parameters):
                raise ValueError('Compact source delta root/canonical parameter order changed')
            dtype,region=parameters[name]
            if dtype!=BF16 or region['logical_shape']!=[relation['rows'],relation['hidden']]:raise ValueError('Compact delta was widened, cast or replaced by a full matrix')
        elif binding.get('source_parameter_order')!=[]:raise ValueError('Output-tied input invented an optimizer parameter')
        expected_frozen=[child_relation['frozen_base_role']]
        if not trainable:expected_frozen.append(child_relation['parameter_role'])
        if child_relation['selector_role']is not None:expected_frozen.append(child_relation['selector_role'])
        if child_relation['kind']=='frozen_RMS_compact_tail_head':expected_frozen.insert(0,'parameter::norm.weight')
        if binding.get('frozen_roles')!=expected_frozen:raise ValueError('Compact row acquired missing/stale frozen owners')
        _literal_relation(module,child_relation)
        if kind==PREFIX and meta.get('trainable_parameters')!=([name]if trainable else[]):raise ValueError('Compact input prefix trainable roster changed')
        qualified=[reviewed(x)for x in group];covered.update(range(i,i+len(group)))
        accepted.append(dict(role=role,relation=relation,parameter_name=name,owner_families=qualified,
            named_compact_delta_and_complete_typed_state_verified=True))
    if not accepted:raise ValueError('Compact edges lack their actual endpoint numerical children')
    parameter_names=[x['parameter_name']for x in accepted if x['parameter_name']is not None]
    if len(set(parameter_names))!=len(parameter_names)or not set(parameter_names)<=set(parameters):
        raise ValueError('Compact endpoint optimizer subset duplicates or loses an actual delta')
    if len(source_order)!=len(parameters)or set(source_order)!=set(parameters):raise ValueError('Compact source global order omits/duplicates actual state roots')
    parameter_names=[name for name in source_order if name in parameter_names]
    enclosing_names=[name for name in source_order if name not in parameter_names]
    for edge in edges:
        meta=edge['actual_compact_token_row_edges'];input_rows=[x for x in accepted if x['relation']['kind']=='compact_tail_embedding'];output_rows=[x for x in accepted if x['relation']['kind']!='compact_tail_embedding']
        if(len(input_rows)!=1 or len(output_rows)!=1
                or meta.get('source_parameter_order')!=list(source_order)
                or meta.get('packed_ABI')not in('typed_matrix_parameters_v1','plural_typed_matrix_parameters_v1')
                or meta.get('input_class')not in([*PREFIX],[*MODULE])or meta.get('output_class')!=[*MODULE]
                or type(meta.get('ignored_index'))is not int or meta.get('ignored_index')!=-100
                or type(meta.get('decoder_trainable_norms'))is not int or meta['decoder_trainable_norms']<0
                or meta.get('exact_original_module_owners')is not True or meta.get('parameter_or_device_values_read')is not False):
            raise ValueError('Compact causal binding or sole original optimizer authority changed')
        for name,row in [('input_graph',input_rows[0]),('output_graph',output_rows[0])]:
            if compact_row_expression_relation(meta[name])!=row['relation']:raise ValueError('Causal edges dispatch a different actual compact module')
        input_role=input_rows[0]['role']
        input_parents=[o for o in owners if o.get('role')==input_role and _kind(o)in(PREFIX,MODULE)]
        if len(input_parents)!=1:raise ValueError('Compact causal input owner is absent or ambiguous')
        child_role=input_role+'.lookups'if _kind(input_parents[0])==PREFIX else input_role
        input_modules=[o for o in owners if o.get('role')==child_role and _kind(o)==MODULE]
        if len(input_modules)!=1:raise ValueError('Compact causal input module binding is absent or ambiguous')
        if meta.get('input_parameter_ports')!=input_modules[0]['actual_source_parameter_bindings']['parameter_ports']:
            raise ValueError('Compact causal input names bind a different source owner')
        output_modules=[o for o in owners if o.get('role')==output_rows[0]['role']and _kind(o)==MODULE]
        if len(output_modules)!=1:raise ValueError('Compact causal output owner is absent or ambiguous')
        output_owner=output_modules[0]
        if meta.get('output_parameter_ports')!=output_owner['actual_source_parameter_bindings']['parameter_ports']:
            raise ValueError('Compact causal head names bind a different source owner')
        qualified=reviewed(edge)
        for key in('batch','sequence','hidden','vocabulary','rows','base_vocab_size'):
            if input_rows[0]['relation'][key]!=output_rows[0]['relation'][key]:raise ValueError('Compact input/head token boundary disagrees')
        accepted.append(dict(role=edge['role'],actual_causal_compact_input_and_head_bound=True,owner_families=[qualified]))
    if any(i not in covered for i in selected):raise ValueError('Unjoined compact token-row owner')
    return dict(schema=SCHEMA,modules=accepted,exact_named_compact_optimizer_parameters=parameter_names,
        enclosing_parameter_names_require_separate_owner_and_optimizer_gates=enclosing_names,
        mixed_Router_or_whole_model_acceptance_granted=False,
        independent_Source_transport_claimed=False,full_matrix_embedding_training_granted=False,
        remaining_decoder_loss_optimizer_SourceNative_RNG_and_physical_gates_required=True)
