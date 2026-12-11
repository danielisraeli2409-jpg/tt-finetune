"""Fixed Dense endpoint composition over qualified causal/head/norm primitives.

Only metadata is read. HOST frozen gathers belong to preparation/input
transport, never a claim of unrestricted on-device input streaming.
"""
import math
import os
from .native_owner_families import fail

FAMILY='ORIGINAL_FROZEN_BF16_DENSE_CAUSAL_ENDPOINT_COMPOSITION_V1'
BASE=('tt_finetune.runtime.causal_lm','CausalLMDeviceEdges')
NATIVE=('tt_finetune.runtime.dense_native_norm_causal_edges','DenseNativeNormDeviceEdges')
WRAPPER=('tt_finetune.runtime.dense_causal_edges','DenseCausalDeviceEdges')
BUCKETED=('tt_finetune.runtime.dense_causal_edges','DenseBucketedCausalDeviceEdges')
INPUT=('tt_finetune.runtime.dense_input_edges','DenseInputDeviceEdges')
COMPILED_NORM=('tt_finetune.runtime.dense_compiled_affine_norm','DenseCompiledAffineNorm')
COMPILED_FINAL=('tt_finetune.runtime.dense_compiled_affine_causal_edges','DenseCompiledAffineDeviceEdges')
PARALLEL_FINAL=('tt_finetune.runtime.dense_compiled_affine_causal_edges','DenseCompiledParallelDeviceEdges')
FINALS={COMPILED_FINAL,PARALLEL_FINAL}
CLASSES={BASE,NATIVE,WRAPPER,BUCKETED,INPUT,*FINALS}
ENGINES={('tt_finetune.runtime.dense_training_engine','DenseTrainingEngine'),('tt_finetune.runtime.dense_buckets','BucketedDenseTrainingEngine')}
BF16='torch.bfloat16'
def _key(row):return row.get('module'),row.get('qualname')
def _kind(v):return type(v).__module__,type(v).__qualname__
def _meta(v):return None if v is None else dict(shape=list(v.shape),dtype=str(v.dtype),requires_grad=v.requires_grad)
def _pending(s):fail('NATIVE_OWNER_CAPABILITY_PENDING',s)


def source_dense_endpoint_affine_contexts(executor):
    """Actual input/final norm contexts; no model traversal or tensor reads."""
    root=executor.edges;inputs=[]
    if _kind(root)==WRAPPER:inputs=[root.input_edges]
    elif _kind(root)==BUCKETED:inputs=list(root.inputs.values())
    contexts={}
    for value in inputs:
        if _kind(value)!=INPUT:continue
        for slot,owner in enumerate(value.native_norm_owners):
            if owner is None or _kind(owner)!=COMPILED_NORM:continue
            context=dict(location='input',slot=slot,batch_size=value.plan.batch_size,
                actual_sequence_length=value.plan.sequence_length,forward_source_retirement='separate',backward_used=False)
            if id(owner)in contexts and contexts[id(owner)]!=context:
                raise ValueError('One input norm cannot claim different physical caller contexts')
            contexts[id(owner)]=context
    output=root.output_edges if _kind(root)in(WRAPPER,BUCKETED)else root
    if _kind(output)in FINALS:
        for owner in output.norm_owners.values():
            if _kind(owner)!=COMPILED_NORM:continue
            context=dict(location='final',batch_size=1,actual_sequence_length=owner.rows,
                forward_source_retirement='separate',backward_used=True,
                geometry_origin='ACTUAL_OWNER_LITERAL_STATISTICS_AXES_1_ROWS_H')
            if id(owner)in contexts:raise ValueError('Private input and final norm owners must not alias')
            contexts[id(owner)]=context
    return contexts


def source_dense_endpoint_metadata(value,*,affine_contexts=None):
    kind=_kind(value)
    if kind not in CLASSES:return None
    common=dict(schema='ACTUAL_DENSE_CAUSAL_ENDPOINT_OWNER_V1',wrapper_identity=id(value),
        wrapper_identity_is_NOT_physical_alias_or_CQ_evidence=True)
    if kind==INPUT:
        p=value.plan
        slots=[]
        for index,(path,weight,bias,epsilon,kind)in enumerate(p.norms):
            owner=(value.native_norm_owners[index]if value.native_norm_owners else None)
            actual=None
            if owner is not None and _kind(owner)==COMPILED_NORM:
                from .native_compiled_affine_child_family import source_compiled_affine_metadata
                context=(affine_contexts or{}).get(id(owner))
                actual=source_compiled_affine_metadata(owner,context)
            slots.append(dict(slot=index,path=path,kind=kind,epsilon=epsilon,weight=_meta(weight),bias=_meta(bias),
                actual_owner_class=None if owner is None else list(_kind(owner)),actual_compiled_affine_norm=actual,
                source_norm_owns_actual_plan_affine=(owner is not None and _kind(owner)==COMPILED_NORM
                    and owner.norm.weight is weight and owner.norm.bias is bias and owner.norm.epsilon==epsilon),
                wrapper_bindings_are_NOT_physical_alias_proof=True))
        return dict(common,kind='observed_frozen_input',batch=p.batch_size,sequence=p.sequence_length,hidden=p.hidden_size,
            tree=p.tree,lookups=[dict(table=_meta(w),fixed_indices=None if ids is None else dict(shape=list(ids.shape),dtype=str(ids.dtype)))for _,w,ids in p.lookups],
            position_lookups=p.position_lookups,norm_slots=len(p.norms),actual_input_norm_slots=slots,dropout_sites=len(p.dropout_sites),
            numerical_contract=value.numerical_contract,native_affine_contract=value.native_affine_contract,
            experimental_source_precision=p.experimental_source_precision is not None,device_type=value.device.type)
    if kind in(WRAPPER,BUCKETED):
        inputs=([value.input_edges]if kind==WRAPPER else list(value.inputs.values()))
        return dict(common,kind='frozen_input_output_wrapper',output_wrapper_identity=id(value.output_edges),
            input_wrapper_identities=[id(v)for v in inputs])
    names=('embedding_weight','lm_head_weight','lm_head_weight_t','final_norm_weight','final_norm_bias')
    result=dict(common,kind='inherited_causal_output',roots={n:_meta(getattr(value,n))for n in names},
        final_norm_kind=value.final_norm_kind,epsilon=value.final_norm_epsilon,ignored_index=value.ignored_index,
        private_nll=getattr(value,'_public_bf16_nll_binding',None)is not None,
        coupled_head=any(getattr(value,n,None)is not None for n in('_coupled_norm_head_logits','_select_coupled_norm_head')),
        diagnostic_norm=os.environ.get('TT_FINETUNE_DIAGNOSTIC_COMPILED_NORM'),
        diagnostic_head_fence=os.environ.get('TT_FINETUNE_DIAGNOSTIC_HEAD_FENCE')=='1',
        device_type=value.lm_head_weight.device.type)
    if kind==NATIVE or kind in FINALS:
        bindings=('compiled_replay_binding','recorded_module_binding','raw_affine_binding','four_norm_binding','centered_norm_binding','unscaled_rms_batch_binding')
        result['selected_bindings']={n:sorted(getattr(value,n,{}))for n in bindings}
        selected=value.unscaled_rms_batch_binding
        result['unscaled_binding_contract']=selected.get('original_norm_contract')
        result['unscaled_selection_class']=None if selected.get('selection')is None else '.'.join(_kind(selected['selection']))
        result['actual_norm_children']=[dict(rows=rows,wrapper_identity=id(v),owner_class='.'.join(_kind(v)))for rows,v in value.norm_owners.items()]
        if kind in FINALS:
            replay=value.compiled_replay_binding.get('owner')
            result['actual_compiled_replay']=None if replay is None else dict(wrapper_identity=id(replay),
                owner_class=list(_kind(replay)),norm_execution_contract=replay.norm_execution_contract)
            result['actual_compiled_final_norms']=[]
            from .native_compiled_affine_child_family import source_compiled_affine_metadata
            for rows,owner in value.norm_owners.items():
                metadata=source_compiled_affine_metadata(owner,(affine_contexts or{}).get(id(owner)))
                result['actual_compiled_final_norms'].append(dict(rows=rows,actual_compiled_affine_norm=metadata,
                    source_norm_owns_actual_endpoint_affine=(_kind(owner)==COMPILED_NORM
                        and owner.norm.weight is value.final_norm_weight and owner.norm.bias is value.final_norm_bias
                        and owner.norm.epsilon==value.final_norm_epsilon)))
    return result


def source_dense_endpoint_context(executor,*,execution_context=None):
    e=executor.engine
    if _kind(e)not in ENGINES or _kind(executor.edges)not in CLASSES:return None
    root=executor.edges;output=root.output_edges if _kind(root)in(WRAPPER,BUCKETED)else root
    replay_context=None
    if _kind(output)in FINALS:
        replay=output.compiled_replay_binding.get('owner')
        if replay is not None:
            shape=replay.engine.chain.packed.shape
            replay_context=dict(output_wrapper_identity=id(output),replay_wrapper_identity=id(replay),
                replay_engine_is_selected_engine=replay.engine is e,
                replay_is_selected_engine_replay=getattr(e,'compiled_replay_owner',None)is replay,
                source_geometry_authority='ACTUAL_SELECTED_REPLAY_ENGINE_CHAIN_PACKED_SHAPE',
                outer_geometry=dict(batch=shape.batch_size,sequence=shape.sequence_length,hidden=shape.hidden_features),
                engine_numerical_contract=getattr(e,'numerical_contract',None))
    return dict(schema='ACTUAL_DENSE_CAUSAL_ENDPOINT_POST_UPDATE_CONTEXT_V1',origin='LIVE_SOURCE_POST_UPDATE_METADATA',
        actual_compiled_final_replay_context=replay_context,
        root_wrapper_identity=id(executor.edges),activation_dtype=str(e.activation_dtype),
        compiled_backward_recompute=e.compiled_backward_recompute,execution_context=execution_context,
        frozen_HOST_lookup_is_preparation_or_input_transport_not_steady_device_streaming=True)


def dense_endpoint_selector_matches(owner,rule):
    return(rule.get('family')==FAMILY and _key(owner)in CLASSES and _key(rule)==_key(owner)
        and owner.get('selector')=={}and isinstance(owner.get('actual_dense_causal_endpoint'),dict)
        and owner['actual_dense_causal_endpoint'].get('schema')=='ACTUAL_DENSE_CAUSAL_ENDPOINT_OWNER_V1'
        and owner.get('actual_expression')is None)


def _input_relation(m,*,compiled_affine=None):
    b,s,h=(m.get(k)for k in('batch','sequence','hidden'))
    if(any(type(v)is not int or v<=0 for v in(b,s,h))or m.get('experimental_source_precision')is not False
            or m.get('device_type')!='xla'or type(m.get('norm_slots'))is not int or m['norm_slots']<0
            or m.get('dropout_sites')!=0
            or m.get('native_affine_contract')not in(None,'architecture_safe_compiled_tt_input_affine_norm_v1')):
        _pending('Dense input norm/dropout/scalar/precision needs its separate actual mathematical relation')
    tables=m['lookups'];tree=m['tree'];positions=m['position_lookups']
    for item in tables:
        t=item['table']
        if(t.get('dtype')!=BF16 or t.get('requires_grad')is not False or len(t.get('shape',[]))!=2 or t['shape'][1]!=h):
            raise ValueError('Actual frozen input table precision/width/trainability changed')
    def lookup(node):
        return(isinstance(node,(list,tuple))and len(node)==2 and node[0]=='lookup'and type(node[1])is int
            and 0<=node[1]<len(tables))
    if lookup(tree)and tables[tree[1]]['fixed_indices']is None and len(tables)==1 and not positions:
        return dict(kind='bit_preserving_frozen_token_lookup',batch=b,sequence=s,hidden=h)
    if(isinstance(tree,(list,tuple))and len(tree)==3 and tree[0]=='add'and lookup(tree[1])and lookup(tree[2])
        and len(tables)==2 and tree[1][1]!=tree[2][1]
        and tables[tree[1][1]]['fixed_indices']is None and tables[tree[2][1]]['fixed_indices']is not None
        and m.get('numerical_contract')in('architecture_safe_compiled_tt_affine_pre_norm_replay',
            'compiled_tt_prenorm_stochastic_bf16_input_v1','compiled_tt_phased_bf16_input_literal_v1')):
        index=tables[tree[2][1]]['fixed_indices']
        if index.get('dtype')!='torch.int64'or index.get('shape')not in([s],[1,s],[b,s]):
            raise ValueError('Actual position gather shape/type changed')
        from .dense_input_edges import is_position_expression
        def tuples(v):return tuple(tuples(x)for x in v)if isinstance(v,list)else v
        if any(not isinstance(row,(list,tuple))or len(row)!=2 or row[0]!=tree[2][1]
                or not is_position_expression(tuples(row[1]))for row in positions):
            raise ValueError('Actual position operand expression changed')
        return dict(kind='literal_BF16_token_plus_position_lookup',batch=b,sequence=s,hidden=h,
            actual_position_expression=positions)
    return _source268_scalar_tree_relation(m,b,s,h,compiled_affine=compiled_affine)


def _source268_scalar_tree_relation(m,b,s,h,*,compiled_affine=None):
    """Validate the actual existing scalar/add/view grammar; execute no math."""
    import struct
    from .dense_input_edges import is_position_expression
    def tuples(v):return tuple(tuples(x)for x in v)if isinstance(v,list)else v
    positions=m['position_lookups'];tables=m['lookups'];operations=[];tokens=[]
    if any(not isinstance(row,(list,tuple))or len(row)!=2 or type(row[0])is not int
            or not 0<=row[0]<len(tables)or tables[row[0]]['fixed_indices']is None
            or not is_position_expression(tuples(row[1]))for row in positions):
        raise ValueError('Actual position scalar/index expression changed')
    contract=m['numerical_contract']
    from .dense_input_edges import validate_dense_input_numerical_contract
    validate_dense_input_numerical_contract(contract)
    def finite(v):return type(v)in(int,float)and math.isfinite(v)
    def exact_BF16(v):
        try:
            packed=struct.pack('>f',v)
            return float(v)==struct.unpack('>f',packed)[0]and int.from_bytes(packed,'big')&65535==0
        except(OverflowError,ValueError,TypeError):return False
    def broadcast(a,b):
        result=[]
        for x,y in zip((1,)*(max(len(a),len(b))-len(a))+a,(1,)*(max(len(a),len(b))-len(b))+b,strict=True):
            if x!=y and x!=1 and y!=1:raise ValueError('Actual source input addition shape changed')
            result.append(max(x,y))
        return tuple(result)
    def walk(node):
        if not isinstance(node,(list,tuple))or not node:raise ValueError('Unknown observed input tree node')
        op=node[0]
        if op=='lookup'and len(node)==2 and type(node[1])is int and 0<=node[1]<len(tables):
            i=node[1];indices=tables[i]['fixed_indices']
            if indices is None:tokens.append(i);shape=(b,s,h)
            else:
                if indices['dtype']!='torch.int64'or indices['shape']not in([s],[1,s],[b,s]):raise ValueError('Actual fixed input lookup shape/type changed')
                shape=(*indices['shape'],h)
            operations.append(dict(operation='frozen_lookup',slot=i,shape=list(shape)))
            return shape
        if op=='add'and len(node)==3:
            a=walk(node[1]);other=walk(node[2])
            if contract is None:_pending('Legacy FP32-widened input addition cannot inherit literal BF16 OriginalTT add authority')
            shape=broadcast(a,other);operations.append(dict(operation='literal_BF16_add',shape=list(shape)));return shape
        if op=='mul'and len(node)==3 and finite(node[2]):
            shape=walk(node[1]);literal=contract=='compiled_tt_phased_bf16_input_literal_v1'
            if not literal and not exact_BF16(node[2]):
                _pending('Actual nonrepresentable nominal scalar needs the source268 BF16 literal contract; old widened mismatch is unwaived')
            operations.append(dict(operation='source_python_scalar_multiply',scalar=node[2],
                scalar_preparation='BF16_literal_before_BF16_product'if literal else'exact_BF16_representable_coefficient_FP32_product_then_BF16',shape=list(shape)))
            return shape
        if op=='mul_tensor'and len(node)==4 and type(node[2])is float and finite(node[2])and node[3]=='torch.bfloat16':
            if not exact_BF16(node[2]):raise ValueError('Observed BF16 scalar tensor value is not BF16-representable')
            shape=walk(node[1]);operations.append(dict(operation='actual_BF16_tensor_scalar_FP32_product_then_BF16',scalar=node[2],shape=list(shape)));return shape
        if op=='reshape'and len(node)==3 and isinstance(node[2],(list,tuple))and all(type(n)is int and n>0 for n in node[2]):
            shape=walk(node[1]);new=tuple(node[2])
            if not new or math.prod(shape)!=math.prod(new)or new[-1]!=h:raise ValueError('Actual input reshape changed words/hidden width')
            operations.append(dict(operation='source_view',before=list(shape),after=list(new)));return new
        if op=='norm'and len(node)==3 and type(node[1])is int and 0<=node[1]<m['norm_slots']:
            shape=walk(node[2]);slot=node[1];slots=m.get('actual_input_norm_slots',[])
            if len(slots)!=m['norm_slots']or any(row.get('slot')!=i for i,row in enumerate(slots)):
                raise ValueError('Actual input norm slot roster is incomplete or reordered')
            actual=slots[slot]
            if actual.get('kind')=='stable':
                _pending('Analytic stable input norm needs its own exercised forward authority, not Source181 file presence')
            if(actual.get('kind')!='native'or m['native_affine_contract']!='architecture_safe_compiled_tt_input_affine_norm_v1'
                or actual.get('actual_owner_class')!=list(COMPILED_NORM)
                or actual.get('source_norm_owns_actual_plan_affine')is not True):
                _pending('Actual input native slot lacks its independently qualified compiled-affine child binding')
            if math.prod(shape)!=b*s*h or shape[-1]!=h:
                raise ValueError('Actual input native norm caller changed physical words/width')
            norm=actual.get('actual_compiled_affine_norm')
            if not isinstance(norm,dict):raise ValueError('Actual input compiled norm child metadata missing')
            from .native_compiled_affine_child_family import compiled_affine_norm_relation
            row=dict(module=COMPILED_NORM[0],qualname=COMPILED_NORM[1],actual_compiled_affine_norm=norm)
            relation=compiled_affine_norm_relation(row)
            if (relation['location']!='input'or relation['backward_used']is not False
                or (relation['batch'],relation['sequence'],relation['hidden'])!=(b,s,h)
                or relation['source_path']!=actual['path']or relation['epsilon']!=actual['epsilon']
                or norm['source_norm']['weight']['shape']!=actual['weight']['shape']
                or norm['source_norm']['weight']['dtype']!=actual['weight']['dtype']
                or norm['source_norm']['bias']['shape']!=actual['bias']['shape']
                or norm['source_norm']['bias']['dtype']!=actual['bias']['dtype']):
                raise ValueError('Actual input slot and compiled norm affine/source/caller domain differ')
            reviewed=[]if not isinstance(compiled_affine,dict)or compiled_affine.get('schema')!='REVIEWED_SOURCE552_COMPILED_AFFINE_NORM_CHILDREN_V1'else compiled_affine.get('norms',[])
            matches=[child for child in reviewed if child.get('relation')==relation
                and child.get('actual_owner',{}).get('actual_compiled_affine_norm')==norm]
            if len(matches)!=1:_pending('Actual input norm slot is not its separately reviewed Source552 compiled child')
            operations.append(dict(operation='actual_Source552_compiled_affine_input_norm',slot=slot,
                actual_child=relation,shape=list(shape),backward_executed=False))
            return shape
        _pending('Dense input norm/dropout/other node needs its separately reviewed actual child relation')
    shape=walk(m['tree'])
    if shape!=(b,s,h)or len(tokens)!=1:raise ValueError('Actual scalar input tree changed token occurrence or final B/S/H')
    return dict(kind='source268_typed_scalar_add_lookup_tree',batch=b,sequence=s,hidden=h,operations=operations,
        actual_position_expression=positions,existing_scalar_add_functions_full_AST_exact_Source268=True,
        old_nonrepresentable_nominal_scalar_and_FP32_add_failures_unwaived=True)


def verify_dense_endpoint_composition(owners,rules,*,context,unscaled_leaves,current_source_files,compiled_affine=None):
    if context is None:return None
    if(context.get('schema')!='ACTUAL_DENSE_CAUSAL_ENDPOINT_POST_UPDATE_CONTEXT_V1'
            or context.get('origin')!='LIVE_SOURCE_POST_UPDATE_METADATA'or context.get('activation_dtype')!=BF16
            or type(context.get('compiled_backward_recompute'))is not bool):
        _pending('Actual Dense endpoint execution selector/precision observation missing')
    execution=context.get('execution_context')
    if(not isinstance(execution,dict)or execution.get('loss_contract')!='public_logits'
            or type(execution.get('loss_divisor'))is not int or execution['loss_divisor']<=0
            or execution.get('declared_window_divisor')!=execution['loss_divisor']):
        _pending('Actual public causal loss/divisor contract is missing')
    selected=[r for r in owners if _key(r)in CLASSES];by_id={}
    for row in selected:
        matches=[r for r in rules if r.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'and dense_endpoint_selector_matches(row,r)
            and isinstance(row.get('implementation_mro'),list)and row['implementation_mro']
            and all(row.get(k)==r.get(k)for k in('module','qualname','class_source_sha256','implementation_mro'))]
        if not matches:_pending('Actual Dense causal endpoint class/typed selector awaits family review')
        for rule in matches:
            seals=rule.get('implementation_sources',{})
            if(not seals or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
                or rule.get('Source_transport_is_independent_numerical_reference')is not False
                or any(current_source_files.get(k)!=v for k,v in seals.items())
                or any(seals.get(base['source'])!=base['source_sha256']for base in row['implementation_mro'])):
                _pending('Actual causal endpoint Source/independent child evidence changed')
        identity=row['actual_dense_causal_endpoint']['wrapper_identity']
        if type(identity)is not int or identity in by_id:raise ValueError('Actual endpoint selected wrapper roster is ambiguous')
        by_id[identity]=row
    root=by_id.get(context.get('root_wrapper_identity'))
    if root is None:raise ValueError('Actual selected Dense endpoint root is absent')
    inputs=[]
    if _key(root)in(WRAPPER,BUCKETED):
        m=root['actual_dense_causal_endpoint'];output=by_id.get(m['output_wrapper_identity'])
        if output is None or _key(output)not in{BASE,NATIVE,*FINALS}:raise ValueError('Actual frozen output child differs from selected wrapper')
        for identity in m['input_wrapper_identities']:
            child=by_id.get(identity)
            if child is None or _key(child)!=INPUT:raise ValueError('Actual frozen input child missing')
            inputs.append(_input_relation(child['actual_dense_causal_endpoint'],compiled_affine=compiled_affine))
        if not inputs:_pending('Dense endpoint has no actual prepared input bucket observation')
    else:output=root
    m=output['actual_dense_causal_endpoint'];r=m['roots'];head=r['lm_head_weight'];norm=r['final_norm_weight']
    if(head is None or head['dtype']!=BF16 or head['requires_grad']is not False or len(head['shape'])!=2
        or m['device_type']!='xla'or m['private_nll']or m['coupled_head']or m['diagnostic_norm']is not None
        or m['diagnostic_head_fence']or type(m['epsilon'])not in(int,float)or not math.isfinite(m['epsilon'])or m['epsilon']<=0
        or type(m['ignored_index'])is not int):raise ValueError('Actual frozen causal output precision/owner/scalar selection changed')
    v,h=head['shape'];expected=dict(shape=[h],dtype=BF16,requires_grad=False)
    embedding=r['embedding_weight']
    if(any(type(n)is not int or n<=0 for n in(v,h))or embedding is None
        or embedding['dtype']!=BF16 or embedding['requires_grad']is not False
        or len(embedding['shape'])!=2 or embedding['shape'][1]!=h):
        raise ValueError('Actual frozen token/head width or precision differs')
    if norm!=expected or r['final_norm_bias']not in(None,expected)or any(i['hidden']!=h for i in inputs):
        raise ValueError('Actual final norm/head/input hidden geometry differs')
    if r['lm_head_weight_t']not in(None,dict(shape=[h,v],dtype=BF16,requires_grad=False)):
        raise ValueError('Actual optional frozen head transpose differs')
    norm_domains=[]
    if _key(output)in FINALS:
        replay=m.get('actual_compiled_replay');bound=context.get('actual_compiled_final_replay_context')
        expected_class=['tt_finetune.runtime.dense_compiled_affine_replay','DenseCompiledAffineReplay']if _key(output)==COMPILED_FINAL else['tt_finetune.runtime.dense_compiled_parallel_replay','DenseCompiledParallelReplay']
        expected_contract='architecture_safe_compiled_tt_affine_pre_norm_replay'if _key(output)==COMPILED_FINAL else'architecture_safe_compiled_tt_parallel_affine_replay'
        if (context['compiled_backward_recompute']is not True or m['final_norm_kind']!='layer_norm'
            or r['final_norm_bias']!=expected or not isinstance(replay,dict)or replay.get('owner_class')!=expected_class
            or replay.get('norm_execution_contract')!='recorded_architecture_safe_affine'
            or not isinstance(bound,dict)or bound.get('output_wrapper_identity')!=m['wrapper_identity']
            or bound.get('replay_wrapper_identity')!=replay['wrapper_identity']
            or bound.get('replay_engine_is_selected_engine')is not True or bound.get('replay_is_selected_engine_replay')is not True
            or bound.get('source_geometry_authority')!='ACTUAL_SELECTED_REPLAY_ENGINE_CHAIN_PACKED_SHAPE'
            or bound.get('engine_numerical_contract')!=expected_contract):
            _pending('Actual compiled final norm/head lacks its exact paired replay and current engine authority')
        bindings=m['selected_bindings']
        if bindings.get('compiled_replay_binding')!=['owner']or any(bindings[k]for k in bindings if k!='compiled_replay_binding'):
            _pending('Compiled final endpoint cannot inherit another native norm/profile binding')
        g=bound['outer_geometry'];b,s,hg=(g.get(k)for k in('batch','sequence','hidden'))
        if any(type(v)is not int or v<=0 for v in(b,s,hg))or hg!=h:raise ValueError('Current final replay shape differs')
        reviewed=[]if not isinstance(compiled_affine,dict)or compiled_affine.get('schema')!='REVIEWED_SOURCE552_COMPILED_AFFINE_NORM_CHILDREN_V1'else compiled_affine.get('norms',[])
        from .native_compiled_affine_child_family import compiled_affine_norm_relation
        current=False
        for item in m['actual_compiled_final_norms']:
            metadata=item.get('actual_compiled_affine_norm')
            if not isinstance(metadata,dict)or item.get('source_norm_owns_actual_endpoint_affine')is not True:
                raise ValueError('Actual cached final norm source-affine binding/metadata missing')
            row=dict(module=COMPILED_NORM[0],qualname=COMPILED_NORM[1],actual_compiled_affine_norm=metadata)
            relation=compiled_affine_norm_relation(row)
            if(relation['location']!='final'or relation['backward_used']is not True
                or relation['adjoint_boundary']!='consumer'or relation['rows']!=item['rows']
                or relation['hidden']!=h or relation['epsilon']!=m['epsilon']
                or relation['batch']!=1 or relation['sequence']!=item['rows']
                or metadata['caller_context'].get('geometry_origin')!='ACTUAL_OWNER_LITERAL_STATISTICS_AXES_1_ROWS_H'):
                raise ValueError('Actual compiled final norm typed rows/affine/consumer context differs')
            matches=[child for child in reviewed if child.get('relation')==relation
                and child.get('actual_owner',{}).get('actual_compiled_affine_norm')==metadata]
            if len(matches)!=1:_pending('Actual final norm is not its independently reviewed Source552 child')
            if item['rows']==b*s:
                current=True;norm_domains.append(dict(batch=b,sequence=s,hidden=h,epsilon=m['epsilon']))
        if not current:_pending('Current compiled head replay has no actual matching final norm child')
        norm_kind='source552_compiled_affine_paired_head_consumer'if _key(output)==COMPILED_FINAL else'source232_parallel_compiled_affine_paired_head_consumer'
    elif _key(output)==BASE:
        if m['final_norm_kind']=='rms_norm':
            if r['final_norm_bias']is not None or context['compiled_backward_recompute']is not True:
                _pending('Literal RMS endpoint requires its independently reviewed source555 paired tensor-power adjoint')
            norm_kind='source555_literal_RMS_paired_tensor_power_adjoint'
        elif m['final_norm_kind']=='layer_norm':
            _pending('Plain Stable-LayerNorm endpoint needs its own exercised authority; Source181 selected DenseCompiledAffineDeviceEdges')
        else:_pending('Actual final normalization semantics not reviewed')
    else:
        bindings=m['selected_bindings']
        if(context['compiled_backward_recompute']or any(bindings[name]for name in bindings if name!='unscaled_rms_batch_binding')
            or not bindings['unscaled_rms_batch_binding']or m['final_norm_kind']!='rms_norm'or r['final_norm_bias']is not None):
            _pending('Actual native final norm needs its separately reviewed replay/profile child relation')
        if not((bindings['unscaled_rms_batch_binding']==['original_norm_contract','sequence_buckets']
                and m['unscaled_binding_contract']=='ORIGINAL_TT_UNSCALED_RMS_FUSED_PRIMAL_LITERAL_ADJOINT_V1'
                and m['unscaled_selection_class']is None)
            or(bindings['unscaled_rms_batch_binding']==['selection']and m['unscaled_binding_contract']is None
                and m['unscaled_selection_class']=='tt_finetune.runtime.dense_unscaled_rms_batch.UnscaledRMSBatchSelection')):
            _pending('Actual native final RMS source-primal binding contract changed')
        if not isinstance(unscaled_leaves,dict)or unscaled_leaves.get('schema')!='REVIEWED_ORIGINAL_UNSCALED_RMS_GQA_LEAVES_V1':
            _pending('Actual final norm independent leaf review is missing')
        leaves=unscaled_leaves.get('leaves',[])
        for child in m['actual_norm_children']:
            row=next((r for r in owners if r.get('actual_python_wrapper_identity')==child['wrapper_identity']),None)
            if row is None or _key(row)!=('tt_finetune.runtime.dense_unscaled_rms_batch','DenseBatchedUnscaledRMSNorm'):
                _pending('Actual native final norm child is not the qualified fused OriginalTT primal/literal VJP owner')
            from .native_unscaled_rms_family import unscaled_leaf_relation
            relation=unscaled_leaf_relation(row)
            if(relation['hidden']!=h or relation['epsilon']!=m['epsilon']or relation['batch']*relation['sequence']!=child['rows']
                or not any(leaf.get('role')==row['role']and leaf.get('relation')==relation for leaf in leaves)):
                raise ValueError('Actual final norm B/S/H/epsilon child differs from its separately reviewed leaf')
            norm_domains.append({k:relation[k]for k in('batch','sequence','hidden','epsilon')})
        if not m['actual_norm_children']:_pending('Actual native final norm selected no observed training child')
        norm_kind='original_fused_unscaled_RMS_primal_literal_input_VJP'
    return dict(schema='REVIEWED_FROZEN_BF16_DENSE_CAUSAL_ENDPOINT_COMPOSITION_V1',inputs=inputs,
        output=dict(hidden=h,vocabulary=v,norm_kind=norm_kind,epsilon=m['epsilon'],ignored_index=m['ignored_index'],
            actual_final_norm_domains=norm_domains),
        exact_existing_causal_head_loss_source_spelling_and_typed_children_verified=True,
        loss_divisor=execution['loss_divisor'],parent_and_input_transport_RNG_physical_fullstate_CQ_gates_still_required=True,
        wrapper_bindings_are_NOT_physical_alias_evidence=True,unrestricted_device_input_streaming_NOT_claimed=True,physical_peak='UNKNOWN')
