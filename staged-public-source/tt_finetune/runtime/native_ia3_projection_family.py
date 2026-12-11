"""Fixed original IA3 FP32-scale/BF16-linear operation and adjoint grammar.

The two graphs are the complete unchanged OriginalTT component14065 graphs.
Only typed geometry and the original optional frozen bias are parameterized;
operation order, cast/reduction/arrival boundaries and scale orientation stay
literal. This is not a graph-hash/model/RBS allowlist or a generic policy DSL.
"""
from copy import deepcopy
import json
import math

from .native_owner_families import fail,canonical

FAMILY='ORIGINAL_SOURCE_IA3_BF16_LINEAR_FP32_SCALE_COMPOSITION_V1'
FROZEN_FAMILY='ORIGINAL_SOURCE_FROZEN_BF16_LINEAR_PROJECTION_COMPOSITION_V1'
OWNER=('tt_finetune.runtime.dense_single_path_projection','DenseSinglePathProjection')
REPLAY=('tt_finetune.runtime.dense_projection_expression','ProjectionExpressionOwner')
BF16='torch.bfloat16';F32='torch.float32'


def _normal(value):
    if type(value).__module__=='torch'and type(value).__qualname__ in('dtype','layout'):return str(value)
    if isinstance(value,dict):
        if set(value)=={'torch_dtype'}:return value['torch_dtype']
        if set(value)=={'layout'}:return value['layout']
        return {key:_normal(item)for key,item in value.items()}
    if isinstance(value,(list,tuple)):return [_normal(item)for item in value]
    if value is None or type(value)in(str,int,bool,float):return value
    raise ValueError('Non-literal IA3 source graph metadata')


def _geometry(graph):
    roots=graph.get('roots',[])
    if(len(roots)not in(4,5)or [row.get('name')for row in roots]not in(
            ['input','weight','ia3','output_gradient'],['input','weight','ia3','bias','output_gradient'])):
        raise ValueError('Original IA3 canonical root/gradient roster changed')
    dims=roots[0].get('shape');weight=roots[1].get('shape')
    if not isinstance(dims,list)or len(dims)!=3 or not isinstance(weight,list)or len(weight)!=2:
        raise ValueError('Original IA3 requires its actual three-axis caller and two-axis weight')
    b,s,i=dims;o,wi=weight
    if any(type(v)is not int or v<=0 for v in(b,s,i,o))or i!=wi:
        raise ValueError('Original IA3 logical contraction extents changed')
    scale=roots[2]['shape']
    orientations=([False]if scale==[o,1]else[])+([True]if scale==[1,i]else[])
    if not orientations:raise ValueError('IA3 scale lost original input/output orientation')
    return b,s,i,o,orientations,len(roots)==5


def _expected(b,s,i,o,feedforward,bias):
    graph=deepcopy(_FEEDFORWARD if feedforward else _OUTPUT)
    graph['roots'][0]['shape']=[b,s,i];graph['roots'][1]['shape']=[o,i]
    graph['roots'][2]['shape']=[1,i]if feedforward else[o,1]
    graph['roots'][3]['shape']=[o];graph['roots'][4]['shape']=[b,s,o]
    if feedforward:
        shapes={5:[i],6:[i],7:[b,s,i],8:[b,s,i],9:[b,s,i],10:[b*s,i],11:[i,o],
            12:[b*s,o],13:[b,s,o],14:[b*s,o],15:[o,i],16:[b*s,i],17:[b,s,i],18:[b,s,i],
            19:[b,s,i],20:[b,s,i],21:[1,1,i],22:[i],23:[b,s,i],24:[i],25:[1,i]}
    else:
        shapes={5:[o],6:[o],7:[b*s,i],8:[i,o],9:[b*s,o],10:[b,s,o],11:[b,s,o],12:[b,s,o],
            13:[b,s,o],14:[b,s,o],15:[b,s,o],16:[b,s,o],17:[1,1,o],18:[o],19:[b*s,o],
            20:[o,i],21:[b*s,i],22:[b,s,i],23:[o],24:[o,1]}
    for node in graph['forward']+graph['backward']:
        node['shape']=shapes[node['index']]
        if node['operator']=='aten.view.default':
            node['args'][1]=['list',[['literal',v]for v in node['shape']]]
    if not bias:
        # Original frozen Linear has no addmm/bias root when bias=None. This
        # source branch is literal SDK mm, not a zero-bias substitute.
        graph['roots'].pop(3)
        def rebind(value):
            if isinstance(value,list):
                if len(value)==2 and value[0]=='tensor':return ['tensor',value[1]-int(value[1]>3)]
                return [rebind(item)for item in value]
            return value
        for node in graph['forward']+graph['backward']:
            if node['operator']=='aten.addmm.default':
                node['operator']='aten.mm.default';node['args']=node['args'][1:]
            node['index']-=int(node['index']>3)
            node['args']=rebind(node['args']);node['kwargs']=rebind(node['kwargs'])
        graph['output']-=1;graph['gradients']=[[name,index-1]for name,index in graph['gradients']]
        graph['saved']=[index-1 for index in graph['saved']]
        # Literal no-bias F.linear records transpose before its independent
        # flatten view and exposes the mm output through _unsafe_view. Keep
        # that exact branch rather than inventing a bias or reordering math.
        a,b=(9,10)if feedforward else(6,7)
        def remap(value):
            if isinstance(value,list):
                if len(value)==2 and value[0]=='tensor':return ['tensor',{a:b,b:a}.get(value[1],value[1])]
                return [remap(item)for item in value]
            return value
        for node in graph['forward']+graph['backward']:
            node['index']={a:b,b:a}.get(node['index'],node['index'])
            node['args']=remap(node['args']);node['kwargs']=remap(node['kwargs'])
            if node['index']==(12 if feedforward else 9):node['operator']='aten._unsafe_view.default'
        graph['forward'].sort(key=lambda n:n['index'])
        graph['saved']=[{a:b,b:a}.get(index,index)for index in graph['saved']]
    return graph


def ia3_expression_relation(value):
    graph=_normal(value);b,s,i,o,orientations,bias=_geometry(graph)
    matches=[mode for mode in orientations if canonical(graph)==canonical(_expected(b,s,i,o,mode,bias))]
    if len(matches)!=1:
        raise ValueError('IA3 original operation/cast/reduction/adjoint order or precision changed')
    feedforward=matches[0]
    return dict(contract='SOURCE14065_TYPED_IA3_INPUT_OUTPUT_SCALE_V1',batch=b,sequence=s,inputs=i,outputs=o,
        scale_orientation='input'if feedforward else'output',actual_scale_dtype=F32,linear_and_input_dtype=BF16,
        original_two_axis_scale_gradient_reduction=[0,1],frozen_bias_present=bias,
        no_fabricated_LoRA_rank_or_two_branch_adjoint=True,no_graph_hash_model_or_R_B_S_allowlist=True)


def ia3_selector_matches(owner,rule):
    if rule.get('family')==FROZEN_FAMILY:
        if rule.get('expression_contract')!='ORIGINAL_SOURCE_FROZEN_BF16_LINEAR_TAPE_V1'or(owner.get('module'),owner.get('qualname'))not in(OWNER,REPLAY):return False
        expected={}if(owner['module'],owner['qualname'])==REPLAY else dict(actual_adapter_operands=dict(
            lora_a=False,lora_b=False,ia3_scale=False,dora_magnitude=False,lora_dropout_source_module=False))
        if owner.get('selector')!=expected:return False
        try:frozen_expression_relation(owner['actual_expression'])
        except(ValueError,KeyError,TypeError):return False
        return True
    if(rule.get('family')!=FAMILY or rule.get('expression_contract')!='SOURCE14065_TYPED_IA3_INPUT_OUTPUT_SCALE_V1'
            or(owner.get('module'),owner.get('qualname'))not in(OWNER,REPLAY)):return False
    expected={}if(owner['module'],owner['qualname'])==REPLAY else dict(actual_adapter_operands=dict(
        lora_a=False,lora_b=False,ia3_scale=True,dora_magnitude=False,lora_dropout_source_module=False))
    if owner.get('selector')!=expected:return False
    try:ia3_expression_relation(owner['actual_expression'])
    except(ValueError,KeyError,TypeError):return False
    return True


def frozen_expression_relation(value):
    g=_normal(value);roots=g.get('roots',[]);bias=len(roots)==4
    if [r.get('name')for r in roots]!=(['input','weight','bias','output_gradient']if bias else['input','weight','output_gradient']):
        raise ValueError('Frozen Linear source root roster changed')
    shape=roots[0].get('shape');weight=roots[1].get('shape')
    if not isinstance(shape,list)or len(shape)!=3 or not isinstance(weight,list)or len(weight)!=2:
        raise ValueError('Frozen Linear source caller/storage ranks changed')
    b,s,i=shape;o,wi=weight
    if any(type(n)is not int or n<=0 for n in(b,s,i,o))or i!=wi:raise ValueError('Frozen Linear source contraction changed')
    def t(v):return ['tensor',v]
    def dims(v):return ['list',[['literal',x]for x in v]]
    def node(k,op,args,shape):return dict(index=k,operator='aten.'+op,args=args,kwargs=[],shape=shape,dtype=BF16)
    expected=dict(contract='ACTUAL_TYPED_MULTI_INPUT_PROJECTION_AND_ADJOINT_V1',
        roots=[dict(name=r['name'],shape=shape,dtype=BF16)for r,shape in zip(roots,
            [[b,s,i],[o,i],*([[o]]if bias else[]),[b,s,o]],strict=True)],
        source_adjoint_contract=[],runtime_PEFT_or_autograd=False,CPU_training_bytes_or_numerical_qualification=False)
    if bias:
        expected.update(forward=[node(4,'view.default',[t(0),dims([b*s,i])],[b*s,i]),node(5,'t.default',[t(1)],[i,o]),
            node(6,'addmm.default',[t(2),t(4),t(5)],[b*s,o]),node(7,'view.default',[t(6),dims([b,s,o])],[b,s,o])],
            backward=[node(8,'view.default',[t(3),dims([b*s,o])],[b*s,o]),node(9,'t.default',[t(5)],[o,i]),
                node(10,'mm.default',[t(8),t(9)],[b*s,i]),node(11,'view.default',[t(10),dims([b,s,i])],[b,s,i])],
            output=7,gradients=[['input',11]],saved=[5])
    else:
        expected.update(forward=[node(3,'t.default',[t(1)],[i,o]),node(4,'view.default',[t(0),dims([b*s,i])],[b*s,i]),
            node(5,'mm.default',[t(4),t(3)],[b*s,o]),node(6,'_unsafe_view.default',[t(5),dims([b,s,o])],[b,s,o])],
            backward=[node(7,'view.default',[t(2),dims([b*s,o])],[b*s,o]),node(8,'t.default',[t(3)],[o,i]),
                node(9,'mm.default',[t(7),t(8)],[b*s,i]),node(10,'view.default',[t(9),dims([b,s,i])],[b,s,i])],
            output=6,gradients=[['input',10]],saved=[3])
    if canonical(g)!=canonical(expected):raise ValueError('Frozen BF16 Linear source operation/adjoint graph changed')
    return dict(contract='ORIGINAL_SOURCE_FROZEN_BF16_LINEAR_TAPE_V1',batch=b,sequence=s,inputs=i,outputs=o,
        actual_input_weight_output_and_dX_dtype=BF16,actual_frozen_bias=bias,no_invented_parameter_or_scale_gradient=True)


def verify_ia3_projection_composition(owners,rules,*,current_source_files):
    selected=[row for row in owners if(row.get('module'),row.get('qualname'))==OWNER]
    if not selected:return None
    results=[]
    for owner in selected:
        graph=owner.get('actual_expression')
        relation=(ia3_expression_relation if owner.get('selector',{}).get('actual_adapter_operands',{}).get('ia3_scale')is True else frozen_expression_relation)
        relation(graph)
        children=[row for row in owners if(row.get('module'),row.get('qualname'))==REPLAY
            and canonical(row.get('actual_expression'))==canonical(graph)]
        if not children:raise ValueError('IA3 actual source expression owner/replay relation missing')
        families=[]
        for item in(owner,*children):
            matching=[r for r in rules if r.get('status')=='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
                and r.get('module')==item['module']and r.get('qualname')==item['qualname']and ia3_selector_matches(item,r)]
            if not matching:fail('NATIVE_OWNER_CAPABILITY_PENDING','Original IA3 typed numerical source family awaits review')
            rule=matching[0];seals=rule.get('implementation_sources',{})
            if(not seals or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
                    or rule.get('Source_transport_is_independent_numerical_reference')is not False
                    or any(current_source_files.get(k)!=v for k,v in seals.items())
                    or any(seals.get(base['source'])!=base['source_sha256']for base in item['implementation_mro'])):
                fail('NATIVE_OWNER_CAPABILITY_PENDING','IA3 source/typed lifetime helper authority changed')
            families.append(rule['id'])
        results.append(dict(relation=relation(graph),matched_families=families))
    return dict(schema='REVIEWED_ORIGINAL_IA3_TYPED_PROJECTION_COMPOSITION_V1',projections=results,
        independent_component_is_NOT_whole_model_or_transport_acceptance=True,
        original_source_generation_ownership_and_physical_fullstate_gates_still_required=True)

_OUTPUT={'contract': 'ACTUAL_TYPED_MULTI_INPUT_PROJECTION_AND_ADJOINT_V1', 'roots': [{'name': 'input', 'shape': [1, 32, 64], 'dtype': 'torch.bfloat16'}, {'name': 'weight', 'shape': [96, 64], 'dtype': 'torch.bfloat16'}, {'name': 'ia3', 'shape': [96, 1], 'dtype': 'torch.float32'}, {'name': 'bias', 'shape': [96], 'dtype': 'torch.bfloat16'}, {'name': 'output_gradient', 'shape': [1, 32, 96], 'dtype': 'torch.bfloat16'}], 'forward': [{'index': 5, 'operator': 'aten.view.default', 'args': [['tensor', 2], ['list', [['literal', 96]]]], 'kwargs': [], 'shape': [96], 'dtype': 'torch.float32'}, {'index': 6, 'operator': 'aten.mul.Tensor', 'args': [['tensor', 5], ['literal', 1]], 'kwargs': [], 'shape': [96], 'dtype': 'torch.float32'}, {'index': 7, 'operator': 'aten.view.default', 'args': [['tensor', 0], ['list', [['literal', 32], ['literal', 64]]]], 'kwargs': [], 'shape': [32, 64], 'dtype': 'torch.bfloat16'}, {'index': 8, 'operator': 'aten.t.default', 'args': [['tensor', 1]], 'kwargs': [], 'shape': [64, 96], 'dtype': 'torch.bfloat16'}, {'index': 9, 'operator': 'aten.addmm.default', 'args': [['tensor', 3], ['tensor', 7], ['tensor', 8]], 'kwargs': [], 'shape': [32, 96], 'dtype': 'torch.bfloat16'}, {'index': 10, 'operator': 'aten.view.default', 'args': [['tensor', 9], ['list', [['literal', 1], ['literal', 32], ['literal', 96]]]], 'kwargs': [], 'shape': [1, 32, 96], 'dtype': 'torch.bfloat16'}, {'index': 11, 'operator': 'aten.mul.Tensor', 'args': [['tensor', 10], ['tensor', 6]], 'kwargs': [], 'shape': [1, 32, 96], 'dtype': 'torch.float32'}, {'index': 12, 'operator': 'aten._to_copy.default', 'args': [['tensor', 11]], 'kwargs': [['dtype', ['literal', 'torch.bfloat16']]], 'shape': [1, 32, 96], 'dtype': 'torch.bfloat16'}], 'backward': [{'index': 13, 'operator': 'aten._to_copy.default', 'args': [['tensor', 4]], 'kwargs': [['dtype', ['literal', 'torch.float32']], ['layout', ['literal', 'torch.strided']], ['device', ['device', None]]], 'shape': [1, 32, 96], 'dtype': 'torch.float32'}, {'index': 14, 'operator': 'aten.mul.Tensor', 'args': [['tensor', 13], ['tensor', 10]], 'kwargs': [], 'shape': [1, 32, 96], 'dtype': 'torch.float32'}, {'index': 15, 'operator': 'aten.mul.Tensor', 'args': [['tensor', 13], ['tensor', 6]], 'kwargs': [], 'shape': [1, 32, 96], 'dtype': 'torch.float32'}, {'index': 16, 'operator': 'aten._to_copy.default', 'args': [['tensor', 15]], 'kwargs': [['dtype', ['literal', 'torch.bfloat16']]], 'shape': [1, 32, 96], 'dtype': 'torch.bfloat16'}, {'index': 17, 'operator': 'aten.sum.dim_IntList', 'args': [['tensor', 14], ['list', [['literal', 0], ['literal', 1]]], ['literal', True]], 'kwargs': [], 'shape': [1, 1, 96], 'dtype': 'torch.float32'}, {'index': 18, 'operator': 'aten.view.default', 'args': [['tensor', 17], ['list', [['literal', 96]]]], 'kwargs': [], 'shape': [96], 'dtype': 'torch.float32'}, {'index': 19, 'operator': 'aten.view.default', 'args': [['tensor', 16], ['list', [['literal', 32], ['literal', 96]]]], 'kwargs': [], 'shape': [32, 96], 'dtype': 'torch.bfloat16'}, {'index': 20, 'operator': 'aten.t.default', 'args': [['tensor', 8]], 'kwargs': [], 'shape': [96, 64], 'dtype': 'torch.bfloat16'}, {'index': 21, 'operator': 'aten.mm.default', 'args': [['tensor', 19], ['tensor', 20]], 'kwargs': [], 'shape': [32, 64], 'dtype': 'torch.bfloat16'}, {'index': 22, 'operator': 'aten.view.default', 'args': [['tensor', 21], ['list', [['literal', 1], ['literal', 32], ['literal', 64]]]], 'kwargs': [], 'shape': [1, 32, 64], 'dtype': 'torch.bfloat16'}, {'index': 23, 'operator': 'aten.mul.Tensor', 'args': [['tensor', 18], ['literal', 1]], 'kwargs': [], 'shape': [96], 'dtype': 'torch.float32'}, {'index': 24, 'operator': 'aten.view.default', 'args': [['tensor', 23], ['list', [['literal', 96], ['literal', 1]]]], 'kwargs': [], 'shape': [96, 1], 'dtype': 'torch.float32'}], 'output': 12, 'gradients': [['input', 22], ['ia3', 24]], 'saved': [6, 8, 10], 'source_adjoint_contract': [], 'runtime_PEFT_or_autograd': False, 'CPU_training_bytes_or_numerical_qualification': False}

_FEEDFORWARD={'contract': 'ACTUAL_TYPED_MULTI_INPUT_PROJECTION_AND_ADJOINT_V1', 'roots': [{'name': 'input', 'shape': [1, 32, 64], 'dtype': 'torch.bfloat16'}, {'name': 'weight', 'shape': [96, 64], 'dtype': 'torch.bfloat16'}, {'name': 'ia3', 'shape': [1, 64], 'dtype': 'torch.float32'}, {'name': 'bias', 'shape': [96], 'dtype': 'torch.bfloat16'}, {'name': 'output_gradient', 'shape': [1, 32, 96], 'dtype': 'torch.bfloat16'}], 'forward': [{'index': 5, 'operator': 'aten.view.default', 'args': [['tensor', 2], ['list', [['literal', 64]]]], 'kwargs': [], 'shape': [64], 'dtype': 'torch.float32'}, {'index': 6, 'operator': 'aten.mul.Tensor', 'args': [['tensor', 5], ['literal', 1]], 'kwargs': [], 'shape': [64], 'dtype': 'torch.float32'}, {'index': 7, 'operator': 'aten._to_copy.default', 'args': [['tensor', 0]], 'kwargs': [['dtype', ['literal', 'torch.float32']]], 'shape': [1, 32, 64], 'dtype': 'torch.float32'}, {'index': 8, 'operator': 'aten.mul.Tensor', 'args': [['tensor', 7], ['tensor', 6]], 'kwargs': [], 'shape': [1, 32, 64], 'dtype': 'torch.float32'}, {'index': 9, 'operator': 'aten._to_copy.default', 'args': [['tensor', 8]], 'kwargs': [['dtype', ['literal', 'torch.bfloat16']]], 'shape': [1, 32, 64], 'dtype': 'torch.bfloat16'}, {'index': 10, 'operator': 'aten.view.default', 'args': [['tensor', 9], ['list', [['literal', 32], ['literal', 64]]]], 'kwargs': [], 'shape': [32, 64], 'dtype': 'torch.bfloat16'}, {'index': 11, 'operator': 'aten.t.default', 'args': [['tensor', 1]], 'kwargs': [], 'shape': [64, 96], 'dtype': 'torch.bfloat16'}, {'index': 12, 'operator': 'aten.addmm.default', 'args': [['tensor', 3], ['tensor', 10], ['tensor', 11]], 'kwargs': [], 'shape': [32, 96], 'dtype': 'torch.bfloat16'}, {'index': 13, 'operator': 'aten.view.default', 'args': [['tensor', 12], ['list', [['literal', 1], ['literal', 32], ['literal', 96]]]], 'kwargs': [], 'shape': [1, 32, 96], 'dtype': 'torch.bfloat16'}], 'backward': [{'index': 14, 'operator': 'aten.view.default', 'args': [['tensor', 4], ['list', [['literal', 32], ['literal', 96]]]], 'kwargs': [], 'shape': [32, 96], 'dtype': 'torch.bfloat16'}, {'index': 15, 'operator': 'aten.t.default', 'args': [['tensor', 11]], 'kwargs': [], 'shape': [96, 64], 'dtype': 'torch.bfloat16'}, {'index': 16, 'operator': 'aten.mm.default', 'args': [['tensor', 14], ['tensor', 15]], 'kwargs': [], 'shape': [32, 64], 'dtype': 'torch.bfloat16'}, {'index': 17, 'operator': 'aten.view.default', 'args': [['tensor', 16], ['list', [['literal', 1], ['literal', 32], ['literal', 64]]]], 'kwargs': [], 'shape': [1, 32, 64], 'dtype': 'torch.bfloat16'}, {'index': 18, 'operator': 'aten._to_copy.default', 'args': [['tensor', 17]], 'kwargs': [['dtype', ['literal', 'torch.float32']], ['layout', ['literal', 'torch.strided']], ['device', ['device', None]]], 'shape': [1, 32, 64], 'dtype': 'torch.float32'}, {'index': 19, 'operator': 'aten.mul.Tensor', 'args': [['tensor', 18], ['tensor', 7]], 'kwargs': [], 'shape': [1, 32, 64], 'dtype': 'torch.float32'}, {'index': 20, 'operator': 'aten.mul.Tensor', 'args': [['tensor', 18], ['tensor', 6]], 'kwargs': [], 'shape': [1, 32, 64], 'dtype': 'torch.float32'}, {'index': 21, 'operator': 'aten.sum.dim_IntList', 'args': [['tensor', 19], ['list', [['literal', 0], ['literal', 1]]], ['literal', True]], 'kwargs': [], 'shape': [1, 1, 64], 'dtype': 'torch.float32'}, {'index': 22, 'operator': 'aten.view.default', 'args': [['tensor', 21], ['list', [['literal', 64]]]], 'kwargs': [], 'shape': [64], 'dtype': 'torch.float32'}, {'index': 23, 'operator': 'aten._to_copy.default', 'args': [['tensor', 20]], 'kwargs': [['dtype', ['literal', 'torch.bfloat16']], ['layout', ['literal', 'torch.strided']], ['device', ['device', None]]], 'shape': [1, 32, 64], 'dtype': 'torch.bfloat16'}, {'index': 24, 'operator': 'aten.mul.Tensor', 'args': [['tensor', 22], ['literal', 1]], 'kwargs': [], 'shape': [64], 'dtype': 'torch.float32'}, {'index': 25, 'operator': 'aten.view.default', 'args': [['tensor', 24], ['list', [['literal', 1], ['literal', 64]]]], 'kwargs': [], 'shape': [1, 64], 'dtype': 'torch.float32'}], 'output': 13, 'gradients': [['input', 23], ['ia3', 25]], 'saved': [6, 7, 11], 'source_adjoint_contract': [], 'runtime_PEFT_or_autograd': False, 'CPU_training_bytes_or_numerical_qualification': False}
