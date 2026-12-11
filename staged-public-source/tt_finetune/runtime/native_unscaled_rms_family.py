"""Fixed ordinary BF16 unscaled RMS/GQA leaf relations, not engine approval.

Source14302/14329 and14515/14518 independently cover the two mathematical
leaves. Geometry is a typed constructor variable, never a checkpoint allowlist.
All complete parent, evolving physical state, RNG and CQ/ownership gates stay
separate. No executable owner, SDK resolver or tensor arithmetic is created.
"""
import json
import math
from pathlib import Path
import struct

from .native_owner_families import fail, sha

FAMILY='ORIGINAL_BF16_UNSCALED_FUSED_RMS_LITERAL_VJP_AND_PROMOTED_GQA_LEAVES_V1'
PROGRAM='ORIGINAL_BF16_CALLER_PROMOTED_GQA_RAW_FP32_PROGRAM_TABLES_V1'
RMS=('tt_finetune.runtime.dense_unscaled_rms_batch','DenseBatchedUnscaledRMSNorm')
ATT=('tt_finetune.runtime.dense_unscaled_rms_batch','DenseBatchedUnscaledRMSAttention')
DIRECT=('tt_finetune.runtime.dense_source_math_gqa_attention','DenseSourceMathGQAAttention')
CLASSES={RMS,ATT,DIRECT}
REQUIRED_SOURCES=('runtime/dense_ordinary_layer.py','runtime/dense_unscaled_rms_batch.py','runtime/dense_native_rms_norm.py',
    'runtime/dense_rms_norm_caller.py','runtime/compiled_rms_norm_composite.py',
    'runtime/dense_native_layer_norm.py','kernels/tt_lang_bf16_widen.py',
    'kernels/cpp/bf16_widen_reader.cpp','kernels/cpp/bf16_widen_writer.cpp',
    'kernels/tt_lang_program_composition.py','kernels/tt_lang_adamw.py',
    'runtime/dense_source_math_gqa_attention.py','runtime/dense_source_fp32_attention.py',
    'runtime/dense_attention_semantics.py','kernels/tt_lang_source_fp32_attention.py',
    'kernels/tt_lang_two_axis_fp32_probability.py','kernels/tt_lang_two_axis_native_forward.py',
    'kernels/tt_lang_two_axis_native_backward.py','kernels/tt_lang_two_axis_output_schedule.py')
RMS_CONTRACT='original_unscaled_RMS_true_batch_single_FP32_adjoint_join_v1'
PRIMAL='ORIGINAL_TT_UNSCALED_RMS_FUSED_PRIMAL_LITERAL_ADJOINT_V1'
GQA_CONTRACT='ORIGINAL_TT_PROMOTED_MATH_GQA_SOURCE_POSITION_REPEAT_V1'


def _key(row):return row.get('module'),row.get('qualname')
def _require(value,message):
    if not value:raise ValueError(message)
def _same(a,b):return json.dumps(a,sort_keys=True,allow_nan=False)==json.dumps(b,sort_keys=True,allow_nan=False)
def _meta(tensor):return dict(shape=list(tensor.shape),dtype=str(tensor.dtype),requires_grad=tensor.requires_grad)


def source_unscaled_math_metadata(owner,*,consumer=None):
    """Actual selected owner and caller bindings, no tensor values or reads."""
    kind=(type(owner).__module__,type(owner).__qualname__)
    if kind not in CLASSES:return None
    if kind==RMS:
        return dict(schema='ACTUAL_BF16_UNSCALED_RMS_OWNER_V1',caller_shape=list(owner.caller_shape),
            physical_shape=[owner.rows,owner.width],epsilon=owner.caller.epsilon,
            actual_frozen_gamma=_meta(owner.frozen[1]),source_device_type=owner.device.type,
            actual_saved_indices=list(owner.saved_indices),
            primal_class=type(owner._source_primal).__module__+'.'+type(owner._source_primal).__qualname__,
            primal_normalized_shape=list(owner._source_primal._shape),primal_epsilon=owner._source_primal._epsilon,
            numerical_contract=RMS_CONTRACT,source_primal_contract=PRIMAL,
            actual_literal_caller_graph=owner.caller.provenance(),
            parameter_or_activation_values_read=False)
    geometry=owner.geometry;core=owner.core.contract
    metadata=dict(schema='ACTUAL_BF16_SOURCE_MATH_GQA_OWNER_V1',
        geometry=dict(batch=geometry.batch_size,heads=geometry.heads,kv_heads=owner.kv_geometry.heads,
            sequence=geometry.tokens,dimension=geometry.dimension),scale=owner.scale,root_scale=owner.root_scale,
        source_execution_contract=owner.source_execution_contract,source_device_type=owner.device.type,
        statistics_precision=owner.statistics_precision,
        position_class=type(owner.position).__module__+'.'+type(owner.position).__qualname__,
        position_tables=[_meta(value)for value in owner.position.tensors],
        core_class=type(owner.core).__module__+'.'+type(owner.core).__qualname__,
        core=dict(batch=core.batch_size,heads=core.query_heads,kv_heads=core.kv_heads,sequence=core.tokens,
            dimension=core.head_dimension,score_scale=core.score_scale,causal=core.causal,window=core.window,
            mask_fill_fp32_bits=struct.pack('>f',core.mask_fill).hex(),
            permitted_mask_bits=core.permitted_mask_bits,operands_already_scaled=core.operands_already_scaled),
        actual_source_attention_call=None,actual_source_mask_is_none=None,
        source_consumer_binding_observed=False,parameter_or_activation_values_read=False)
    if consumer is not None:
        if ((type(consumer).__module__,type(consumer).__qualname__)!=
                ('tt_finetune.runtime.dense_ordinary_layer','DenseOrdinaryLayer')
                or consumer.logical_head_attention is not owner):
            raise ValueError('Source GQA caller is not the actual selected ordinary layer')
        metadata.update(actual_source_attention_call=consumer.attention_execution_contract.provenance(),
            actual_source_mask_is_none=consumer.attention_mask_contract is None,
            source_consumer_binding_observed=True)
    return metadata


def _fixed_caller(width,epsilon):
    """Full actual OriginalTT source caller graph, with width/epsilon variables."""
    F='torch.float32';B='torch.bfloat16'
    t=lambda n:['tensor',n];l=lambda value:['literal',value]
    nodes=[]
    def n(index,op,args,dtype,kwargs=None):
        nodes.append(dict(output=index,operator='aten.'+op,args=args,kwargs=kwargs or{},dtype=dtype))
    n(3,'_to_copy.default',[t(0)],F,{'dtype':l(F)})
    n(4,'pow.Tensor_Scalar',[t(3),l(2)],F)
    n(5,'mean.dim',[t(4),['sequence',[l(-1)]],l(True)],F)
    n(6,'add.Tensor',[t(5),l(epsilon)],F)
    n(7,'rsqrt.default',[t(6)],F);n(8,'detach.default',[t(7)],F)
    n(9,'mul.Tensor',[t(3),t(7)],F)
    n(10,'_to_copy.default',[t(9)],B,{'dtype':l(B)})
    n(11,'mul.Tensor',[t(1),t(10)],B)
    forward=nodes;nodes=[]
    n(12,'mul.Tensor',[t(2),t(1)],B)
    n(13,'_to_copy.default',[t(12)],F,{'dtype':l(F)})
    n(14,'mul.Tensor',[t(13),t(3)],F);n(15,'mul.Tensor',[t(13),t(7)],F)
    n(16,'sum.dim_IntList',[t(14),['sequence',[l(2)]],l(True)],F)
    n(17,'detach.default',[t(8)],F);n(18,'pow.Tensor_Scalar',[t(17),l(3)],F)
    n(19,'mul.Scalar',[t(16),l(-.5)],F);n(20,'mul.Tensor',[t(19),t(18)],F)
    n(21,'expand.default',[t(20),['source_shape',None]],F)
    n(22,'div.Scalar',[t(21),l(width)],F)
    n(23,'pow.Tensor_Scalar',[t(3),l(1.)],F);n(24,'mul.Scalar',[t(23),l(2.)],F)
    n(25,'mul.Tensor',[t(22),t(24)],F);n(26,'add.Tensor',[t(15),t(25)],F)
    n(27,'_to_copy.default',[t(26)],B,{'dtype':l(B)})
    return dict(contract='actual_fp32_single_axis_rms_caller_and_adjoint_v1',hidden_width=width,
        forward=forward,backward=nodes,output_index=11,gradient_index=27,
        native_owner_implemented=False,numerical_native_accepted=False,public_model_accepted=False)


def unscaled_leaf_relation(owner):
    kind=_key(owner);metadata=owner.get('actual_unscaled_source_math')
    _require(kind in CLASSES and isinstance(metadata,dict),'Actual selected unscaled mathematical owner metadata missing')
    _require(owner.get('selector')=={}and owner.get('actual_expression')is None,
             'Unscaled leaf cannot substitute another precision/expression selector')
    if kind==RMS:
        _require(metadata.get('schema')=='ACTUAL_BF16_UNSCALED_RMS_OWNER_V1','Actual unscaled norm metadata type differs')
        shape=metadata.get('caller_shape',[]);epsilon=metadata.get('epsilon')
        _require(len(shape)==3 and all(type(n)is int and n>0 for n in shape)
            and shape[1]%32==shape[2]%32==0 and type(epsilon)in(int,float)
            and math.isfinite(epsilon)and epsilon>0,'Actual RMS B/S/H or epsilon differs')
        b,s,h=shape
        expected=_fixed_caller(h,float(epsilon))
        _require(_same(owner.get('actual_caller_graph'),expected)
            and _same(metadata.get('actual_literal_caller_graph'),expected),
            'Unscaled RMS full source caller/adjoint operation, dtype, order or reduction changed')
        _require(metadata.get('physical_shape')==[b*s,h]
            and metadata.get('actual_frozen_gamma')==dict(shape=[h],dtype='torch.bfloat16',requires_grad=False)
            and metadata.get('source_device_type')=='xla'
            and metadata.get('numerical_contract')==RMS_CONTRACT and metadata.get('source_primal_contract')==PRIMAL
            and metadata.get('primal_class')=='tt_finetune.runtime.compiled_rms_norm_composite.CompiledRMSNormComposite'
            and metadata.get('primal_normalized_shape')==[h]and metadata.get('primal_epsilon')==epsilon
            and metadata.get('actual_saved_indices')==[3,7,8],
            'Actual RMS fused-primal/literal statistics/checkpoint/immutable gamma binding changed')
        return dict(kind='fused_RMS_primal_literal_input_VJP',batch=b,sequence=s,hidden=h,epsilon=epsilon,
            exact_original_BF16_gamma_placement_and_single_terminal_adjoint_cast=True)
    _require(metadata.get('schema')=='ACTUAL_BF16_SOURCE_MATH_GQA_OWNER_V1','Actual GQA mathematical metadata type differs')
    g=metadata['geometry'];b,h,hk,s,d=[g[k]for k in('batch','heads','kv_heads','sequence','dimension')]
    _require(all(type(n)is int and n>0 for n in(b,h,hk,s,d))and h>hk and h%hk==0 and s%32==d%32==0,
             'Actual source GQA geometry is not independent positive B/grouped/tiled S/D')
    core=dict(batch=b,heads=h,kv_heads=hk,sequence=s,dimension=d,score_scale=1.,causal=True,window=None,
        mask_fill_fp32_bits='ff800000',permitted_mask_bits=0,operands_already_scaled=True)
    call=dict(algorithm='sdpa',query_scale_operations=[],query_scale_phases=[],score_scale=d**-.5,
        score_operand_dtype='torch.bfloat16',score_output_dtype='None',probability_dtype='None',
        score_scale_operations=[],softmax_input_dtype='None',softmax_output_dtype='None',eager_mask=None,
        actual_sdpa_source_call=dict(enable_gqa=True,mask_is_none=True,is_causal=True,query_heads=h,key_heads=hk,
            value_heads=hk,qkv_dtypes=['torch.bfloat16']*3))
    _require(_same(metadata.get('core'),core)and _same(metadata.get('actual_source_attention_call'),call)
        and metadata.get('source_consumer_binding_observed')is True and metadata.get('actual_source_mask_is_none')is True
        and metadata.get('source_execution_contract')==GQA_CONTRACT and metadata.get('source_device_type')=='xla'
        and metadata.get('statistics_precision')=='fp32-scratch-adjoint-v2'
        and metadata.get('scale')==d**-.5 and metadata.get('root_scale')==math.sqrt(d**-.5)
        and metadata.get('position_class')=='tt_finetune.runtime.dense_source_math_gqa_attention.SourceFullWidthSplitPosition'
        and metadata.get('position_tables')==[dict(shape=[1,1,s,d],dtype='torch.bfloat16',requires_grad=False)]*2
        and metadata.get('core_class')=='tt_finetune.runtime.dense_source_fp32_attention.SourceFP32TwoAxisAttention'
        and owner.get('actual_caller_graph')is None,'Actual source GQA scale/call/position/core/mask contract changed')
    return dict(kind='source_math_GQA_full_width_RoPE_FP32_repeat_VJP',**g,
        source_scale=d**-.5,raw_core_operands_already_scaled=True,
        BF16_fullwidth_position_then_FP32_QK_PV_and_repeat_adjoint_before_BF16=True)


def unscaled_leaf_selector_matches(owner,rule):
    if(rule.get('family')!=FAMILY or _key(owner)not in CLASSES or _key(rule)!=_key(owner)
            or rule.get('requires_fixed_complete_typed_leaf_relation')is not True):return False
    try:unscaled_leaf_relation(owner)
    except(KeyError,ValueError,TypeError):return False
    return True


def _rule(rule,family,sources):
    seals=rule.get('implementation_sources',{})
    if(rule.get('family')!=family or rule.get('status')!='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
        or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
        or rule.get('Source_transport_is_independent_numerical_reference')is not False
        or not set(REQUIRED_SOURCES)<=set(seals)or any(sources.get(k)!=v for k,v in seals.items())):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Unscaled RMS/GQA source/math authority not reviewed or source changed')


def _plans(relation):
    from .dense_source_fp32_attention import SourceFP32AttentionContract
    from ..kernels.tt_lang_source_fp32_attention import SourceFP32ForwardPlan,SourceFP32BackwardPlan
    c=SourceFP32AttentionContract(relation['batch'],relation['heads'],relation['kv_heads'],relation['sequence'],
        relation['dimension'],score_scale=1.,operands_already_scaled=True)
    return [SourceFP32ForwardPlan(c.geometry,alpha=1.,operands_already_scaled=True),
        *(SourceFP32BackwardPlan(c.geometry,phase,alpha=1.,operands_already_scaled=True)
          for phase in('row_correction','dq','dkdv'))]


def verify_source_math_gqa_program(record,rule,*,owners,current_source_files):
    """Actual full four-phase tables via original pure metadata factories."""
    _rule(rule,PROGRAM,current_source_files)
    seals=rule['implementation_sources']
    if any(seals.get(k)!=v for k,v in record['implementation'].get('source_files',{}).items()):
        raise ValueError('GQA raw program captured an unreviewed implementation dependency')
    item=record['artifact']
    _require(sha(item['path'])==item['sha256'],'Actual GQA descriptor artifact changed')
    artifact=json.loads(Path(item['path']).read_text());ports=record['observation']['ports']
    _require(record['observation']['attributes']['arg_roles']==','.join(record['arg_roles']),
             'Actual GQA callback roles differ from its recorded typed inputs')
    for owner in owners:
        if _key(owner)not in(ATT,DIRECT):continue
        relation=unscaled_leaf_relation(owner)
        for index,plan in enumerate(_plans(relation)):
            roles=list(plan.arg_roles)
            shapes=([plan.vector_shape]*4+[plan.statistics_shape]*2 if index==0 else
                [plan.vector_shape]*4+[plan.statistics_shape]*3+[plan.vector_shape]*(len(roles)-7))
            expected=dict(format_version=4,external_num_tensors=len(roles),num_tensors=len(roles),
                programs=[plan.program()])
            # Artifact-v4 uses an omitted empty internal-tensor vector (the
            # existing SDK/census default). Nonempty/None remains rejected.
            if (record['arg_roles']!=roles or len(ports)!=len(roles)
                    or any(p['dtype']!='f32'or p['shape']!=list(shape)for p,shape in zip(ports,shapes))
                    or artifact.get('internal_tensors',[])!=[]
                    or not all(artifact.get(k)==v for k,v in expected.items())):continue
            _require(bool(record.get('used_generic_indices')),'Unexecuted core constructor is not a used mathematical program')
            return dict(family=PROGRAM,phase=('forward','row_correction','dq','dkdv')[index],
                actual_geometry={k:relation[k]for k in('batch','heads','kv_heads','sequence','dimension')},
                actual_operation_id=record['operation_id'],actual_artifact_sha256=item['sha256'],
                full_actual_typed_ports_and_all_CPP_CB_NoC_program_tables_verified=True)
    raise ValueError('No actual original BF16-caller source-math GQA owner matches this complete program')


def verify_unscaled_leaf_composition(owners,rules,*,current_source_files,reviewed_core_programs):
    rows=[]
    for owner in owners:
        if _key(owner)not in CLASSES:continue
        matching=[r for r in rules if unscaled_leaf_selector_matches(owner,r)]
        if not matching:fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual unscaled RMS/GQA leaf has no reviewed fixed relation')
        rule=matching[0];_rule(rule,FAMILY,current_source_files);relation=unscaled_leaf_relation(owner)
        core=[]
        if _key(owner)in(ATT,DIRECT):
            g={k:relation[k]for k in('batch','heads','kv_heads','sequence','dimension')}
            core=[p for p in reviewed_core_programs if p.get('family')==PROGRAM and p.get('actual_geometry')==g
                and p.get('full_actual_typed_ports_and_all_CPP_CB_NoC_program_tables_verified')is True]
            _require({p['phase']for p in core}=={'forward','row_correction','dq','dkdv'},
                     'Actual source-math GQA owner lacks all four separately reviewed actual programs')
        rows.append(dict(role=owner['role'],relation=relation,matched_family=rule['id'],core_programs=core))
    return None if not rows else dict(schema='REVIEWED_ORIGINAL_UNSCALED_RMS_GQA_LEAVES_V1',leaves=rows,
        parent_engine_edges_and_actual_child_composition_still_required=True,
        whole_model_optimizer_physical_RNG_or_lifecycle_acceptance=False,actual_peak='UNKNOWN')
