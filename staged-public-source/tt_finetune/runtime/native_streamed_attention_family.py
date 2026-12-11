"""Fixed Source555 split-root Streamed two-axis numerical child tables.

This is the original BF16-position/repeat-before-root caller, not the distinct
promoted Dense GQA owner. The historical Source555 reference shares its
attention primitive; this adds no stock-HF independent attention claim.
"""
from contextlib import redirect_stdout,redirect_stderr
from copy import deepcopy
from functools import lru_cache
import hashlib,json,math,os,tempfile
from pathlib import Path

from .native_owner_families import canonical,fail,implementation_descriptor,sha
from .native_source555_projection_family import _normalized_implementation
from .native_source555_children_family import _isolated_function,_no_client,sdk_metadata_dependencies
from .native_used_owner_census import artifact_programs

FAMILY='ORIGINAL_SOURCE555_STREAMED_SPLIT_ROOT_ATTENTION_CHILD_TABLES_V1'
PREFIX='tt_finetune.kernels.'
FW=PREFIX+'tt_lang_two_axis_fp32_probability'
BW=PREFIX+'tt_lang_streamed_attention_backward_sequence'
GQA=PREFIX+'tt_lang_bounded_gqa_reduce'
ROPE=PREFIX+'tt_lang_inverse_rope_backward'
MODULES=(FW,BW,GQA,ROPE)
OWNER=('tt_finetune.runtime.streamed_two_axis_compiled_attention','StreamedTwoAxisCompiledAttention')
_LOGS={}

def sdk_cpp_dependencies():
    from .._runtime_bootstrap import bundled_site_packages
    root=Path(bundled_site_packages())
    names=('matmul','bcast','pack','tile_move_copy','eltwise_unary/where','eltwise_unary/fill',
        'eltwise_unary/exp','eltwise_unary/recip','eltwise_unary/typecast','eltwise_binary_sfpu','transpose')
    relative=['pjrt_plugin_tt/tt-metal/tt_metal/hw/inc/api/compute/'+name+'.h'for name in names]
    relative+=['pjrt_plugin_tt/tt-metal/ttnn/cpp/ttnn/kernel_lib/'+name for name in(
        'reduce_helpers_dataflow.hpp','reduce_helpers_dataflow.inl','reduce_helpers_compute.hpp',
        'reduce_helpers_compute.inl','reduce_helpers_common.hpp')]
    relative+=['pjrt_plugin_tt/tt-metal/tt_metal/tt-llk/tt_llk_blackhole/common/inc/sfpu/ckernel_sfpu_where.h']
    return{p:sha(root/p)for p in relative}

def _pending(message):fail('NATIVE_OWNER_CAPABILITY_PENDING',message)

def streamed_source_contexts(selections):
    """Actual Source post-update binding, not an inferred model/default flag."""
    result=[]
    for selection in selections:
        owners=[o for o in selection['owners']if(o.get('module'),o.get('qualname'))==OWNER]
        if not owners:continue
        context=selection.get('actual_default_streamed_context')
        if(not isinstance(context,dict)or context.get('schema')!='ACTUAL_SOURCE_DEFAULT_STREAMED_POST_UPDATE_CONTEXT_V1'
                or context.get('origin')!='LIVE_SOURCE_POST_UPDATE_METADATA'
                or context.get('actual_chain_class')!='tt_finetune.runtime.streamed_layer_chain.StreamedLayerChain'
                or context.get('selected_engine_chain_replay_wrapper_binding')is not True
                or context.get('compact_attention_context_bound')is not False
                or context.get('activation_dtype')!='torch.bfloat16'):
            _pending('Raw attention needs its actual live Source555 Streamed caller binding')
        g=context['actual_chain_geometry'];layers=g['layers'];s,q,k,d=[g[n]for n in('sequence_length','query_heads','kv_heads','head_dim')]
        bindings=context['layer_bindings']
        if(g.get('batch_size')!=1 or any(type(v)is not int or v<=0 for v in(layers,s,q,k,d))
                or s%32 or d not in(64,128)or q%k or g.get('attention_scale')!=d**-.5
                or len(owners)!=layers or len(bindings)!=layers
                or sorted(x['layer']for x in bindings)!=list(range(layers))
                or any(x['actual_attention_class']!='.'.join(OWNER)or x['position_mode']not in('none','split_half_rope')for x in bindings)):
            _pending('Raw attention actual caller geometry/position/selected delegate differs')
        for b in bindings:
            if b['position_mode']=='split_half_rope'and any(b[n]!=dict(shape=[s,d],dtype='torch.bfloat16',requires_grad=False)for n in('cosine','sine')):
                raise ValueError('Original BF16 position table source binding changed')
        row=dict(batch=1,heads=q,kv_heads=k,tokens=s,dimension=d,
            position_modes=sorted({b['position_mode']for b in bindings}),
            actual_attention_owners=layers,BF16_position_and_repeat_before_FP32_root=True,
            compact_FP32_dQ_key_distinct=True,BF16_terminal_before_one_pack_GQA=True)
        if row not in result:result.append(row)
    if not result:_pending('No actual source-selected Streamed two-axis owner for numerical child')
    return result

def _factory(module,g):
    from .dense_two_axis_eager_attention import TwoAxisEagerPlan
    from ..kernels.tt_lang_two_axis_fp32_probability import FP32ProbabilityForwardPlan,FP32ProbabilityBackwardPlan,build_fp32_probability_forward
    from ..kernels.tt_lang_two_axis_output_schedule import output_scheduled_plan
    from ..kernels.tt_lang_separate_key_adjoint import SeparateKeyDQPlan
    from ..kernels.tt_lang_streamed_attention_backward_sequence import build_streamed_fp32_backward_sequence
    from ..kernels.tt_lang_bounded_gqa_reduce import BoundedGQAReducePlan,build_bounded_gqa_reduce
    geometry=TwoAxisEagerPlan(1,g['heads'],g['tokens'],g['dimension'])
    forward=output_scheduled_plan(FP32ProbabilityForwardPlan(geometry,'additive'))
    backward={phase:output_scheduled_plan(FP32ProbabilityBackwardPlan(geometry,phase,'additive'))
              for phase in('row_correction','dq','dkdv')}
    key=SeparateKeyDQPlan(backward['dq'],g['kv_heads'])
    vector=list(forward.vector_shape);stats=list(forward.statistics_shape)
    t=lambda shape,dtype:dict(shape=shape,dtype=dtype)
    if module==FW:
        return build_fp32_probability_forward(forward),[t(vector,'f32')]*4+[t(stats,'f32')]*2
    if module==BW:
        return build_streamed_fp32_backward_sequence(backward['row_correction'],key,backward['dkdv']),(
            [t(vector,'f32')]*4+[t(stats,'f32')]*2+[t(list(key.original_key_shape),'f32'),t(stats,'f32')]+[t(vector,'f32')]*3)
    if module==GQA:
        if g['heads']==g['kv_heads']:raise ValueError('No GQA reduction is executed for actual MHA')
        group=BoundedGQAReducePlan(1,g['heads'],g['kv_heads'],g['tokens'],g['dimension'])
        return build_bounded_gqa_reduce(group),[t(list(group.input_shape),'bf16'),t(list(group.output_shape),'bf16')]
    if module==ROPE:
        if 'split_half_rope'not in g['position_modes']:raise ValueError('No inverse RoPE in this actual Source caller')
        from ..kernels.tt_lang_inverse_rope_backward import build_tt_lang_inverse_rope_backward
        s,d,q,k=g['tokens'],g['dimension'],g['heads'],g['kv_heads']
        return build_tt_lang_inverse_rope_backward(sequence_length=s,query_heads=q,kv_heads=k,head_dim=d),[
            t([q*s,d],'bf16'),t([k*s,d],'bf16'),t([s,d],'bf16'),t([s,d],'bf16'),t([(q+k)*s,d],'bf16')]
    raise ValueError('Different numerical attention source module')

def _constructor_identity(module,g,entry,record,capture,sources):
    """Keep the actual Source name, proving its one path-dependent factory."""
    result=dict(actual_Source_operation_id=record['operation_id'],actual_Source_version_tag=record['version_tag'],
        current_rebuilt_operation_id=entry.operation_id,current_rebuilt_version_tag=entry.version_tag)
    if entry.operation_id==record['operation_id']and entry.version_tag==record['version_tag']:
        return dict(result,relation='LITERAL_ORIGINAL_FACTORY_IDENTITY')
    if module!=GQA:return None
    if not isinstance(capture,dict)or not isinstance(capture.get('lineage'),dict):
        raise ValueError('GQA constructor source-location identity requires original capture provenance')
    root=Path(capture['lineage']['path']).resolve(strict=True).parent
    request_path=root/'request.json';request=json.loads(request_path.read_text())
    if request.get('job')!=str(root)or not isinstance(request.get('package_sources'),dict)or not isinstance(request.get('inputs'),dict):
        raise ValueError('Original archived Source package/input seals missing')
    rel='kernels/tt_lang_bounded_gqa_reduce.py';key='package:tt_finetune/'+rel
    expected=sources[rel]
    if request['package_sources'].get(key)!=expected:raise ValueError('Archived GQA constructor source differs from sealed original factory')
    candidates=[]
    for name,digest in request['inputs'].items():
        p=Path(name)
        if p.is_absolute()and '..'not in p.parts and tuple(p.parts[-3:])==('tt_finetune','kernels','tt_lang_bounded_gqa_reduce.py')and digest==expected:
            candidates.append(p)
    if len(candidates)!=1:raise ValueError('One exact archived GQA factory location is required')
    source_path=candidates[0];cpp=source_path.parent/'cpp';source_hashes={}
    for role in('reader','compute','writer'):
        relative='kernels/cpp/gqa_reduce_'+role+'.cpp';absolute=cpp/('gqa_reduce_'+role+'.cpp');digest=sources[relative]
        if(request['package_sources'].get('package:tt_finetune/'+relative)!=digest
                or request['inputs'].get(str(absolute))!=digest):
            raise ValueError('Archived GQA CPP absolute keys/content are not original sealed Source inputs')
        source_hashes[str(absolute)]=digest
    # Literal original Source555 BoundedGQAReducePlan.identity document. Only
    # its archived path KEYS differ; program, geometry and content hashes do not.
    from ..kernels.tt_lang_bounded_gqa_reduce import BoundedGQAReducePlan
    plan=BoundedGQAReducePlan(1,g['heads'],g['kv_heads'],g['tokens'],g['dimension'])
    document=dict(contract='existing_one_pack_GQA_member_math_bounded_generic_rows_v1',geometry=vars(plan),
        program=plan.program(),implementation_sha256=expected,source_sha256=source_hashes)
    digest=hashlib.sha256(json.dumps(document,sort_keys=True).encode()).hexdigest()
    if(record['version_tag']!=digest or record['operation_id']!='tt_finetune.experimental.bounded_gqa_reduce.'+digest):
        raise ValueError('Captured GQA identity does not recompute from actual archived Source keys/CPP/geometry')
    return dict(result,relation='ORIGINAL_GQA_ABSOLUTE_CPP_KEY_CONSTRUCTOR_IDENTITY_V1',
        archived_request=dict(path=str(request_path),sha256=sha(request_path)),archived_factory_source=str(source_path),
        archived_CPP_source_keys_and_SHA256=source_hashes,recomputed_actual_Source_identity=digest,
        identity_document_sha256=hashlib.sha256(canonical(document)).hexdigest(),
        numerical_program_geometry_and_content_hashes_unchanged=True,
        actual_Source_identity_not_rewritten=True)

@lru_cache(maxsize=128)
def _render(module,geometry,port_metadata):
    available=next(int(l.split()[1])*1024 for l in Path('/proc/meminfo').read_text().splitlines()if l.startswith('MemAvailable:'))
    if available<10*1024**3:raise RuntimeError('Original attention metadata requires10GiB HOST headroom')
    _no_client()
    from tt_torch import tt_lang as sdk
    operation,_=_factory(module,json.loads(geometry));entry=operation._tt_lang_operation_entry
    private=sdk.OperationEntry(operation_id=entry.operation_id,version_tag=entry.version_tag,
        arg_roles=entry.arg_roles,impl=_isolated_function(entry.impl))
    ports=json.loads(port_metadata);before=dict(sdk._RESOLVED_ARTIFACT_CACHE)
    args=sdk._make_deviceless_ttnn_args([p['shape']for p in ports],[p['dtype']for p in ports],['']*len(ports))
    with tempfile.NamedTemporaryFile(mode='w+',prefix='tt-finetune-streamed-attention-',suffix='.log',delete=False)as log:
        try:
            with redirect_stdout(log),redirect_stderr(log):
                result=json.loads(sdk._serialize_compiled_operation(sdk._drive_ttl_compile(private,args)))
        except Exception as error:raise RuntimeError('Original attention metadata failed; detailed log '+log.name)from error
        finally:
            log.flush();os.fsync(log.fileno());_LOGS[(module,geometry,port_metadata)]=dict(path=log.name,sha256=sha(log.name))
    if sdk._RESOLVED_ARTIFACT_CACHE!=before:raise RuntimeError('Original Source attention resolver cache changed')
    _no_client();return result

def verify_streamed_attention_child(record,rule,*,current_source_files,selections,capture=None):
    if(rule.get('family')!=FAMILY or rule.get('status')!='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
            or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
            or rule.get('Source_transport_is_independent_numerical_reference')is not False):
        _pending('Original Streamed split-root attention mathematical child review is pending')
    seals=rule.get('implementation_sources',{})
    if(not seals or any(current_source_files.get(k)!=v for k,v in seals.items())
            or any(seals.get(k)!=v for k,v in record['implementation']['source_files'].items())):
        _pending('Original Streamed attention numerical generator/caller dependency changed')
    if rule.get('sdk_metadata_dependencies')!=sdk_metadata_dependencies():_pending('Original qualified attention serializer changed')
    if rule.get('sdk_cpp_dependencies')!=sdk_cpp_dependencies():
        _pending('Original attention SDK mathematical header changed')
    modules={f['module']for f in record['implementation']['functions']if f['module']in MODULES}
    if len(modules)!=1:raise ValueError('Actual attention child numerical module is ambiguous')
    module=modules.pop();ports=record['observation']['ports'];attrs=record['observation']['attributes']
    if(any(set(p)-{'shape','dtype','wrapper_identity'}for p in ports)
            or any(any(type(v)is not int or v<=0 for v in p['shape'])for p in ports)
            or attrs.get('kernel_id')!=record['operation_id']or attrs.get('version_tag')!=record['version_tag']
            or attrs.get('arg_roles')!=','.join(record['arg_roles'])or attrs.get('shard_spec','')!=''
            or set(attrs)-{'kernel_id','version_tag','arg_roles','shard_spec'}):
        raise ValueError('Actual Streamed attention typed source identity changed')
    candidates=[]
    for g in streamed_source_contexts(selections):
        operation,expected_ports=_factory(module,g);entry=operation._tt_lang_operation_entry
        if(list(entry.arg_roles)==record['arg_roles']
                and expected_ports==[dict(shape=p['shape'],dtype=p['dtype'])for p in ports]):
            relation=_constructor_identity(module,g,entry,record,capture,current_source_files)
            if relation is not None:candidates.append((g,entry,relation))
    if len(candidates)!=1:raise ValueError('Actual Streamed typed plan/factory/ports do not have one complete source-parent relation')
    g,entry,identity_relation=candidates[0]
    import tt_finetune
    expected=implementation_descriptor(entry,Path(tt_finetune.__file__).resolve().parent)
    if canonical(_normalized_implementation(expected))!=canonical(_normalized_implementation(record['implementation'])):
        raise ValueError('Actual full Streamed attention closure/program literals changed')
    item=record['artifact']
    if sha(item['path'])!=item['sha256']:raise ValueError('Actual Source attention artifact changed')
    actual=json.loads(Path(item['path']).read_text());metadata=actual.pop('operand_metadata',None)
    if(not isinstance(metadata,dict)or set(metadata)!={'shapes','dtypes','layouts','mesh_shape','arg_roles','shard_spec'}
            or metadata['shapes']!=[p['shape']for p in ports]or metadata['dtypes']!=[p['dtype']for p in ports]
            or metadata['arg_roles']!=','.join(record['arg_roles'])or metadata['mesh_shape']!=[1,1]
            or metadata['shard_spec']not in(None,'')or len(metadata['layouts'])!=len(ports)):
        raise ValueError('Actual attention complete typed metadata differs')
    for p,layout in zip(ports,metadata['layouts'],strict=True):
        if len(p['shape'])!=2:raise ValueError('Source555 child requires its original rank2 physical interface')
        r,c=p['shape'];exact=('#ttnn.ttnn_layout<(d0, d1) -> (d0, d1), <1x1>, memref<'
            +str((r+31)//32)+'x'+str((c+31)//32)+'x!ttcore.tile<32x32, '+p['dtype']+'>, #ttnn.buffer_type<dram>>, <interleaved>>')
        if layout not in('',exact):raise ValueError('Source555 attention changed tile/DRAM/interleaved layout')
    geometry=canonical(g).decode();typed=canonical([dict(shape=p['shape'],dtype=p['dtype'])for p in ports]).decode()
    expected_table=_render(module,geometry,typed)
    if canonical(actual)!=canonical(expected_table):raise ValueError('Actual full original attention CPP/CB/core/config/compact operand tables changed')
    programs=artifact_programs(actual,[dict(shape=p['shape'],dtype={'f32':'Float32','bf16':'BFloat16'}[p['dtype']],memory='DRAM')for p in ports])
    expected_count=3 if module==BW else 1
    if len(programs)!=expected_count:raise ValueError('Original attention physical phase count changed')
    return dict(family=FAMILY,source_module=module,actual_operation_id=record['operation_id'],
        actual_source_parent_geometry=g,actual_GenericOp_programs=len(programs),
        actual_source_constructor_identity=identity_relation,
        full_actual_source_factory_tables_and_typed_ports_verified=True,
        metadata_compile_log=deepcopy(_LOGS[(module,geometry,typed)]),
        original_Source555_declared_reference_shares_attention_primitive=True,
        new_stock_HF_independent_attention_or_physical_peak_or_lifecycle_acceptance=False,
        source_native_payload_RNG_CQ_physical_ownership_and_parent_guards_still_required=True)
