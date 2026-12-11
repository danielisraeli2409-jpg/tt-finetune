"""Original555 fixed-scalar packed AdamW, distinct from scheduled AdamW."""
import ast
from copy import deepcopy
from contextlib import redirect_stdout,redirect_stderr
import hashlib
import inspect
import json
import os
from pathlib import Path
import tempfile
import textwrap
from types import FunctionType,SimpleNamespace

from .native_owner_families import fail,identity,sha,pin

FAMILY='ORIGINAL_SOURCE555_PACKED_ADAMW_RAW_IDENTITY_V1'
PROGRAM='ORIGINAL_SOURCE555_PACKED_ADAMW_PROGRAM_TABLES_V1'
SCHEMA='REVIEWED_SOURCE555_PACKED_ADAMW_RAW_IDENTITY_COMPOSITION_V1'
MODULE='tt_finetune.kernels.tt_lang_adamw_descriptor_owner'
REQUIRED_SOURCES=('runtime/resident_engine.py','runtime/resident_training_ops.py',
    'runtime/descriptor_builder.py','runtime/descriptor_provenance.py',
    'kernels/adamw_descriptor_bundle.py','kernels/tt_lang_adamw_descriptor_owner.py',
    'kernels/tt_lang_adamw.py','kernels/tt_lang_adamw_exact.py',
    'kernels/tt_lang_program_composition.py',
    'kernels/cpp/adamw_exact_moments_compute.cpp',
    'kernels/cpp/adamw_exact_denominator_compute.cpp',
    'kernels/cpp/adamw_exact_epsilon_compute.cpp',
    'kernels/cpp/adamw_exact_parameter_compute.cpp',
    'kernels/cpp/adamw_exact_parameter_prepare_compute.cpp',
    'kernels/cpp/adamw_exact_parameter_finalize_compute.cpp',
    'kernels/cpp/adamw_exact_parameter_add_compute.cpp',
    'kernels/cpp/adamw_exact_parameter_commit_compute.cpp')

def _pending(message):fail('NATIVE_OWNER_CAPABILITY_PENDING',message)
def _ast(value):return hashlib.sha256(ast.dump(value,include_attributes=False).encode()).hexdigest()

def source_adamw_bundle_metadata(value):
    """One real immutable constructor; Path is provenance, never a fake dtype."""
    if(type(value).__module__,type(value).__qualname__)!=('tt_finetune.kernels.adamw_descriptor_bundle','ExactAdamWDescriptorBundle'):
        return None
    from ..kernels.adamw_descriptor_bundle import ExactAdamWDescriptorBundle,load_exact_adamw_descriptor_bundle
    if type(value)is not ExactAdamWDescriptorBundle:raise ValueError('Original AdamW bundle class identity changed')
    loaded=load_exact_adamw_descriptor_bundle(value.path,rows=value.rows,
        gradient_prefix_pages=value.gradient_prefix_pages,gradient_pages=value.gradient_pages,
        granularity=value.granularity)
    if(dict(value.hashes)!=dict(loaded.hashes)or dict(value.descriptors)!=dict(loaded.descriptors)):
        raise ValueError('Actual immutable AdamW bundle differs from original validated payloads')
    path=Path(inspect.getsourcefile(ExactAdamWDescriptorBundle)).resolve(strict=True)
    return dict(type='tt_finetune.kernels.adamw_descriptor_bundle.ExactAdamWDescriptorBundle',
        fields=dict(rows=value.rows,gradient_prefix_pages=value.gradient_prefix_pages,
            gradient_pages=value.gradient_pages,granularity=value.granularity,hashes=dict(value.hashes)),
        source='kernels/adamw_descriptor_bundle.py',source_sha256=sha(path),
        existing_constructor_validation_passed=True,actual_payloads_verified_by_original_loader=True,
        descriptor_manifest=pin(Path(value.path)/'manifest.json'),
        filesystem_path_is_provenance_NOT_numeric_parameter=True)

def selected_original_update_tail(function):
    """Omit only the disabled clip-output retention member, never math/IO."""
    fn=deepcopy(function)
    begin=next(i for i,node in enumerate(fn.body)if isinstance(node,ast.If)
        and ast.unparse(node.test)=='adamw_input_boundary is not None')
    body=[]
    for node in fn.body[begin:]:
        if isinstance(node,ast.Assign)and any(ast.unparse(t)=='self.clipped_gradient_output'for t in node.targets):
            if len(node.targets)!=1 or ast.unparse(node.value)!='clipped':
                raise ValueError('Clip output retention contains additional work')
            continue
        if (isinstance(node,ast.If)and ast.unparse(node.test)=="getattr(self, '_gradient_clipping_enabled', True)"
                and len(node.body)==1 and isinstance(node.body[0],ast.Assign)
                and [ast.unparse(t)for t in node.body[0].targets]==['self.clipped_gradient_output']
                and ast.unparse(node.body[0].value)=='clipped'and not node.orelse):continue
        body.append(node)
    return ast.Module(body=body,type_ignores=[])

def legacy_optimizer_source_scope():
    from .resident_engine import PackedUpdateEngine,AdamWScalars,_selected_gradient_clipping
    from .resident_training_ops import _adamw_scalars,_adamw_schedule_steps
    def tree(fn):return ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
    return dict(schema='ORIGINAL_PACKED_ADAMW_SELECTED_SOURCE_AST_V1',
        original_8operand_update_tail=_ast(selected_original_update_tail(tree(PackedUpdateEngine.clip_adamw))),
        complete_selected_caller=_ast(tree(PackedUpdateEngine.clip_adamw)),
        scalar_fields=_ast(tree(AdamWScalars)),scalar_preparation=_ast(tree(_adamw_scalars)),
        scalar_counter_schedule=_ast(tree(_adamw_schedule_steps)),
        clip_policy_selection=_ast(tree(_selected_gradient_clipping)),
        disabled_identity='clipped = gradients',
        source_typed_and_scheduled_branches_NOT_admitted=True)

def legacy_packed_optimizer_metadata(owner):
    if (type(owner).__module__,type(owner).__qualname__)!=('tt_finetune.runtime.resident_engine','PackedUpdateEngine'):
        return None
    if getattr(owner,'_source_typed_state_policy',None)is not None or hasattr(owner,'_scheduled_optimizer'):return None
    operation=owner.adamw_owner
    if getattr(operation,'experimental_backend',None)not in(
            'adamw_descriptor_owner_v1','adamw_descriptor_owner_metadata_templates_v2'):return None
    return dict(schema='ACTUAL_SOURCE_ORIGINAL_PACKED_UPDATE_OWNER_V1',
        source_typed_state_policy=None,scheduled_optimizer_present=False,
        clipping_enabled=getattr(owner,'_gradient_clipping_enabled',None),
        maximum=getattr(owner,'_gradient_clipping_maximum','UNOBSERVED'),
        debug_split=owner._debug_split_adamw,debug_zero=owner._debug_zero_adamw,
        debug_seeded_state=os.environ.get('TT_FINETUNE_DEBUG_ADAMW_SEEDED_STATE','0').strip().lower()in{'1','true','yes','on'},
        debug_host_fence=os.environ.get('TT_FINETUNE_DEBUG_ADAMW_HOST_FENCE','0').strip().lower()in{'1','true','yes','on'},
        state_shape=list(owner.optimizer_state.shape),state_dtype=str(owner.optimizer_state.dtype),
        gradient_shape=list(owner.packed.gradient_plan.physical_shape),
        distinct_output_wrappers=len(owner._optimizer_outputs)==2 and owner._optimizer_outputs[0]is not owner._optimizer_outputs[1],
        compact_templates=owner.compact_adamw_templates,
        descriptor=dict(path=operation.descriptor_bundle,rows=operation.rows,
            gradient_prefix_pages=operation.gradient_page_offset,gradient_pages=operation.gradient_pages,
            granularity=operation.granularity,phase_sha256=dict(operation.descriptor_hashes)))

def _rule(rule,family,sources):
    if(rule.get('family')!=family or rule.get('status')!='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
            or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
            or rule.get('Source_transport_is_independent_numerical_reference')is not False):
        _pending('Original packed AdamW needs separately reviewed original numerical authority')
    seals=rule.get('implementation_sources',{})
    if not set(REQUIRED_SOURCES)<=set(seals)or any(sources.get(k)!=v for k,v in seals.items()):
        _pending('Original packed AdamW/scalar/descriptor source scope changed')
    if family==PROGRAM:
        from .native_source555_children_family import sdk_metadata_dependencies
        if rule.get('sdk_metadata_dependencies')!=sdk_metadata_dependencies():
            _pending('Original packed AdamW qualified SDK metadata compiler/serializer changed')

def _cell(value):return(lambda:value).__closure__[0]

def _original_operation_tables(operation):
    """Run ONLY original dictionary assembly; original compile probe omitted."""
    entry=operation._tt_lang_operation_entry
    function=entry.impl
    closure=dict(zip(function.__code__.co_freevars,function.__closure__ or()))
    if 'implementation'in closure:function=closure['implementation'].cell_contents
    if function.__module__!=MODULE or function.__qualname__!='build_tt_lang_adamw_descriptor_owner.<locals>.operation':
        raise ValueError('Original descriptor table factory changed')
    sink=SimpleNamespace();cache={'metadata-only':sink};called=[]
    def omitted_probe(*_):
        if not cache:raise ValueError('Original metadata sink disappeared')
        called.append(True)
    namespace=dict(function.__globals__);namespace['_clear_ttl_compile_wrapper_cache']=lambda _:None
    cells=tuple(_cell(omitted_probe)if name=='_probe'else cell
        for name,cell in zip(function.__code__.co_freevars,function.__closure__ or()))
    clone=FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,cells)
    clone(*(SimpleNamespace()for _ in range(8)))
    if called!=[True]or not isinstance(getattr(sink,'program_sequence',None),list):
        raise ValueError('Original AdamW table assembly changed its single probe')
    return dict(programs=sink.program_sequence,internal_tensors=sink.internal_tensors)

def _source_generated_tables(rows,prefix,granularity,compact):
    from .descriptor_builder import build_adamw_descriptor_bundle
    from ..kernels.tt_lang_adamw_descriptor_owner import build_tt_lang_adamw_descriptor_owner
    # Existing SDK device-less typed TTL construction; no buffers/device/client,
    # optimizer execution, model or independent reference is created here.
    from .native_source555_children_family import _no_client
    _no_client()
    with tempfile.NamedTemporaryFile(mode='w+',prefix='tt-finetune-adamw-metadata-',suffix='.log',delete=False)as log:
        try:
            with redirect_stdout(log),redirect_stderr(log),tempfile.TemporaryDirectory(prefix='tt-finetune-adamw-family-')as directory:
                build_adamw_descriptor_bundle(directory,rows=rows,prefix_pages=prefix,granularity=granularity)
                operation=build_tt_lang_adamw_descriptor_owner(descriptor_bundle=directory,compact_templates=compact)
                tables=_original_operation_tables(operation)
                # Serialize the original complete parent tensor table unchanged.
                from tt_torch.tt_lang import _serialize_compiled_operation
                serialized=json.loads(_serialize_compiled_operation(SimpleNamespace(
                    num_tensors=8,program_sequence=tables['programs'],internal_tensors=tables['internal_tensors'])))
                result=operation._tt_lang_operation_entry,dict(programs=serialized['programs'],
                    internal_tensors=serialized['internal_tensors']),dict(operation.descriptor_hashes)
        except Exception as error:
            raise RuntimeError('Original AdamW metadata preparation failed; detailed log: '+log.name)from error
        finally:
            log.flush();os.fsync(log.fileno())
    _no_client()
    return result

def verify_legacy_packed_program(record,rule,*,current_source_files):
    _rule(rule,PROGRAM,current_source_files)
    impl=record['implementation']
    if any(rule['implementation_sources'].get(k)!=v for k,v in impl.get('source_files',{}).items()):
        _pending('Original packed AdamW captured an unreviewed implementation dependency')
    if not any(row.get('module')==MODULE and row.get('qualname')=='build_tt_lang_adamw_descriptor_owner.<locals>.operation'
            for row in impl.get('functions',())):raise ValueError('Not the original packed descriptor operation')
    ports=record['observation']['ports'];roles=['in']*7+['out']
    if len(ports)!=8 or record['arg_roles']!=roles or record['observation']['attributes']['arg_roles']!=','.join(roles):
        raise ValueError('Original AdamW changed its eight operand roles')
    if [p['dtype']for p in ports]!=['bf16','bf16','bf16','f32','f32','bf16','f32','bf16']:
        raise ValueError('Original AdamW/scalar operand precision changed')
    shape=ports[0]['shape'];raw=ports[1]['shape']
    if(len(shape)!=2 or shape[1]!=32 or type(shape[0])is not int or shape[0]<=0 or shape[0]%96
            or ports[7]['shape']!=shape or len(raw)!=2 or raw[1]!=32 or raw[0]%32):
        raise ValueError('Original AdamW physical p/m/v/raw geometry changed')
    rows=shape[0]//3;pages=rows//32;prefix=raw[0]//32-pages
    if prefix<0 or any(ports[i]['shape']!=[32,32]for i in(2,3,4)):
        raise ValueError('Original AdamW raw prefix or scalar tile layout changed')
    compact=ports[5]['shape']==[32,32]and ports[6]['shape']==[32,32]
    if not compact and [ports[5]['shape'],ports[6]['shape']]!=[[4*rows,32],[rows,32]]:
        raise ValueError('Original AdamW workspace metadata or full templates changed')
    if ports[7]['wrapper_identity']in[p['wrapper_identity']for p in ports[:7]]:
        raise ValueError('Original AdamW destination wrapper aliases an input')
    # Granularity is an actual factory field, not parsed from a permissive ID.
    bundles=[row for row in impl.get('constructor_plans',())
        if row.get('type')=='tt_finetune.kernels.adamw_descriptor_bundle.ExactAdamWDescriptorBundle']
    if len(bundles)!=1:_pending('Actual AdamW immutable descriptor constructor fields missing')
    constructor=bundles[0];bundle=constructor['fields']
    if (constructor.get('existing_constructor_validation_passed')is not True
            or constructor.get('actual_payloads_verified_by_original_loader')is not True
            or constructor.get('source_sha256')!=rule['implementation_sources']['kernels/adamw_descriptor_bundle.py']
            or bundle.get('rows')!=rows or bundle.get('gradient_prefix_pages')!=prefix or bundle.get('gradient_pages')!=pages):
        raise ValueError('Actual original AdamW bundle constructor/typed geometry changed')
    granularity=bundle.get('granularity')
    if type(granularity)is not int or granularity<1 or pages%granularity:
        raise ValueError('Original AdamW actual granularity changed')
    entry,tables,hashes=_source_generated_tables(rows,prefix,granularity,compact)
    if bundle.get('hashes')!=hashes:raise ValueError('Actual AdamW full phase hashes differ from unchanged source')
    if len(tables['programs'])!=4 or len(tables['internal_tensors'])!=3:
        raise ValueError('Original AdamW four phases/three private workspaces changed')
    if record['operation_id']!=entry.operation_id or record['version_tag']!=entry.version_tag:
        raise ValueError('Actual AdamW descriptor hashes/geometry differ from original source tables')
    item=record['artifact']
    if sha(item['path'])!=item['sha256']:raise ValueError('Actual AdamW physical artifact changed')
    artifact=json.loads(Path(item['path']).read_text())
    expected=dict(format_version=4,external_num_tensors=8,num_tensors=11,**tables)
    if any(artifact.get(k)!=v for k,v in expected.items()):
        raise ValueError('Actual AdamW phases/operands/CPP/CB/private tables differ from original source')
    if not record.get('used_generic_indices'):raise ValueError('Unexecuted AdamW construction is not numerical authority')
    return dict(family=PROGRAM,operation_id=record['operation_id'],observation_identity=identity(record['observation']),
        artifact_sha256=item['sha256'],rows=rows,gradient_prefix_pages=prefix,gradient_pages=pages,
        granularity=granularity,compact_templates=compact,actual_AdamWScalars_8port_join=True,
        original_program_table_verified=True,separate_full_SourceNative_physical_CQ_required=True)

def verify_legacy_packed_optimizer_composition(owners,rules,*,layout,source_result,census,reviewed_custom,current_source_files):
    owners=[owner for owner in owners if(owner.get('role'),owner.get('module'),owner.get('qualname'))==
        ('optimizer','tt_finetune.runtime.resident_engine','PackedUpdateEngine')]
    if not owners:return None
    if len(owners)!=1:raise ValueError('Original packed optimizer duplicated')
    if owners[0].get('actual_source_packed_update',{}).get('clipping_enabled')is True:
        from .native_original_packed_clip_family import verify_active_original_packed_optimizer_composition
        return verify_active_original_packed_optimizer_composition(owners,rules,layout=layout,
            source_result=source_result,census=census,reviewed_custom=reviewed_custom,current_source_files=current_source_files)
    owner=owners[0]
    matching=[r for r in rules if r.get('family')==FAMILY and r.get('selector')==owner.get('selector')]
    if len(matching)!=1:_pending('Original packed optimizer branch lacks its reviewed source family')
    rule=matching[0];_rule(rule,FAMILY,current_source_files)
    if rule.get('legacy_optimizer_source_scope')!=legacy_optimizer_source_scope():
        _pending('Original packed AdamW selected tail/scalar/identity AST scope changed')
    if owner['selector']!={'source_typed_state_policy':None}:
        _pending('Source-typed optimizer is not the original fixed-scalar branch')
    selected=source_result.get('execution',{}).get('selected_gradient_processing',{})
    if (selected.get('mode')!='disabled_raw_passthrough'or selected.get('maximum','MISSING')is not None
            or selected.get('clipping_programs')!=0 or source_result.get('global_steps',0)<1
            or source_result.get('torch_fx_fusion')is not False or source_result.get('optimizer_tile_packed')is not True):
        _pending('Original fixed-scalar family here admits only actual disabled raw gradient passthrough')
    if layout.get('state_dtype')!='torch.bfloat16' or layout.get('optimizer_metadata',{}).get('format')!='tt_finetune_resident_adamw_v1':
        raise ValueError('Original packed AdamW state ABI substituted')
    metadata=owner.get('actual_source_packed_update')
    if not isinstance(metadata,dict)or metadata.get('schema')!='ACTUAL_SOURCE_ORIGINAL_PACKED_UPDATE_OWNER_V1':
        _pending('Actual original packed optimizer selection/resource flags missing')
    for key in('scheduled_optimizer_present','clipping_enabled','debug_split','debug_zero','debug_seeded_state','debug_host_fence'):
        if metadata.get(key)is not False:_pending('Original packed source branch/debug policy differs: '+key)
    if metadata.get('maximum','MISSING')is not None or metadata.get('source_typed_state_policy','MISSING')is not None:
        raise ValueError('Actual source packed identity selection changed')
    if metadata.get('distinct_output_wrappers')is not True:raise ValueError('Original two output wrapper lifetimes missing')
    if metadata.get('state_shape')!=layout.get('physical_optimizer_shape')or metadata.get('state_dtype')!=layout.get('state_dtype'):
        raise ValueError('Original packed optimizer does not own the actual full physical state')
    reviewed={}
    for row in reviewed_custom:
        key=(row['operation_id'],row.get('observation_identity'),row.get('artifact_sha256'))
        reviewed.setdefault(key,[]).extend(row['families'])
    joins=[]
    for record in census.get('used_operations',()):
        key=(record['operation_id'],identity(record['observation']),record['artifact']['sha256'])
        for relation in reviewed.get(key,()):
            if relation.get('family')==PROGRAM:joins.append(relation)
    if not joins:_pending('Actual original AdamW typed program-table family absent')
    descriptor=metadata['descriptor']
    for join in joins:
        if (join['rows']*3!=metadata['state_shape'][0]or join['rows']!=descriptor['rows']
                or join['gradient_prefix_pages']!=descriptor['gradient_prefix_pages']
                or join['gradient_pages']!=descriptor['gradient_pages']
                or join['granularity']!=descriptor['granularity']
                or join['compact_templates']!=metadata['compact_templates']
                or metadata['gradient_shape']!=[(join['gradient_prefix_pages']+join['gradient_pages'])*32,32]):
            raise ValueError('Original packed optimizer/gradient/descriptor typed context differs')
    return dict(schema=SCHEMA,family=FAMILY,actual_legacy_optimizer=True,
        actual_AdamWScalars_8port_join=True,disabled_raw_gradient_identity=True,
        original_program_table_verified=True,separate_full_SourceNative_physical_CQ_required=True,
        program_relations=joins,Source_transport_is_independent_numerical_reference=False,
        selected_no_clip_owner_required=True,signed_padding_and_current_raw_gradient_words_NOT_waived=True)
