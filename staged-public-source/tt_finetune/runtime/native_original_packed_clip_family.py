"""Original packed BF16 clipping: actual layout/order + complete source tables.

Metadata only. Source/native full physical state/RNG/ownership guards remain.
"""
from contextlib import redirect_stdout,redirect_stderr
from copy import deepcopy
from functools import lru_cache
import math
import ast
import json
import os
from pathlib import Path
import tempfile

from .native_owner_families import canonical,fail,identity,sha

MODULE='tt_finetune.kernels.tt_lang_packed_gradient_clip_owner'
PROGRAM='ORIGINAL_SOURCE555_PACKED_BF16_GRADIENT_CLIP_TABLES_V1'
ACTIVE_SCHEMA='REVIEWED_SOURCE555_PACKED_ADAMW_ACTIVE_CLIP_COMPOSITION_V1'
REQUIRED_SOURCES=(
 'runtime/native_original_packed_clip_family.py',
 'kernels/tt_lang_packed_gradient_clip_owner.py','kernels/tt_lang_gradient_l2_norm.py',
 'kernels/tt_lang_grouped_gradient_l2_norm.py','kernels/tt_lang_spilled_gradient_l2_norm.py',
 'kernels/tt_lang_clip_coefficient.py','kernels/tt_lang_gradient_scale.py',
 'kernels/tt_lang_program_composition.py','kernels/optimizer_gradient_arena_planner.py',
 'kernels/tt_lang_adamw.py','kernels/tt_lang_adamw_exact.py',
 'runtime/packed_state.py','runtime/resident_engine.py',
 'kernels/cpp/grouped_gradient_l2_norm_read.cpp','kernels/cpp/grouped_gradient_l2_norm_write.cpp',
 'kernels/cpp/grouped_gradient_l2_norm_compute.cpp','kernels/cpp/gradient_l2_norm_compute.cpp',
 'kernels/cpp/compact_norm_reader_body.cpp','kernels/cpp/clip_coefficient_compute.cpp')


def _pending(message):fail('NATIVE_OWNER_CAPABILITY_PENDING',message)
def _literal(impl,function,name):
    values=[row['value']for row in impl.get('closure_literals',())
            if row['function']==function and row['name']==name]
    if len(values)!=1:raise ValueError('Missing/ambiguous original clip closure '+function+':'+name)
    return values[0]


def packed_clip_context(record,*,owners,source_result,layout,contexts):
    """Derive from real selected geometry and complete named physical regions."""
    from ..kernels.optimizer_gradient_arena_planner import plan_multi_layer_optimizer_gradient_arena
    selected=[owner for owner in owners if(owner.get('role'),owner.get('module'),owner.get('qualname'))==
              ('optimizer','tt_finetune.runtime.resident_engine','PackedUpdateEngine')]
    if len(selected)!=1:_pending('Original packed clipping needs its sole actual packed update owner')
    owner=selected[0];metadata=owner.get('actual_source_packed_update',{})
    maximum=metadata.get('maximum')
    if(metadata.get('schema')!='ACTUAL_SOURCE_ORIGINAL_PACKED_UPDATE_OWNER_V1'
            or metadata.get('source_typed_state_policy','MISSING')is not None
            or metadata.get('scheduled_optimizer_present')is not False
            or metadata.get('clipping_enabled')is not True
            or type(maximum)not in(int,float)or not math.isfinite(maximum)or maximum<=0):
        _pending('Actual original positive packed clipping selection missing')
    clipping=source_result.get('gradient_clipping',{})
    if(clipping.get('max_grad_norm')!=maximum or clipping.get('implementation')!='resident_packed_exact_norm'
            or source_result.get('global_steps',0)<1):
        raise ValueError('Actual Source clipping policy/maximum differs from its live owner')
    if(layout.get('state_dtype')!='torch.bfloat16'
            or metadata.get('state_shape')!=layout.get('physical_optimizer_shape')
            or layout.get('optimizer_metadata',{}).get('format')!='tt_finetune_resident_adamw_v1'):
        raise ValueError('Packed clipping actual BF16 full optimizer layout changed')
    candidates=[]
    for context in contexts:
        if(context.get('schema')!='ACTUAL_SOURCE_DEFAULT_STREAMED_POST_UPDATE_CONTEXT_V1'
                or context.get('origin')!='LIVE_SOURCE_POST_UPDATE_METADATA'
                or context.get('packed_ABI')!='streamed_v2'
                or context.get('selected_engine_chain_replay_wrapper_binding')is not True):continue
        g=context['actual_chain_geometry']
        p=dict(layer_count=g['layers'],sequence_length=g['batch_size']*g['sequence_length'],
            hidden_features=g['hidden_features'],intermediate_features=g['intermediate_features'],
            kv_features=g['kv_features'],physical_rank=g['physical_rank'],
            query_features=g['query_heads']*g['head_dim'])
        plan=plan_multi_layer_optimizer_gradient_arena(tokens=p['sequence_length'],
            **{k:v for k,v in p.items()if k!='sequence_length'})
        if list(plan.physical_shape)!=metadata.get('gradient_shape'):continue
        regions=layout.get('regions',[])
        if len(regions)!=len(plan.slices)or len(regions)!=14*p['layer_count']:
            raise ValueError('Original fourteen-slot clipping region roster incomplete')
        names={};rows=0
        for index,(region,part)in enumerate(zip(regions,plan.slices,strict=True)):
            if(region.get('layer')!=index//14 or part.name!='layer'+str(region['layer'])+'.'+region.get('short_name','')
                    or region.get('physical_shape')!=list(part.logical_shape)
                    or region.get('page_offset')+plan.scratch_pages!=part.page_offset
                    or region.get('page_count')!=part.page_count
                    or not region.get('parameter_name')or region['parameter_name']in names):
                raise ValueError('Original packed clipping region/name/physical shape/page bijection changed')
            names[region['parameter_name']]=index;rows+=region['page_count']*32
        if metadata['state_shape']!=[3*rows,32]:raise ValueError('Clipping regions omit complete p/m/v planes')
        audit=source_result['execution']['resident']['packing_audit']
        order=audit.get('global_norm_parameter_order');scalar=audit.get('global_norm_scalar_order')
        if(not isinstance(order,list)or len(order)!=len(names)or len(set(order))!=len(order)
                or set(order)!=set(names)or scalar!=[names[name]for name in order]):
            raise ValueError('Original framework enumeration/scalar norm order is not the exact named-region bijection')
        p.update(grouped_norms=True,diagnostic_stage='full',multiply_sqrt_contract=True,
            scalar_power_contract=False,bf16_rounding_contract=True,global_norm_order=scalar,
            source_reciprocal_product=False)
        candidates.append((p,plan,dict(maximum=maximum,parameter_order=order,
            global_norm_scalar_order=scalar,regions=len(regions),gradient_prefix_pages=plan.scratch_pages,
            gradient_pages=plan.total_pages-plan.scratch_pages,gradient_shape=list(plan.physical_shape),
            physical_optimizer_shape=metadata['state_shape'])))
    if not candidates:_pending('Original packed clip lacks its actual Streamed geometry/layout caller')
    unique={identity(p):(p,plan,join)for p,plan,join in candidates}
    if len(unique)!=1:raise ValueError('Original packed clipping has ambiguous selected geometry')
    p,plan,join=next(iter(unique.values()))
    # This reviewed branch is Source's original one-over-norm coefficient form.
    # Other materially different forms retain their separate source authorities.
    if maximum!=1.0:_pending('Original coefficient-form family needs its selected source scalar contract')
    ports=record['observation']['ports'];n=len(plan.slices)
    expected=[list(plan.physical_shape),[64,32],[n*32,32],[n*32,32],[96,32],[32,32],list(plan.physical_shape)]
    if([row['shape']for row in ports]!=expected or any(row['dtype']!='bf16'for row in ports)
            or record.get('arg_roles')!=['in']*6+['out']):
        raise ValueError('Original packed clipping seven BF16 operands changed')
    aliases=[row.get('wrapper_identity')for row in ports]
    if any(type(x)is not int or x<0 for x in aliases)or len(set(aliases))!=len(aliases):
        raise ValueError('Original symbolic clipping roots overlap or lack observed identity')
    # Wrapper distinctness is NOT physical alias credit. Existing runtime effects
    # still classify every submitted input MAY_READ_WRITE.
    impl=record['implementation'];fn='build_tt_lang_packed_gradient_clip_owner.<locals>.implementation'
    for key,value in dict(diagnostic_stage='full',native_grouped_norms=True,norm_pages=n,
            norm_operations=[],spill_geometry=None,spill_stages=[],spilled_roles=[],vector_norm_operations=[]).items():
        if _literal(impl,fn,key)!=value:_pending('Selected original grouped clipping branch changed: '+key)
    from ..kernels.tt_lang_gradient_l2_norm import _validated_scalar_order
    order=_validated_scalar_order(tuple(join['global_norm_scalar_order']),n)
    total='build_tt_lang_gradient_l2_norm.<locals>.operation'
    for key,value in dict(compact_scalar_order=None if order is None else list(order),multiply_sqrt_contract=True,
            scalar_power_contract=False,bf16_rounding_contract=True).items():
        if _literal(impl,total,key)!=value:raise ValueError('Actual compact norm order/arithmetic contract changed: '+key)
    if _literal(impl,'build_tt_lang_clip_coefficient.<locals>.operation','source_reciprocal_product')is not False:
        _pending('Distinct coefficient reciprocal product requires its separate source relation')
    return p,join


def _lexical_definitions(scope,name):
    """Look through control statements, never another lexical function/class."""
    result=[]
    def visit(node):
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
            if node.name==name:result.append(node)
            return
        for child in ast.iter_child_nodes(node):visit(child)
    for statement in scope.body:visit(statement)
    return result


def _source_functions(record,rule):
    """Check actual source-function bodies and this fixed composition's roster.

    The captured grouped child list is explicitly unrepresented metadata; its
    numerical contents are proved by FULL re-rendered child tables, not its type.
    No global SDK namespace/implementation reader guard is changed here.
    """
    import hashlib
    import tt_finetune
    package=Path(tt_finetune.__file__).resolve().parent
    if record['implementation'].get('constructor_plans')!=[]:
        _pending('Original fixed clipping closure has a different constructor metadata contract')
    required={
        (MODULE,'build_tt_lang_packed_gradient_clip_owner.<locals>.'+name)
        for name in('_probe','implementation','operation')}
    for module,program in(('tt_lang_gradient_l2_norm','norm_program'),
                         ('tt_lang_gradient_scale','scale_program'),
                         ('tt_lang_clip_coefficient','coefficient_program')):
        required.update(('tt_finetune.kernels.'+module,'build_'+module+'.<locals>.'+name)
                        for name in(program,'operation'))
    seen=set();wrappers=[]
    for row in record['implementation']['functions']:
        key=row['module'],row['qualname']
        if key not in required:raise ValueError('Unexpected original clipping source function')
        if row['source']=='@qualified_sdk/ttl/ttl_api.py':
            wrappers.append(row)
            if row['function_source_sha256']not in rule.get('qualified_TTL_wrapper_function_source_sha256',[]):
                _pending('Original qualified TTL wrapper source-body seal changed')
            continue
        if key in seen:raise ValueError('Original clipping source function duplicated')
        seen.add(key);path=package/row['source'];text=path.read_text()
        candidates=[ast.parse(text)]
        for name in row['qualname'].split('.'):
            if name=='<locals>':continue
            candidates=[child for scope in candidates for child in _lexical_definitions(scope,name)]
            if not candidates:raise ValueError('Original clipping function path changed')
        bodies=[]
        for node in candidates:
            begin=min([node.lineno]+[decorator.lineno for decorator in node.decorator_list])
            source=''.join(text.splitlines(True)[begin-1:node.end_lineno])
            if hashlib.sha256(source.encode()).hexdigest()==row['function_source_sha256']:
                bodies.append(node)
        if len(bodies)!=1:
            raise ValueError('Actual source clipping function body changed or is ambiguous')
    if seen!=required or len(wrappers)!=4:raise ValueError('Original clipping source/TTL wrapper roster incomplete')
    probes={qual for _,qual in required if qual.endswith(('._probe','.norm_program','.scale_program','.coefficient_program'))}
    operations={qual for _,qual in required if qual.endswith('.operation')}
    for row in record['implementation']['unrepresented_closure']:
        if row['name']=='cache'and row['type']=='builtins.dict'and row['function']in probes:continue
        if(row['name']=='external_callable_source'and row['function']in operations
                and any(row['type']==module+'.'+qual for module,qual in required if qual==row['function'])):continue
        if(row['function']=='build_tt_lang_packed_gradient_clip_owner.<locals>.implementation'
                and row['name']=='grouped_norm'and row['type']=='builtins.list'):continue
        raise ValueError('Unrepresented original clipping numerical closure')


@lru_cache(maxsize=16)
def _render(parameters,typed_ports):
    from .._runtime_bootstrap import bundled_site_packages
    from .native_source555_children_family import _no_client
    from ..kernels.tt_lang_packed_gradient_clip_owner import build_tt_lang_packed_gradient_clip_owner
    from tt_torch import tt_lang as sdk
    _no_client();p=json.loads(parameters);p['global_norm_order']=tuple(p['global_norm_order'])
    operation=build_tt_lang_packed_gradient_clip_owner(**p);entry=operation._tt_lang_operation_entry
    ports=json.loads(typed_ports)
    args=sdk._make_deviceless_ttnn_args([row['shape']for row in ports],[row['dtype']for row in ports],['']*len(ports))
    before=dict(sdk._RESOLVED_ARTIFACT_CACHE)
    previous=os.environ.pop('TT_FINETUNE_SERIALIZED_PROGRAM_CACHE_DIR',None)
    with tempfile.NamedTemporaryFile(mode='w+',prefix='tt-finetune-packed-clip-metadata-',suffix='.log',delete=False)as log:
        try:
            with redirect_stdout(log),redirect_stderr(log):
                compiled=sdk._drive_ttl_compile(entry,args)
                artifact=json.loads(sdk._serialize_compiled_operation(compiled))
        finally:
            if previous is not None:os.environ['TT_FINETUNE_SERIALIZED_PROGRAM_CACHE_DIR']=previous
            log.flush();os.fsync(log.fileno())
    if sdk._RESOLVED_ARTIFACT_CACHE!=before:raise RuntimeError('Metadata compilation changed original SDK resolver artifacts')
    _no_client()
    return dict(operation_id=entry.operation_id,version_tag=entry.version_tag,artifact=artifact,
                metadata_compile_log=dict(path=log.name,sha256=sha(log.name)))


def verify_packed_clip_program(record,rule,*,current_source_files,owners,source_result,layout,contexts):
    if(rule.get('family')!=PROGRAM or rule.get('status')!='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
            or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
            or rule.get('Source_transport_is_independent_numerical_reference')is not False
            or rule.get('selected_source_continuity_verified')is not True):
        _pending('Original active packed clipping needs independently reviewed selected source continuity')
    seals=rule.get('implementation_sources',{})
    if not set(REQUIRED_SOURCES)<=set(seals)or any(current_source_files.get(k)!=v for k,v in seals.items()):
        _pending('Original packed clipping/helper/CPP source changed')
    if any(seals.get(k)!=v for k,v in record['implementation']['source_files'].items()):
        _pending('Captured clipping implementation has an unreviewed dependency')
    from .native_source555_children_family import sdk_metadata_dependencies
    if rule.get('sdk_metadata_dependencies')!=sdk_metadata_dependencies():_pending('Qualified clipping SDK serializer/compiler changed')
    p,join=packed_clip_context(record,owners=owners,source_result=source_result,layout=layout,contexts=contexts)
    _source_functions(record,rule)
    rebuilt=_render(canonical(p).decode(),canonical([dict(shape=x['shape'],dtype=x['dtype'])for x in record['observation']['ports']]).decode())
    if record['operation_id']!=rebuilt['operation_id']or record['version_tag']!=rebuilt['version_tag']:
        raise ValueError('Actual clipping identity differs from source-verified constructor')
    item=record['artifact']
    if sha(item['path'])!=item['sha256']:raise ValueError('Actual packed clipping artifact changed')
    artifact=json.loads(Path(item['path']).read_text());operand=artifact.pop('operand_metadata',None)
    if(not isinstance(operand,dict)or operand['shapes']!=[x['shape']for x in record['observation']['ports']]
            or operand['dtypes']!=[x['dtype']for x in record['observation']['ports']]):
        raise ValueError('Actual clipping operand metadata differs from full typed caller')
    if(set(operand)!={'shapes','dtypes','layouts','mesh_shape','arg_roles','shard_spec'}
            or operand.get('mesh_shape')!=[1,1]or operand.get('arg_roles')!=','.join(record['arg_roles'])
            or operand.get('shard_spec')not in(None,'')or len(operand.get('layouts',[]))!=len(record['arg_roles'])):
        raise ValueError('Original clipping mesh/roles/sharding metadata changed')
    for port,rendered in zip(record['observation']['ports'],operand['layouts'],strict=True):
        rows,columns=port['shape']
        layout_text=('#ttnn.ttnn_layout<(d0, d1) -> (d0, d1), <1x1>, memref<'
            +str((rows+31)//32)+'x'+str((columns+31)//32)+'x!ttcore.tile<32x32, bf16>, #ttnn.buffer_type<dram>>, <interleaved>>')
        if rendered not in('',layout_text):raise ValueError('Original clipping tiled/interleaved/DRAM port changed')
    if canonical(artifact)!=canonical(rebuilt['artifact']):
        raise ValueError('Actual full clipping CPP/CB/core/config/operand/program order tables changed')
    attrs=record['observation']['attributes']
    if(attrs.get('kernel_id')!=record['operation_id']or attrs.get('version_tag')!=record['version_tag']
            or attrs.get('arg_roles')!=','.join(record['arg_roles'])or attrs.get('shard_spec','')!=''):
        raise ValueError('Actual original clipping identity/roles/sharding changed')
    if not record.get('used_generic_indices'):raise ValueError('Unexecuted clipping construction is not authority')
    return dict(family=PROGRAM,operation_id=record['operation_id'],observation_identity=identity(record['observation']),
        artifact_sha256=item['sha256'],actual_parent_layout_and_parameter_norm_order=join,
        constructor=p,all_original_clipping_program_tables_verified=True,
        full_actual_source_factory_tables_and_typed_ports_verified=True,
        independent_full_SourceNative_physical_CQ_RNG_lifecycle_checks_still_required=True,
        wrapper_identity_IS_NOT_physical_alias_proof=True,metadata_compile_log=rebuilt['metadata_compile_log'])


def verify_active_original_packed_optimizer_composition(owners,rules,*,layout,source_result,census,reviewed_custom,current_source_files):
    """Compose original AdamW arithmetic with separately qualified active clip.

    The old RAW_IDENTITY schema is never returned for positive clipping.
    """
    from . import native_legacy_packed_optimizer_family as adamw
    selected=[owner for owner in owners if(owner.get('role'),owner.get('module'),owner.get('qualname'))==
        ('optimizer','tt_finetune.runtime.resident_engine','PackedUpdateEngine')]
    if len(selected)!=1:raise ValueError('Active original packed optimizer duplicated/absent')
    owner=selected[0];meta=owner.get('actual_source_packed_update',{})
    matching=[rule for rule in rules if rule.get('family')==adamw.FAMILY and rule.get('selector')==owner.get('selector')]
    if len(matching)!=1:_pending('Original eight-port AdamW arithmetic authority absent')
    rule=matching[0];adamw._rule(rule,adamw.FAMILY,current_source_files)
    if rule.get('legacy_optimizer_source_scope')!=adamw.legacy_optimizer_source_scope():
        _pending('Original AdamW/scalar selected arithmetic source changed')
    if(owner.get('selector')!={'source_typed_state_policy':None}
            or meta.get('schema')!='ACTUAL_SOURCE_ORIGINAL_PACKED_UPDATE_OWNER_V1'
            or meta.get('clipping_enabled')is not True or meta.get('maximum')!=1.0
            or meta.get('source_typed_state_policy','MISSING')is not None
            or source_result.get('torch_fx_fusion')is not False
            or source_result.get('optimizer_tile_packed')is not True):
        _pending('Actual original active clip/AdamW source policy differs')
    for key in('scheduled_optimizer_present','debug_split','debug_zero','debug_seeded_state','debug_host_fence'):
        if meta.get(key)is not False:_pending('Actual original AdamW branch/debug mode differs: '+key)
    if(meta.get('distinct_output_wrappers')is not True or meta.get('state_dtype')!='torch.bfloat16'
            or meta.get('state_shape')!=layout.get('physical_optimizer_shape')
            or layout.get('state_dtype')!='torch.bfloat16'
            or layout.get('optimizer_metadata',{}).get('format')!='tt_finetune_resident_adamw_v1'):
        raise ValueError('Original active AdamW full state ABI/output lifetime changed')
    actual_keys={(row['operation_id'],identity(row['observation']),row['artifact']['sha256'])
                 for row in census.get('used_operations',())}
    clips=[];updates=[]
    for record in reviewed_custom:
        key=(record['operation_id'],record.get('observation_identity'),record.get('artifact_sha256'))
        if key not in actual_keys:raise ValueError('Active optimizer joined a different actual Source operation')
        for relation in record['families']:
            if relation.get('family')==PROGRAM:clips.append(relation)
            elif relation.get('family')==adamw.PROGRAM:updates.append(relation)
    if not clips or not updates:_pending('Active packed clip and original AdamW full program tables must both be reviewed')
    for clip in clips:
        join=clip.get('actual_parent_layout_and_parameter_norm_order',{})
        if(clip.get('all_original_clipping_program_tables_verified')is not True
                or join.get('maximum')!=meta['maximum']or join.get('gradient_shape')!=meta['gradient_shape']
                or join.get('physical_optimizer_shape')!=meta['state_shape']):
            raise ValueError('Actual active clipping does not feed the selected packed state geometry')
    descriptor=meta['descriptor']
    for update in updates:
        if(update.get('original_program_table_verified')is not True
                or update['rows']*3!=meta['state_shape'][0]or update['rows']!=descriptor['rows']
                or update['gradient_prefix_pages']!=descriptor['gradient_prefix_pages']
                or update['gradient_pages']!=descriptor['gradient_pages']
                or update['granularity']!=descriptor['granularity']
                or update['compact_templates']!=meta['compact_templates']
                or meta['gradient_shape']!=[(update['gradient_prefix_pages']+update['gradient_pages'])*32,32]):
            raise ValueError('Actual original active clip/AdamW descriptor ownership join changed')
    return dict(schema=ACTIVE_SCHEMA,actual_legacy_optimizer=True,actual_AdamWScalars_8port_join=True,
        active_original_packed_clipping=True,maximum=meta['maximum'],disabled_raw_gradient_identity=False,
        original_program_table_verified=True,clip_program_relations=clips,program_relations=updates,
        source_exact_clip_then_original_AdamW_tail=True,separate_full_SourceNative_physical_CQ_required=True,
        Source_transport_is_independent_numerical_reference=False,
        signed_padding_and_current_raw_gradient_words_NOT_waived=True)


def require_active_original_parent_clip(legacy_optimizer,source_result):
    """Parent consumes the active child's distinct scope, never raw identity."""
    item=legacy_optimizer
    if(not isinstance(item,dict)or item.get('schema')!=ACTIVE_SCHEMA
            or item.get('actual_legacy_optimizer')is not True
            or item.get('actual_AdamWScalars_8port_join')is not True
            or item.get('active_original_packed_clipping')is not True
            or item.get('disabled_raw_gradient_identity')is not False
            or item.get('source_exact_clip_then_original_AdamW_tail')is not True
            or item.get('original_program_table_verified')is not True
            or item.get('separate_full_SourceNative_physical_CQ_required')is not True
            or not item.get('clip_program_relations')or not item.get('program_relations')):
        _pending('Default active packed clipping lacks its distinct reviewed composition')
    clip=source_result.get('gradient_clipping',{})
    if(clip.get('implementation')!='resident_packed_exact_norm'or clip.get('max_grad_norm')!=item['maximum']):
        raise ValueError('Default source active clipping policy differs from actual reviewed owner')
    return True
