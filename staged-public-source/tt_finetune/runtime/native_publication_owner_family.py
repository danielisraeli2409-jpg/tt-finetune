"""Fixed reviewed domain for the original raw-word p/m/v publisher.

This is one concrete family handler, not a rule language. Rows and regions are
parameters of the existing original constructor, with no model/R/B/S bound.
The outer reviewed-authority reader verifies independent evidence resources.
"""
import inspect
import json
from pathlib import Path

from .native_owner_families import fail,sha
from .native_used_owner_census import artifact_programs


def verify_publication_owner(record,rule,*,current_source_files):
    family=rule.get('family')
    if (family not in('BF16_PHYSICAL_WORD_PUBLICATION_V1','FP32_PHYSICAL_WORD_PUBLICATION_V1')
            or rule.get('status')!='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
            or not rule.get('independent_numerical_evidence')
            or not rule.get('parameterized_source_proof')
            or rule.get('Source_transport_is_independent_numerical_reference')is not False):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Raw physical publisher lacks its separately reviewed numerical family')
    bf16=family.startswith('BF16')
    if bf16:
        from ..kernels.tt_lang_physical_state_merge import PhysicalStateMergePlan as Plan
        module='tt_finetune.kernels.tt_lang_physical_state_merge';qualname='build_physical_state_merge.<locals>.invoke';dtype='bf16';width=2048
    else:
        from ..kernels.tt_lang_fp32_physical_state_merge import FP32PhysicalStateMergePlan as Plan
        module='tt_finetune.kernels.tt_lang_fp32_physical_state_merge';qualname='build_fp32_physical_state_merge.<locals>.invoke';dtype='f32';width=4096
    expected=rule['implementation_sources']
    if not expected or any(current_source_files.get(name)!=value for name,value in expected.items()):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Raw publisher source/dependency seals changed')
    impl=record['implementation']
    if any(name not in expected or current_source_files.get(name)!=value or expected[name]!=value
           for name,value in impl.get('source_files',{}).items()):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Raw publisher captured an unreviewed implementation helper')
    if not any(row['module']==module and row['qualname']==qualname and row['function_source_sha256']==rule['function_source_sha256']for row in impl['functions']):
        fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual publisher implementation differs')
    relative='kernels/'+module.rsplit('.',1)[1]+'.py'
    if sha(inspect.getsourcefile(Plan))!=expected.get(relative):raise ValueError('Imported publisher constructor differs from the reviewed package')
    plans=[row for row in impl['constructor_plans']if row['type']==module+'.'+Plan.__name__]
    if len(plans)!=1 or set(plans[0]['fields'])!={'rows','regions'}or not plans[0].get('existing_constructor_validation_passed'):
        raise ValueError('Actual publisher omitted its typed rows/region constructor authority')
    metadata=plans[0]['fields'];plan=Plan(metadata['rows'],tuple(tuple(row)for row in metadata['regions']))
    observation=record['observation'];attrs=observation['attributes']
    if attrs['arg_roles']!='in,in,out'or record['arg_roles']!=['in','in','out']:
        raise ValueError('Raw publisher changed operand ownership roles')
    if any(port['shape']!=[plan.rows,32]or port['dtype']!=dtype for port in observation['ports'])or len(observation['ports'])!=3:
        raise ValueError('Raw publisher changed physical type/geometry')
    if observation['ports'][2]['wrapper_identity']in[port['wrapper_identity']for port in observation['ports'][:2]]:
        raise ValueError('Raw publisher destination is the same wrapper as an input')
    item=record['artifact']
    if sha(item['path'])!=item['sha256']:raise ValueError('Actual publisher artifact changed')
    artifact=json.loads(Path(item['path']).read_text())
    ports=[dict(shape=[plan.rows,32],dtype='BFloat16'if bf16 else'Float32',memory='DRAM')]*3
    physical=artifact_programs(artifact,ports)
    if len(physical)!=1:raise ValueError('Raw publisher changed its one-program boundary')
    program=physical[0]['program']
    if len(program['kernels'])!=1 or program['semaphores']or len(program['cbs'])!=1:
        raise ValueError('Raw publisher changed its qualified NoC/CB topology')
    kernel=program['kernels'][0]
    if (kernel['source']!=plan.kernel_source()or kernel['config_type']!='ReaderKernelConfig'or kernel['config']
            or kernel['rt_args']or kernel['source_type']!='SOURCE_CODE'):
        raise ValueError('Raw publisher is not the original arithmetic-free source')
    ct=[dict(arg_type='KernelArgCBBufferIndex',arg=dict(buffer_index=0))]+[
        dict(arg_type='KernelArgTensorAccessorArgs',arg=dict(operand_index=i))for i in range(3)]
    rt=[dict(arg_type='KernelArgBufferAddressOfTensor',arg=dict(operand_index=i))for i in range(3)]
    if kernel['ct_args']!=dict(args=ct)or kernel['common_rt_args']!=dict(args=rt):
        raise ValueError('Raw publisher reordered original/changed/output operands')
    rectangle=dict(core_ranges=[dict(start_coord=dict(x=0,y=0),end_coord=dict(x=10,y=9))])
    if kernel['core_ranges']!=rectangle or program['cbs']!=[dict(total_size=width*2,core_range=rectangle,
            formats=[dict(buffer_index=0,dtype='BFloat16'if bf16 else'Float32',page_size=width)])]:
        raise ValueError('Raw publisher changed its qualified private raw-page resources')
    if not record.get('used_generic_indices'):raise ValueError('Unexecuted Source construction is not an owner observation')
    return dict(family=family,actual_rows=plan.rows,actual_regions=len(plan.regions),
        original_constructor_and_raw_NoC_source_verified=True,geometry_is_not_a_checkpoint_allowlist=True,
        separate_actual_Source_GenericOp_census_and_numerical_payload_continuity_required=True,
        wrapper_distinctness_is_NOT_physical_alias_or_allocator_ownership_proof=True,
        physical_capacity_CQ_lifetime_guards_still_required=True,independent_OriginalTT_FULL_claimed=False)
