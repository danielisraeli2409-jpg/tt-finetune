"""Exact Source555/556 RMS, SwiGLU and residual constructor/table joins.

Only original, source-sealed factories and the original SDK device-less
compiler/serializer are called. This is preparation metadata, never a new
numerical owner, DSL interpreter, device launch, or independent reference.
"""
from copy import deepcopy
from contextlib import redirect_stdout,redirect_stderr
from functools import lru_cache
import inspect
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from types import FunctionType

from .native_owner_families import canonical,fail,implementation_descriptor,sha
from .native_source555_projection_family import _normalized_implementation
from .native_used_owner_census import artifact_programs

FAMILY='ORIGINAL_SOURCE555_FIXED_RMS_SWIGLU_RESIDUAL_CHILDREN_V1'
PREFIX='tt_finetune.kernels.'
FW=PREFIX+'tt_lang_rmsnorm_forward'
BW=PREFIX+'tt_lang_rmsnorm_backward'
SW=PREFIX+'tt_lang_swiglu'
ADD=PREFIX+'tt_lang_exact_residual_add'
MODULES=(FW,BW,SW,ADD)
RMS_FLAGS=('epoch_reset','dst_full_sync','reduce_uninit','clear_dest','accurate_reduce','pre_reduce_uninit','zeroacc_all')
_FB={'bf16':'BFloat16','f32':'Float32'}
_RENDER_LOGS={}
SDK_CPP='pjrt_plugin_tt/tt-metal/ttnn/cpp/ttnn/operations/normalization/layernorm/device/kernels/compute/layernorm_compute_utils.h'
SDK_CPP_FILES=(SDK_CPP,str(Path(SDK_CPP).with_name('layernorm.cpp')))


def sdk_cpp_dependencies():
 from .._runtime_bootstrap import bundled_site_packages
 return{name:sha(Path(bundled_site_packages())/name)for name in SDK_CPP_FILES}


def sdk_metadata_dependencies():
 from .._runtime_bootstrap import bundled_site_packages
 from tt_torch import tt_lang as sdk
 expected=(Path(bundled_site_packages())/'tt_torch/tt_lang.py').resolve(strict=True)
 if Path(sdk.__file__).resolve(strict=True)!=expected:raise ValueError('Metadata compiler/serializer is not the selected qualified SDK')
 return{'tt_torch/tt_lang.py':sha(expected)}


def _canonical_sdk_includes(table,dependencies):
 result=deepcopy(table)
 from .._runtime_bootstrap import bundled_site_packages
 qualified=(Path(bundled_site_packages())/SDK_CPP).resolve(strict=True)
 if dependencies!=sdk_cpp_dependencies():raise ValueError('Qualified literal RMS SDK source/helper changed')
 for kernel in result.get('kernels',[]):
  def replace_include(match):
   path=Path(match.group(1))
   if not path.is_absolute()or not str(path).endswith('/ttnn/cpp/ttnn/operations/normalization/layernorm/device/kernels/compute/layernorm_compute_utils.h'):
    raise ValueError('Unknown absolute include in original fixed numerical factory')
   if sha(path)!=dependencies[SDK_CPP]:raise ValueError('Actual RMS include differs from exact qualified SDK bytes')
   return '#include "@qualified_sdk/'+SDK_CPP+'"'
  kernel['cpp_source']=re.sub(r'#include "(/[^"\n]+)"',replace_include,kernel['cpp_source'])
 return result


def _pending(message):fail('NATIVE_OWNER_CAPABILITY_PENDING',message)
def _literal(implementation,function,name):
 rows=[row['value']for row in implementation['closure_literals']if row['function']==function and row['name']==name]
 if len(rows)!=1:raise ValueError('Missing/ambiguous actual factory closure: '+function+':'+name)
 return rows[0]


def _module(record):
 found={row['module']for row in record['implementation']['functions']if row['module']in MODULES}
 if len(found)!=1:raise ValueError('Fixed child must have exactly one actual source module')
 return found.pop()


def source555_child_constructor(record):
 """Recover parameters from the actual complete source closure and ports."""
 module=_module(record);impl=record['implementation'];ports=record['observation']['ports']
 if not ports or any(set(p)-{'shape','dtype','wrapper_identity'}for p in ports):raise ValueError('Unknown actual typed source port field')
 if any(any(type(n)is not int or n<=0 for n in p['shape'])for p in ports):raise ValueError('Invalid actual source child dimensions')
 if module==FW:
  function='build_tt_lang_rmsnorm_forward.<locals>.operation'
  p={name:_literal(impl,function,name)for name in('sequence_length','hidden_size','epsilon','stage')}
  if p['stage']not in('ttnn_fused_final','backward_rstd_expanded_fp32'):
   _pending('RMS forward diagnostic numerical stage is outside original default source contract')
  if type(p['epsilon'])not in(int,float)or not math.isfinite(p['epsilon'])or p['epsilon']<=0:raise ValueError('Actual RMS epsilon changed')
  s,h=p['sequence_length'],p['hidden_size'];out='f32'if p['stage']=='backward_rstd_expanded_fp32'else'bf16'
  seed=out
  expected=[([s,h],'bf16'),([1,h],'bf16'),([32,32],seed),([32,32],'f32'),([s,h],out)]
 elif module==BW:
  function='build_tt_lang_rmsnorm_backward.<locals>.operation'
  h=ports[0]['shape'][-1];s=ports[0]['shape'][0]
  flags={name:_literal(impl,function,name)for name in RMS_FLAGS}
  if flags!={name:False for name in RMS_FLAGS}:_pending('Actual closed RMS numerical experiment flags must all be false')
  p=dict(sequence_length=s,hidden_size=h,stage=_literal(impl,function,'stage'),
   compact_l1=_literal(impl,function,'compact_l1'),
   tensor_power_derivative=_literal(impl,function,'tensor_power_derivative'),
   output_columns=32*_literal(impl,function,'output_column_tiles'),
   output_column_offset=32*_literal(impl,function,'output_column_offset_tiles'),
   numerical_experiment_flags=flags)
  if(p['stage']!='final'or p['compact_l1']is not True or p['tensor_power_derivative']is not True
      or p['output_columns']!=h or p['output_column_offset']!=0):
   _pending('RMS backward requires original compact tensor-power local-final derivative without scatter')
  expected=[([s,h],'bf16'),([s,h],'bf16'),([1,h],'bf16'),([s,h],'f32'),([32,32],'bf16'),([s,h],'bf16')]
 elif module==SW:
  funcs={row['qualname']for row in impl['functions']if row['module']==module}
  backward='build_tt_lang_swiglu_backward.<locals>.swiglu_backward'in funcs
  s,h=ports[0]['shape'];p=dict(tokens=s,intermediate_features=h,backward=backward)
  if backward:
   function='build_tt_lang_swiglu_backward.<locals>.swiglu_backward'
   options={name:_literal(impl,function,name)for name in('math_approx_mode','preserve_fp32_unpack','exact_bf16_multiply')}
   if options!=dict(math_approx_mode=False,preserve_fp32_unpack=True,exact_bf16_multiply=True):
    _pending('SwiGLU backward exact BF16 edges/full FP32 unpack/math mode changed')
   if _literal(impl,function,'stage_id')!=6:_pending('SwiGLU backward is not original final pair derivative')
   p.update(diagnostic_stage='dgate',**options)
   expected=[([s,h],'bf16')]*3+[([2*s,h],'bf16')]
  else:
   function='build_tt_lang_swiglu_forward.<locals>.swiglu_forward'
   if _literal(impl,function,'stage_id')!=5 or _literal(impl,function,'fp32_dest_acc_en')is not False:
    _pending('SwiGLU forward requires original BF16 full_builtin arithmetic')
   p.update(diagnostic_stage='full_builtin',fp32_dest_acc_en=False,packed_gate_up_arena=False)
   expected=[([s,h],'bf16')]*3
 elif module==ADD:
  function='build_tt_lang_exact_residual_add.<locals>._program'
  owner=_literal(impl,function,'owner_aligned')
  if owner is not False:_pending('Residual source caller selects the original distributed schedule')
  s,h=ports[0]['shape'];p=dict(rows=s,columns=h,owner_aligned=owner)
  expected=[([s,h],'bf16')]*3
 else:raise AssertionError('Unreachable fixed family')
 if [(row['shape'],row['dtype'])for row in ports]!=expected:raise ValueError('Actual complete child port shapes/dtypes differ from original source caller')
 roles=['in']*(len(ports)-1)+['out'];attrs=record['observation']['attributes']
 if(record['arg_roles']!=roles or attrs.get('arg_roles')!=','.join(roles)
     or attrs.get('kernel_id')!=record['operation_id']or attrs.get('version_tag')!=record['version_tag']
     or attrs.get('shard_spec','')!=''or set(attrs)-{'kernel_id','version_tag','arg_roles','shard_spec'}):
  raise ValueError('Actual original child identity/roles/sharding changed')
 return module,p


def _factory(module,p):
 if module=='tt_finetune.kernels.tt_lang_bf16_widen':
  from ..kernels.tt_lang_bf16_widen import build_bf16_widen
  return build_bf16_widen(**p)
 if module==FW:
  from ..kernels.tt_lang_rmsnorm_forward import build_tt_lang_rmsnorm_forward
  return build_tt_lang_rmsnorm_forward(**p)
 if module==BW:
  from ..kernels.tt_lang_rmsnorm_backward import build_tt_lang_rmsnorm_backward
  return build_tt_lang_rmsnorm_backward(**{key:value for key,value in p.items()if key!='numerical_experiment_flags'})
 if module==SW:
  from ..kernels.tt_lang_swiglu import build_tt_lang_swiglu_forward,build_tt_lang_swiglu_backward
  return(build_tt_lang_swiglu_backward if p['backward']else build_tt_lang_swiglu_forward)(
   **{key:value for key,value in p.items()if key!='backward'})
 if module==ADD:
  from ..kernels.tt_lang_exact_residual_add import build_tt_lang_exact_residual_add
  return build_tt_lang_exact_residual_add(**p)
 raise ValueError('Unknown source factory')


def _no_client():
 for path in Path('/proc/self/fd').iterdir():
  try:target=str(path.resolve(strict=True))
  except FileNotFoundError:continue
  if'/dev/tenstorrent/'in target:raise RuntimeError('Numerical child metadata must run outside a live device worker')
 xla=sys.modules.get('_XLAC')
 if xla is not None and xla._xla_runtime_is_initialized():raise RuntimeError('Device-less metadata cannot initialize/use an XLA client')


def _cell(value):return(lambda:value).__closure__[0]
def _isolated_function(function,memo=None):
 """Clone exact source functions, replacing only their mutable compile cache."""
 memo={}if memo is None else memo
 if id(function)in memo:return memo[id(function)]
 cells=[]
 for name,cell in zip(function.__code__.co_freevars,function.__closure__ or()):
  value=cell.cell_contents
  if inspect.isfunction(value):value=_isolated_function(value,memo)
  elif name=='cache':
   if not isinstance(value,dict):raise ValueError('Original compile cache changed type')
   value={}
  elif isinstance(value,(list,dict)):value=deepcopy(value)
  cells.append(_cell(value))
 clone=FunctionType(function.__code__,function.__globals__,function.__name__,function.__defaults__,tuple(cells))
 memo[id(function)]=clone;clone.__kwdefaults__=function.__kwdefaults__;clone.__qualname__=function.__qualname__
 clone.__dict__.update(function.__dict__)
 if inspect.isfunction(getattr(function,'__wrapped__',None)):
  clone.__wrapped__=_isolated_function(function.__wrapped__,memo)
 return clone


@lru_cache(maxsize=128)
def _render_original(module,parameters,port_metadata):
 p=json.loads(parameters);ports=json.loads(port_metadata)
 memory={line.split(':',1)[0]:int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines()}
 if memory['MemAvailable']<10*1024**3:raise RuntimeError('HOST resource admission requires10GiB available before metadata compilation')
 _no_client()
 from tt_torch import tt_lang as sdk
 operation=_factory(module,p);entry=operation._tt_lang_operation_entry
 private=sdk.OperationEntry(operation_id=entry.operation_id,version_tag=entry.version_tag,
  arg_roles=entry.arg_roles,impl=_isolated_function(entry.impl))
 cache_before=dict(sdk._RESOLVED_ARTIFACT_CACHE)
 args=sdk._make_deviceless_ttnn_args([row['shape']for row in ports],[row['dtype']for row in ports],['']*len(ports))
 with tempfile.NamedTemporaryFile(mode='w+',prefix='tt-finetune-source555-metadata-',suffix='.log',delete=False)as log:
  try:
   with redirect_stdout(log),redirect_stderr(log):
    compiled=sdk._drive_ttl_compile(private,args)
    result=json.loads(sdk._serialize_compiled_operation(compiled))
  except Exception as error:
   raise RuntimeError('Original SDK metadata preparation failed; detailed log: '+log.name)from error
  finally:
   log.flush();os.fsync(log.fileno())
   _RENDER_LOGS[(module,parameters,port_metadata)]=dict(path=log.name,sha256=sha(log.name))
 if sdk._RESOLVED_ARTIFACT_CACHE!=cache_before:raise RuntimeError('Device-less review mutated the Source resolver cache')
 _no_client()
 return result


def verify_source555_numerical_child(record,rule,*,current_source_files):
 if(rule.get('family')!=FAMILY or rule.get('status')!='ACCEPTED_PARAMETERIZED_SOURCE_OWNER'
     or not rule.get('independent_numerical_evidence')or not rule.get('parameterized_source_proof')
     or rule.get('Source_transport_is_independent_numerical_reference')is not False):
  _pending('Fixed Source555/556 numerical child awaits independent source-family review')
 module,p=source555_child_constructor(record);seals=rule.get('implementation_sources',{})
 if rule.get('sdk_metadata_dependencies')!=sdk_metadata_dependencies():
  _pending('Original qualified SDK metadata compiler/serializer bytes changed')
 if(not seals or any(current_source_files.get(name)!=digest for name,digest in seals.items())
     or any(seals.get(name)!=digest for name,digest in record['implementation']['source_files'].items())):
  _pending('Fixed source generator/SDK/reader/compute/writer dependency changed')
 operation=_factory(module,p);entry=operation._tt_lang_operation_entry
 if entry.operation_id!=record['operation_id']or entry.version_tag!=record['version_tag']:
  raise ValueError('Actual source child constructor and registry identity disagree')
 import tt_finetune
 expected=implementation_descriptor(entry,Path(tt_finetune.__file__).resolve().parent)
 if canonical(_normalized_implementation(record['implementation']))!=canonical(_normalized_implementation(expected)):
  raise ValueError('Actual complete factory closure/semantic knobs changed')
 item=record['artifact']
 if sha(item['path'])!=item['sha256']:raise ValueError('Actual numerical child artifact changed')
 actual=json.loads(Path(item['path']).read_text());ports=record['observation']['ports']
 metadata=actual.pop('operand_metadata',None)
 if metadata is None or metadata.get('shapes')!=[row['shape']for row in ports]or metadata.get('dtypes')!=[row['dtype']for row in ports]:
  raise ValueError('Actual numerical child artifact lacks the same typed Source ports')
 if(set(metadata)!={'shapes','dtypes','layouts','mesh_shape','arg_roles','shard_spec'}
     or len(metadata.get('layouts',[]))!=len(ports)or any(not isinstance(value,str)for value in metadata['layouts'])
     or metadata.get('arg_roles')!=','.join(record['arg_roles'])or metadata.get('mesh_shape')!=[1,1]
     or metadata.get('shard_spec')not in(None,'')):
  raise ValueError('Actual source child operand metadata semantics changed')
 for port,layout in zip(ports,metadata['layouts'],strict=True):
  rows,columns=port['shape']
  exact_layout=('#ttnn.ttnn_layout<(d0, d1) -> (d0, d1), <1x1>, memref<'
   +str((rows+31)//32)+'x'+str((columns+31)//32)+'x!ttcore.tile<32x32, '+port['dtype']
   +'>, #ttnn.buffer_type<dram>>, <interleaved>>')
  if layout not in('',exact_layout):raise ValueError('Actual fixed Source child changed identity/interleaved/DRAM/tile operand layout')
 expected_table=_render_original(module,canonical(p).decode(),canonical([dict(shape=row['shape'],dtype=row['dtype'])for row in ports]).decode())
 dependencies=rule.get('sdk_cpp_dependencies')
 if canonical(_canonical_sdk_includes(actual,dependencies))!=canonical(_canonical_sdk_includes(expected_table,dependencies)):
  raise ValueError('Actual complete factory kernel/CB/config/core/operand tables changed')
 programs=artifact_programs(actual,[dict(shape=row['shape'],dtype=_FB[row['dtype']],memory='DRAM')for row in ports])
 return dict(family=FAMILY,source_module=module,actual_operation_id=record['operation_id'],
  constructor_parameters=p,actual_GenericOp_programs=len(programs),
  metadata_compile_log=deepcopy(_RENDER_LOGS[(module,canonical(p).decode(),canonical([dict(shape=row['shape'],dtype=row['dtype'])for row in ports]).decode())]),
  full_actual_source_factory_tables_and_typed_ports_verified=True,
  original_SDK_device_less_metadata_compile_NOT_numerical_execution_or_independent_reference=True,
  actual_Source_image_fullstate_RNG_ownership_capacity_completion_gates_still_required=True)


def source555_default_owner_selected(owners):
 from .streamed_compiled_replay import CONTRACT,HEAD_RMS_CONTRACT
 return any(row.get('role')=='training_composition'
  and(row.get('module'),row.get('qualname'))in(
   ('tt_finetune.runtime.streamed_training_engine','StreamedTrainingEngine'),
   ('tt_finetune.runtime.streamed_buckets','BucketedStreamedTrainingEngine'))
  and row.get('selector',{}).get('numerical_contract')in(CONTRACT,HEAD_RMS_CONTRACT)for row in owners)


def verify_source555_numerical_children(census,rules,*,current_source_files,owners=None):
 if owners is not None and not source555_default_owner_selected(owners):return None
 chosen=[rule for rule in rules if rule.get('family')==FAMILY];results=[]
 for origin in('used_operations','unused_construction_observations'):
  for record in census.get(origin,()):
   if not any(row['module']in MODULES for row in record['implementation']['functions']):continue
   if not chosen:_pending('Actual Source555/556 numerical child has no reviewed fixed factory family')
   result=verify_source555_numerical_child(record,chosen[0],current_source_files=current_source_files)
   result.update(source_census_classification=origin,zero_Generic_callbacks_are_NOT_an_execution_claim=True)
   results.append(result)
 if not results:return None
 return dict(schema='REVIEWED_SOURCE555_NUMERICAL_CHILD_COMPOSITIONS_V1',operations=results,
  source_native_transport_NOT_independent_reference=True,model_graphSHA_or_RBS_allowlists=False,
  physical_and_full_lifecycle_acceptance_NOT_granted=True)
