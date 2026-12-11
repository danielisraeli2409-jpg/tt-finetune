"""Actual Source232 ordinary parallel erf GELU, separate from GELU_new.

Pure typed/source relation. No equations, tensor execution, source rewriting,
profile/model whitelist, new reference, or parent/physical acceptance grant.
"""
from .native_owner_families import fail
from .native_compiled_affine_child_family import _reviewed,PARALLEL_CONTRACT
FAMILY='ORIGINAL_SOURCE232_PARALLEL_ERF_GELU_FUNCTION_CHILD_V1'
PROJECTION=['tt_finetune.runtime.dense_projection','DenseProjectionOwner']
BF16='torch.bfloat16'


def parallel_erf_gelu_relation(layer):
 a=layer['activation'];c=a.get('actual_parallel_erf_GELU_caller')
 if(layer.get('numerical_contract')!=PARALLEL_CONTRACT or a.get('route')!='ordinary_activation_source'
  or a.get('actual_kind')!='gelu'or a.get('ordinary_activation_executed')is not True or not isinstance(c,dict)):
  raise ValueError('Different activation/parallel source cannot inherit ordinary erf GELU')
 b,s,n,h,i=(c[k]for k in('batch_size','actual_sequence_length','tokens','hidden','intermediate'))
 if(any(type(v)is not int or v<=0 for v in(b,s,n,h,i))or b*s!=n or any(v%32 for v in(n,h,i))
  or (b,s,n)!=(layer['batch_size'],layer['actual_sequence_length'],layer['projection_rows'])
  or c.get('projection_roles')!=['mlp_up','mlp_down']or c.get('projection_weight_shapes')!=[[i,h],[h,i]]
  or c.get('projection_owner_classes')!=[PROJECTION,PROJECTION]
  or len(c.get('projection_paths',[]))!=2 or len(set(c['projection_paths']))!=2
  or any(not isinstance(p,str)or not p for p in c['projection_paths'])
  or c.get('source_guard_origin')!='ACTUAL_SELECTED_BF16_PROJECTION_AND_ORDINARY_ERF_ACTIVATION_RUNTIME_GUARDS'):
  raise ValueError('Actual ordinary erf GELU typed caller/complete projection roots changed')
 roots=c['projection_bound_root_dtypes']
 if(len(roots)!=2 or any(set(r)!={'weight','bias','a','b'}or r['weight']!=BF16 or r['a']!=BF16 or r['b']!=BF16
  or r['bias']not in(None,BF16)for r in roots)):
  raise ValueError('Actual erf GELU caller cannot inherit FP32/DoRA/module/other activation precision')
 return dict(batch=b,sequence=s,rows=n,hidden=h,intermediate=i,projection_paths=c['projection_paths'],
  input_output_dtype=BF16,forward='ORIGINAL_F_GELU_APPROXIMATE_NONE',
  backward='ORIGINAL_ATEN_GELU_BACKWARD_APPROXIMATE_NONE',
  source_literals_and_erf_operation_order_unchanged=True,GELU_new_tanh_ReLU_NOT_granted=True)


def verify_parallel_erf_gelu_children(selection,rules,*,current_source_files):
 d=selection.get('actual_generic_dense_dispatch')
 if d is None:return None
 if d.get('schema')!='ACTUAL_GENERIC_DENSE_DISPATCH_COMPOSITION_V1':raise ValueError('Actual selected Dense dispatcher metadata missing')
 rows=[]
 for layer in d['layers']:
  if layer.get('numerical_contract')!=PARALLEL_CONTRACT:continue
  relation=parallel_erf_gelu_relation(layer);a=layer['activation']
  matches=[r for r in rules if r.get('family')==FAMILY and _reviewed(r,current_source_files)
   and r.get('source_literal_composition_only')is True
   and r.get('independent_reference_scope')=='SOURCE232_ACTUAL_PARALLEL_ERF_GELU_FORWARD_AND_ADJOINT'
   and all(a[k]==r.get('actual_function_contract',{}).get(k)for k in('forward','backward'))]
  if not matches:fail('NATIVE_OWNER_CAPABILITY_PENDING','Actual parallel ordinary erf GELU awaits its distinct exercised Source232 function authority')
  rows.append(dict(layer=layer['ordinal'],relation=relation,matched_families=[r['id']for r in matches]))
 return None if not rows else dict(schema='REVIEWED_SOURCE232_PARALLEL_ERF_GELU_CHILDREN_V1',activations=rows,
  full_parallel_parent_norm_attention_projection_optimizer_and_instance_gates_NOT_granted=True,exact_physical_peak='UNKNOWN')
