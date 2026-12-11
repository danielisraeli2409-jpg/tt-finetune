"""Independently prove every original parallel assignment in the actual address graph."""
import copy
from .validate_native_physical_phi8627 import identity,same,overlap
from .validate_optional_physical_phi9516 import assert_snapshot_coverage as legacy

CONTRACT='ACTUAL_PARALLEL_PHI_BOUNDED_PHYSICAL_CYCLES_V1'
def validate(result):
 proof=result['physical_phi_dependency_schedule'];assert proof['contract']==CONTRACT
 assert proof['prepared_before_launch_no_execution_callbacks']and proof['parallel_source_state_semantics_preserved']
 assert proof['numerical_source_operations_and_RNG_unchanged']and proof['old_all_snapshot_copy_schedule_replaced']
 original=proof['source_transfers'];assert len(original)==result['physical_phi_byte_transfers'];pending=[]
 for row in original:
  assert set(row)=={'destination','source','minimum_epoch'};src,dst=row['source'],row['destination'];identity(src);identity(dst)
  assert all(src[k]==dst[k]for k in ('bytes','page','pages','per_bank'))
  if same(src,dst):continue
  assert not overlap(src,dst),'PARTIAL_SELF_OVERLAP'
  duplicate=False
  for old in pending:
   if overlap(dst,old['destination']):
    assert same(dst,old['destination'])and same(src,old['source']),'CONFLICTING_DESTINATIONS';duplicate=True
  if not duplicate:pending.append(copy.deepcopy(row))
 groups=proof['actual_groups']
 for group in groups:
  assert group and pending
  ready=[i for i,row in enumerate(pending)if not any(i!=j and overlap(row['destination'],other['source'])for j,other in enumerate(pending))]
  assert ready and group==[pending[i]for i in ready],'NOT_ORIGINAL_ACYCLIC_ORDER'
  for i in reversed(ready):pending.pop(i)
 cycles=proof['bounded_cycles'];assert bool(pending)==bool(cycles)
 if pending:
  assert not any(not any(i!=j and overlap(row['destination'],other['source'])for j,other in enumerate(pending))for i,row in enumerate(pending)),'ACYCLIC_ASSIGNMENT_LEFT_UNSCHEDULED'
 nodes_seen=[]
 for cycle in cycles:
  assert set(cycle)=={'nodes','minimum_epoch'};nodes=cycle['nodes'];assert 2<=len(nodes)<=60
  for node in nodes:
   identity(node);assert all(node[k]==nodes[0][k]for k in ('bytes','page','pages','per_bank'))
   assert all(not overlap(node,old)for old in nodes_seen),'OVERLAPPING_CYCLE_NODES';nodes_seen.append(node)
  for i,node in enumerate(nodes):
   expected=dict(destination=node,source=nodes[(i+1)%len(nodes)],minimum_epoch=cycle['minimum_epoch'])
   matches=[j for j,row in enumerate(pending)if row==expected];assert len(matches)==1,'NOT_ORIGINAL_PARALLEL_ASSIGNMENT';pending.pop(matches[0])
 assert not pending,'UNSCHEDULED_SOURCE_ASSIGNMENT'
 assert proof['original_snapshot_free_planner_accepted']==(not cycles)
 assert proof['snapshot_allocator_requests']==0 and result['recurrent_phi_temporary_owners']==0 and result['recurrent_phi_temporary_reserved_bytes']==0
 count=len(groups)+int(bool(cycles));assert result['ordered_phi_transfer_epochs']==count<=8
 pool=result['phi_snapshot_preallocation'];assert not pool['enabled']and pool['actual_reserved_owner_count']==0 and pool['actual_reserved_bytes']==0
 assert pool['used_preallocated_owners']==0 and pool['additional_unplanned_owners']==0
 assert pool['all_preallocated_owners_created_before_workspace_and_trace']and pool['safety_reserve_unchanged']
 transport=proof['bounded_transport'];assert transport['contract']=='BOUNDED_L1_EXACT_PHYSICAL_PERMUTATION_V1'
 assert transport['DRAM_snapshot_bytes']==0 and transport['control_owner_bytes']==32768 and transport['declared_CB_bytes_per_core']==20480
 assert transport['actual_nodes_preserve_original_owners']and transport['descriptor_upload_completed_before_ready']
 assert result['recurrent_phi_temporaries_owned_until_true_terminal_completion']
 return dict(actual_source_transfers=len(original),acyclic_groups=len(groups),bounded_cycles=len(cycles),DRAM_snapshot_bytes=0,all_original_parallel_assignments_proven=True)

def assert_snapshot_coverage(result):
 if result['physical_phi_dependency_schedule']['contract']!=CONTRACT:return legacy(result)
 validate(result);return True
