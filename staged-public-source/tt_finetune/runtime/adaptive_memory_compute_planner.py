"""Experimental common resource/cost decisions for compiled training plans.

Resource rejection applies to an optimization alternative, never to training.
Unmeasured alternatives can be selected for controlled exploration only.
This module does not execute, free, alias, place or synchronize tensors.
"""
from dataclasses import dataclass,asdict
import math

@dataclass(frozen=True)
class Resources:
 capacity_bytes:int
 baseline_peak_bytes:int
 bank_count:int
 reserve_bytes:int
 uncertainty_bytes:int
 largest_free_block_per_bank:int|None=None
 L1_available_per_core:int|None=None
 def __post_init__(self):
  assert self.capacity_bytes>0 and self.bank_count>0
  assert 0<=self.baseline_peak_bytes<=self.capacity_bytes
  assert self.reserve_bytes>=0 and self.uncertainty_bytes>=0

@dataclass(frozen=True)
class Alternative:
 identity:str
 action:str
 source_runtime_geometry_identity:str
 retention_upper_bytes:int
 largest_new_allocation_bytes:int
 L1_extra_per_core:int
 saved_device_envelope_upper_ms:float
 extra_transfer_upper_ms:float|None
 extra_sync_upper_ms:float|None
 exact_value_and_generation_proof:bool
 mutation_and_completion_proof:bool
 kernels_and_arithmetic_unchanged:bool
 measured_full_step_delta_ms:float|None=None
 # Delta is candidate minus baseline; negative is faster. Only a qualified,
 # matching full-step measurement can select a production optimization.
 qualified_measurement:bool=False
 def __post_init__(self):
  assert self.action in ('retain_subgraph','reuse_workspace','place_L1','prefetch')
  assert min(self.retention_upper_bytes,self.largest_new_allocation_bytes,self.L1_extra_per_core)>=0
  assert math.isfinite(self.saved_device_envelope_upper_ms) and self.saved_device_envelope_upper_ms>=0
  if self.measured_full_step_delta_ms is not None:assert math.isfinite(self.measured_full_step_delta_ms)

def choose(resources,alternatives,*,identity,explore=False):
 """Minimize measured latency when qualified; otherwise preserve baseline.

For initial exploration, prioritize a feasible interval's measurable upside.
The upper device envelope is explicitly not a net wall-time prediction.
"""
 ids=[a.identity for a in alternatives];assert len(ids)==len(set(ids))
 rows=[];eligible=[]
 for a in alternatives:
  reasons=[]
  if a.source_runtime_geometry_identity!=identity:reasons.append('SOURCE_RUNTIME_GEOMETRY_MISMATCH')
  if not a.exact_value_and_generation_proof:reasons.append('VALUE_OR_GENERATION_UNPROVEN')
  if not a.mutation_and_completion_proof:reasons.append('OWNERSHIP_OR_COMPLETION_UNPROVEN')
  if not a.kernels_and_arithmetic_unchanged:reasons.append('NUMERICAL_KERNEL_CHANGE_OUTSIDE_INITIAL_SCOPE')
  projected=resources.baseline_peak_bytes+a.retention_upper_bytes+resources.uncertainty_bytes
  if projected+resources.reserve_bytes>resources.capacity_bytes:reasons.append('OPTIMIZATION_DRAM_RESERVE_CONSTRAINT')
  per_bank=math.ceil(a.largest_new_allocation_bytes/resources.bank_count)
  if resources.largest_free_block_per_bank is not None and per_bank>resources.largest_free_block_per_bank:
   reasons.append('OPTIMIZATION_BANK_CONTIGUITY_CONSTRAINT')
  if a.L1_extra_per_core and (resources.L1_available_per_core is None or a.L1_extra_per_core>resources.L1_available_per_core):
   reasons.append('OPTIMIZATION_L1_NOT_PROVEN_OR_INSUFFICIENT')
  proved_cost=a.qualified_measurement and a.measured_full_step_delta_ms is not None
  rows.append(dict(alternative=asdict(a),projected_peak_plus_uncertainty_bytes=projected,
   predicted_largest_allocation_per_bank_bytes=per_bank,rejections=reasons,
   actual_peak_DRAM_bytes='UNKNOWN_UNTIL_CURRENT_CANDIDATE_ALLOCATOR_REPLAY',
   measured_recomputation_removed_ms='UNKNOWN_UNTIL_CURRENT_CANDIDATE_PHASE_TRACE',
   optimistic_device_cost_is_NOT_net_speedup=True))
  if not reasons and (explore or proved_cost and a.measured_full_step_delta_ms<0):eligible.append(a)
 if eligible:
  selected=min(eligible,key=(lambda a:(-a.saved_device_envelope_upper_ms,a.retention_upper_bytes)) if explore
   else (lambda a:a.measured_full_step_delta_ms))
  chosen=selected.identity
 else:chosen='unchanged_baseline'
 return dict(schema='adaptive_memory_compute_decision_v1',objective='MINIMIZE_QUALIFIED_FULL_STEP_LATENCY_SUBJECT_TO_RESOURCES_AND_EXACTNESS',
  identity=identity,resources=asdict(resources),selected=chosen,
  selection_scope='EXPERIMENTAL_EXPLORATION_NOT_DEFAULT' if explore else 'QUALIFIED_MEASUREMENTS_ONLY',
  alternatives=rows,training_admission_rejection=False,baseline_execution_always_preserved=True,
  no_model_name_R_B_S_dispatch=True,no_device_or_lifetime_side_effects=True)
