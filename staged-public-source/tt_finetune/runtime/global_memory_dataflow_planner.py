"""Global lifetime/cost planning for the isolated recurrent execution backend.

Extends the existing adaptive memory/compute model. A choice changes a proven
value handoff, never arithmetic, runtime completion semantics or training
admission. DRAM retention, future L1 placement and recomputation share one cost
objective. Physical allocation replay still decides whether a candidate fits.
"""
from dataclasses import dataclass,asdict
import math
from graphlib import TopologicalSorter
from .adaptive_memory_compute_planner import Resources


@dataclass(frozen=True)
class ReplayOperation:
    name: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    device_work_ms: float
    movement_ms: float
    additional_sync_ms: float = 0.0

    @property
    def duration_ms(self):
        return max(self.device_work_ms, self.movement_ms) + self.additional_sync_ms


class ReplayGraph:
    """Compute the producers reachable from backward operands after a retention cut."""

    def __init__(self, operations, *, external_values, backward_reads):
        self.operations = {op.name: op for op in operations}
        self.external = frozenset(external_values)
        self.backward_reads = tuple(backward_reads)
        self.producer = {}
        for operation in operations:
            for name in operation.outputs:
                if name in self.external or name in self.producer:
                    raise ValueError(f"Ambiguous source for replay tensor {name}")
                self.producer[name] = operation.name
        for name in self.backward_reads:
            if name not in self.external and name not in self.producer:
                raise ValueError(f"Unknown backward operand {name}")
        dependencies = {
            op.name: {self.producer[name] for name in op.inputs if name not in self.external}
            for op in operations
        }
        self.order = tuple(TopologicalSorter(dependencies).static_order())

    def needed(self, held_values):
        held_values = frozenset(held_values)
        if not held_values <= self.producer.keys():
            raise ValueError("Retention cut includes an unknown replay value")
        live = list(self.backward_reads)
        visited = set(self.external) | held_values
        operations = set()
        while live:
            value = live.pop()
            if value in visited:
                continue
            visited.add(value)
            producer = self.producer[value]
            if producer not in operations:
                operations.add(producer)
                live.extend(self.operations[producer].inputs)
        return tuple(self.operations[name] for name in self.order if name in operations)

@dataclass(frozen=True)
class Hold:
    # Only an independently proved backing/generation identity permits reuse.
    ownership_generation:str
    bytes:int
    first_event:int
    last_event_exclusive:int
    largest_allocation_bytes:int
    L1_per_core:int=0
    def __post_init__(self):
        assert self.ownership_generation and self.bytes>=0
        assert 0<=self.first_event<self.last_event_exclusive
        assert 0<=self.largest_allocation_bytes<=self.bytes and self.L1_per_core>=0

@dataclass(frozen=True)
class Choice:
    region:str
    identity:str
    binding_identity:str
    holds:tuple[Hold,...]
    replay_ms:float
    retained_read_write_ms:float
    extra_sync_ms:float
    cost_is_measured:bool
    exact_value_generation_and_completion_proved:bool
    # All cost terms are nonoverlapping elapsed costs under the same source,
    # geometry and device contract. Unknown costs cannot select a new default.
    def __post_init__(self):
        assert self.region and self.identity and self.binding_identity
        assert all(math.isfinite(v)and v>=0 for v in (self.replay_ms,self.retained_read_write_ms,self.extra_sync_ms))
    @property
    def cost_ms(self):
        return self.replay_ms+self.retained_read_write_ms+self.extra_sync_ms

def occupancy(choices,baseline_events):
    """One physical generation counted once; union its actual hold intervals.

    No optimistic aliases are inferred from equal shapes or values. Baseline
    bytes are live/committed cost excluding unused owned-arena capacity, not a
    second copy of the arena reservation. Real placement may cost more.
    """
    assert baseline_events and all(type(t)is int and t>=0 and n>=0 for t,n in baseline_events)
    assert tuple(sorted(baseline_events))==tuple(baseline_events)
    groups={}
    for choice in choices:
        for h in choice.holds:
            prior=groups.get(h.ownership_generation)
            assert prior is None or (prior[0].bytes,prior[0].largest_allocation_bytes,prior[0].L1_per_core)==(h.bytes,h.largest_allocation_bytes,h.L1_per_core),'INCONSISTENT_SAME_GENERATION_STORAGE'
            groups.setdefault(h.ownership_generation,[]).append(h)
    deltas={}
    for rows in groups.values():
        merged=[]
        for h in sorted(rows,key=lambda h:h.first_event):
            if merged and h.first_event<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],h.last_event_exclusive)
            else:merged.append([h.first_event,h.last_event_exclusive])
        for start,end in merged:
            for event,sign in ((start,1),(end,-1)):
                d=deltas.setdefault(event,[0,0]);d[0]+=sign*rows[0].bytes;d[1]+=sign*rows[0].L1_per_core
    times=sorted({t for t,_ in baseline_events}|set(deltas))
    curve=[];base=0;j=0;held=0;l1=0
    for event in times:
        while j<len(baseline_events)and baseline_events[j][0]<=event:
            base=baseline_events[j][1];j+=1
        change=deltas.get(event,(0,0));held+=change[0];l1+=change[1]
        curve.append(dict(event=event,baseline_bytes=base,retention_bytes=held,
            projected_bytes=base+held,L1_extra_per_core=l1))
    return dict(curve=curve,projected_peak_bytes=max(x['projected_bytes']for x in curve),
        L1_peak_extra_per_core=max(x['L1_extra_per_core']for x in curve),
        largest_new_allocation_bytes=max((h.largest_allocation_bytes for c in choices for h in c.holds),default=0),
        unique_retained_generations=len(groups),
        physical_placement_and_fragmentation='ACTUAL_ALLOCATOR_REPLAY_REQUIRED;NOT_A_CAPACITY_PROOF')

def feasible(resources,report,*,placement_reserve_bytes=0):
    assert type(placement_reserve_bytes)is int and placement_reserve_bytes>=0
    reasons=[]
    if report['projected_peak_bytes']+resources.reserve_bytes+resources.uncertainty_bytes>resources.capacity_bytes:
        reasons.append('OPTIONAL_STRATEGY_MEMORY_RESERVE')
    if report['projected_peak_bytes']+resources.reserve_bytes+resources.uncertainty_bytes+placement_reserve_bytes>resources.capacity_bytes:
        if placement_reserve_bytes:reasons.append('OPTIONAL_STRATEGY_FUTURE_CONTIGUOUS_PLACEMENT_RESERVE')
    largest=math.ceil(report['largest_new_allocation_bytes']/resources.bank_count)
    if resources.largest_free_block_per_bank is not None and largest>resources.largest_free_block_per_bank:
        reasons.append('OPTIONAL_STRATEGY_BANK_CONTIGUITY')
    l1=report['L1_peak_extra_per_core']
    if l1 and (resources.L1_available_per_core is None or l1>resources.L1_available_per_core):
        reasons.append('OPTIONAL_STRATEGY_L1_CONSTRAINT')
    return reasons

def plan(resources,choices,*,binding_identity,baseline_events,beam_width=128,
         placement_reserve_bytes=0,allow_estimated_costs=False):
    """Price whole schedules, then choose a safe exploration candidate.

    Bounded beam search, not a claimed global optimum. The unchanged baseline
    is always retained. A feasible all-retained schedule competes on latency;
    it is not chosen merely because memory permits it. Retention can lose.
    """
    assert isinstance(resources,Resources)and beam_width>0
    regions={};rejected=[]
    for c in choices:
        reasons=[]
        if c.binding_identity!=binding_identity:reasons.append('SOURCE_RUNTIME_GEOMETRY_MISMATCH')
        if not c.exact_value_generation_and_completion_proved:reasons.append('VALUE_GENERATION_OR_COMPLETION_UNPROVEN')
        if not c.cost_is_measured and not allow_estimated_costs:reasons.append('UNCALIBRATED_COST')
        if reasons:rejected.append(dict(region=c.region,choice=c.identity,reasons=reasons));continue
        regions.setdefault(c.region,[]).append(c)
    assert regions
    assert all(any(not c.holds for c in cs)for cs in regions.values()),'EVERY_REGION_REQUIRES_UNCHANGED_RECOMPUTATION_OPTION'
    all_holds=[(c.region,h)for cs in regions.values()for c in cs for h in c.holds]
    owners={}
    for region,h in all_holds:owners.setdefault(h.ownership_generation,set()).add(region)
    # Decoder forward holds all overlap before the reverse pass. With a
    # constant conservative baseline and disjoint region ownership, cost and
    # the common-peak bytes form an exact knapsack Pareto frontier. A generic
    # beam can otherwise greedily overfill memory with early full retention.
    common_peak=(bool(all_holds)and len({n for _,n in baseline_events})==1
        and max(h.first_event for _,h in all_holds)<min(h.last_event_exclusive for _,h in all_holds)
        and all(len(v)==1 for v in owners.values())
        and all(h.L1_per_core==h.largest_allocation_bytes==0 for _,h in all_holds))
    beam_used=False;largest_frontier=0
    states=[(0.,())]
    for region,options in regions.items():
        candidates=[]
        for cost,selected in states:
            for c in options:
                row=selected+(c,);report=occupancy(row,baseline_events)
                if feasible(resources,report,placement_reserve_bytes=placement_reserve_bytes):continue
                candidates.append((cost+c.cost_ms,row,report))
        # If even the conservative baseline model exceeds the optional-policy
        # reserve, preserve training instead of rejecting its geometry.
        if not candidates:
            return dict(status='KEEP_UNCHANGED_BASELINE;NO_OPTIONAL_PLAN_PROVED_SAFE',selected='unchanged_baseline',
                training_admission_rejection=False,rejected=rejected,production_default_changed=False)
        # Retain time/memory tradeoffs. Lifetime curve, not only peak, is the
        # dominance key so differently timed values cannot erase one another.
        unique={}
        for cost,row,report in candidates:
            key=(report['projected_peak_bytes'],)if common_peak else tuple((x['event'],x['retention_bytes'],x['L1_extra_per_core'])for x in report['curve'])
            old=unique.get(key)
            if old is None or cost<old[0]:unique[key]=(cost,row,report)
        if common_peak:
            pareto=[];best=float('inf')
            for value in sorted(unique.values(),key=lambda x:(x[2]['projected_peak_bytes'],x[0])):
                if value[0]<best:pareto.append(value);best=value[0]
            largest_frontier=max(largest_frontier,len(pareto))
            if len(pareto)<=4096:
                states=[(cost,row)for cost,row,_ in pareto]
                continue
        beam_used=True
        ranked=sorted(unique.values(),key=lambda x:(x[0],x[2]['projected_peak_bytes']))
        states=[(cost,row)for cost,row,_ in ranked[:beam_width]]
        # Preserve the minimum-memory state to avoid beam starvation at later
        # regions even when all early high-benefit choices consume the budget.
        lowest=min(unique.values(),key=lambda x:(x[2]['projected_peak_bytes'],x[0]))
        if lowest[:2]not in states:states.append(lowest[:2])
    cost,selected=min(states,key=lambda x:x[0]);memory=occupancy(selected,baseline_events)
    baseline=[min((c for c in cs if not c.holds),key=lambda c:c.cost_ms)for cs in regions.values()]
    return dict(schema='global_memory_dataflow_plan_v2',
        status=('ESTIMATED_COST_OPTIONAL_PLAN;PHYSICAL_CHECK_REQUIRED' if allow_estimated_costs
                else 'MEASURED_COST_OPTIONAL_PLAN;FULL_STEP_SELECTION_AND_ALLOCATION_REPLAY_REQUIRED'),
        objective='MINIMIZE_COMPLETE_STEP_LATENCY_WITH_RESOURCE_AND_EXACT_VALUE_CONSTRAINTS',
        binding_identity=binding_identity,resources=asdict(resources),selected=[asdict(c)for c in selected],
        baseline_priced_region_ms=sum(c.cost_ms for c in baseline),selected_priced_region_ms=cost,
        predicted_saved_region_ms=sum(c.cost_ms for c in baseline)-cost,memory=memory,
        rejected=rejected,search='EXACT_COST_MEMORY_PARETO_FOR_PROVED_COMMON_PEAK'if common_peak and not beam_used else'BOUNDED_BEAM;NOT_PROVEN_GLOBAL_OPTIMUM',
        common_peak_conditions_proved=common_peak,largest_pareto_frontier=largest_frontier,beam_width=beam_width,
        placement_reserve_bytes=placement_reserve_bytes,
        placement_reserve_is_uncertainty_insurance_not_claimed_simultaneous_live_tensor_bytes=True,
        training_admission_rejection=False,production_default_changed=False,
        no_new_DEVICE_or_HOST_instructions_from_planner=True,
        actual_net_full_step_gain='UNKNOWN_UNTIL_MATCHED_WHOLE_STEP_MEASUREMENT')

def select_full_step(measurements,*,binding_identity,production=False):
    """Automatically pick fastest physically proved matched whole-step plan.

    Exploratory bounded-state checks never promote a production default. Final
    independent numerics/physical qualification remains a separate gate.
    """
    eligible=[];rejected=[]
    for m in measurements:
        reasons=[]
        if m['binding_identity']!=binding_identity:reasons.append('SOURCE_RUNTIME_GEOMETRY_MISMATCH')
        for key in ('actual_allocation_and_ownership_pass','autonomous_execution_pass','bounded_numerical_sanity_pass'):
            if m.get(key)is not True:reasons.append(key)
        if production and m.get('final_independent_qualification_pass')is not True:reasons.append('FINAL_INDEPENDENT_QUALIFICATION_PENDING')
        value=m.get('full_step_ms')
        if not isinstance(value,(int,float))or not math.isfinite(value)or value<=0:reasons.append('INVALID_COMPLETE_STEP_TIMING')
        if reasons:rejected.append(dict(identity=m['identity'],reasons=reasons))
        else:eligible.append(m)
    return dict(selected=min(eligible,key=lambda m:m['full_step_ms'])if eligible else None,rejected=rejected,
        scope='QUALIFIED_PRODUCTION_SELECTION'if production else 'EXPERIMENTAL_MEASURED_SELECTION;NOT_DEFAULT_ACCEPTANCE',
        training_admission_rejection=False)
