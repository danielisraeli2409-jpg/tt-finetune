"""Bind all compatible retained choices to the real Native preparation ledger."""
from collections import Counter, defaultdict

from tt_finetune.runtime.global_memory_dataflow_planner import Choice, Hold, Resources, plan

from .optimization import checked_reference, read
from .modular_phase_resource_geometry_001 import device_bytes
from .structural import module_documents
from .original_optimizer_loader import original_module


def calibration_selection(program, component):
    """Pick a callable witness for each compatible compiled allocation shape."""
    seed = "recompute"
    bodies = list(component["pairs"])
    ordered = [sorted(component["pairs"][block], key=lambda row:row["producer_event"])
               for block in bodies]
    modules = {row["image"]["binary_id"]: (row["image"]["sha256"], row["metadata"]["sha256"])
               for row in program["modules"]}
    groups = defaultdict(list)
    for number, rows in enumerate(zip(*ordered, strict=True)):
        scope = tuple(modules[program["blocks"][block][row["consumer_event"]]["binary_id"]]
                      for block, row in zip(bodies, rows, strict=True))
        groups[scope].append(number)
    names = sorted(component["options"], key=lambda name: component["measured_costs"][name])
    if not groups or any(len(owners) <= len(names) for owners in groups.values()):
        return None
    selection = {number: seed for owners in groups.values() for number in owners}
    for owners in groups.values():
        selection.update(zip(owners[:len(names)], names, strict=True))
    return selection


def _recorded_workspace_replay(observed, approval, banks):
    """Check the actual allocation, retirement and alias trace against the sealed offsets."""
    from .interval_workspace import verify_actual_fixed_workspace
    from .segmented_workspace import verify_segmented_plan

    workspace = observed["physical_workspace"]
    if (approval["contract"] != "INTERLEAVED_RECORDING_PLACEMENT_V1"
            or approval["domains"]["dram"]["banks"] != banks
            or approval["segments"] != workspace["physical_segments_base_and_per_bank_bytes"]
            or approval["receipts"] != workspace["allocation_receipts"]):
        raise ValueError("Calibration workspace differs from approved recording")
    offsets = approval["workspace"]
    proof = verify_segmented_plan(workspace, offsets)
    actual = verify_actual_fixed_workspace(observed, offsets)
    peak = proof["peak_per_bank"] * banks
    if (proof != approval["workspace_proof"] or proof["requests"] != workspace["SDK_allocations_routed"]
            or peak != actual["peak_live_routed_bytes_NOT_total_device_peak"]
            or peak != workspace["peak_live_routed_workspace_bytes_NOT_total_device_peak"]
            or sum(offsets["segments_per_bank"]) * banks != workspace["reserved_global_bytes"]):
        raise ValueError("Calibration workspace differs from the verified lifetime proof")
    return dict(fits=True, all_original_addresses_reproduced=True, peak_live_global_bytes=peak,
                scope="VERIFIED_FIXED_OFFSETS_OF_CALIBRATION_ONLY", proof=proof)


def compile_choices(observed, bound, logical, sealed, *, approval=None):
    Timeline = original_module("allocation_lifetime_replay_5155").Timeline
    allocation_profiles = original_module("module_allocation_substitution_5222")
    replay = original_module("workspace_placement_policies_5364").replay

    class HighPlacement(Timeline):
        def replay(self, ends):
            # Only the unchanged witness has certified offsets. New holds and
            # substituted calls still require their own forecast and binding.
            if approval is not None and not ends:
                return _recorded_workspace_replay(observed, approval, self.banks)
            return replay(self, ends, "BEST_FIT_HIGH")

    workspace = observed["physical_workspace"]
    ready, = [row for row in observed["absolute_allocator_views_outside_execution_window"]
              if row["phase"]=="owned_ready_allocator_view"]
    memory, = [pool for pool in ready["pools"] if pool["pool"]=="DRAM"]
    banks=memory["num_banks"]
    timeline=HighPlacement(workspace,banks)
    profiles=allocation_profiles.ModuleProfiles(timeline,bound)
    images={row["image"]["binary_id"]:row["image"]["sha256"] for row in bound["modules"]}
    raw_identities={x["image"]["binary_id"]:(x["image"]["sha256"],x["metadata"]["sha256"])
                    for x in logical["modules"]}
    cuts = sealed["options"]
    by_variant = {row["image"]["sha256"]: role for role, table in sealed["variants"].items()
                  for row in table.values()}
    decisions={}
    records=defaultdict(dict)
    declined=[]
    for step,block in enumerate(("first",bound["variant_schedule"]["cycle"][0]["block"]),1):
        label,=[key for key,value in timeline.blocks.items() if value==block]
        pairs=sorted(sealed["pairs"][block],key=lambda row:row["producer_event"])
        inputs=logical["blocks"][block]
        events=bound["blocks"][block]
        templates=defaultdict(list)
        for pair in pairs:
            ci=pair["consumer_event"]
            old=inputs[ci]
            call=events[ci]
            role=by_variant.get(images[call["binary_id"]],"recompute")
            key=label,step,ci
            templates[(raw_identities[old["binary_id"]],role)].append(profiles.profile(key))
        for ordinal,pair in enumerate(pairs):
            pi,ci=(pair[key] for key in ("producer_event","consumer_event"))
            before=inputs[ci]
            current=events[ci]
            role=by_variant.get(images[current["binary_id"]],"recompute")
            if decisions.setdefault(ordinal,role)!=role:
                raise ValueError("Different original choices across the same logical layer")
            key=label,step,ci
            producer_key=label,step,pi
            previous=profiles.profile(key)
            target=inputs[pi]
            if events[pi]!=target:
                raise ValueError("Observed producer differs from its signed compiled options")
            if role!="recompute":
                # The two calibration callers remain live in the observed
                # baseline. Their measured lifetimes are already charged.
                continue
            if current!=before:
                raise ValueError("Recomputation profile differs from the actual original graph")
            root=before["binary_id"]
            for name,options in cuts.items():
                frontier=options[root]
                signature=(raw_identities[root],name)
                bindings=[profiles.binding(key,cell) for cell in current["inputs"]]
                for seam in frontier["seams"]:
                    cell=target["outputs"][seam["producer_output_port"]]
                    value=profiles.binding(producer_key,cell)
                    port=seam["consumer_existing_input_port"]
                    if port is None:
                        bindings.append(value)
                    else:
                        bindings[port]=value
                outputs=[current["outputs"][index] for index in frontier["consumer_preserve_output_ports"]]
                for candidate in templates[signature]:
                    try:
                        verification=profiles.prove_replacement(previous,candidate,
                            proposed_input_bindings=bindings,proposed_output_cells=outputs)
                    except allocation_profiles.UnprovedProfile as error:
                        declined.append(dict(ordinal=ordinal,block=block,choice=name,reason=str(error)))
                        continue
                    spec=dict(frontier,pairs_by_actual_block={block:[pair]})
                    hold,=timeline.prefix_holds(bound,spec,step=step,block=block)
                    if not hold["unknown_backing_generations"]:
                        records[ordinal].setdefault(name,[]).append(
                            dict(key=key,old=previous,template=candidate,hold=hold,witness=verification))
                    else:
                        declined.append(dict(ordinal=ordinal,block=block,choice=name,
                                             reason="Unknown physical generation",
                                             backing=hold["unknown_backing_generations"]))
                    break
    return profiles,memory,decisions,records,declined


def forecast(profiles, records, selected):
    forecast_high_end = original_module("retention_placement_forecast_5365").forecast_high_end
    union_holds = original_module("allocation_lifetime_replay_5155").union_holds
    replacements={}
    holds=[]
    for layer,role in selected.items():
        for record in records.get(layer,{}).get(role,()):
            replacements[record["key"]]=(record["old"],record["template"])
            holds.append(record["hold"])
    return forecast_high_end(profiles,replacements,union_holds(holds),
                             [("current_witnessed_prelaunch_arena",profiles.timeline.segments)])



def reprice_retention(observation, program, logical, component, *, binding_identity, approval=None):
    """Apply the two original cost and placement selectors to current measured owners."""
    profiles, pool, fixed, records, declined = compile_choices(
        observation, program, logical, component, approval=approval)
    rows=[]
    costs=component["measured_costs"]
    resources=Resources(pool["total_bytes_per_bank"]*pool["num_banks"],
        pool["allocated_bytes_per_bank"]*pool["num_banks"]
            - observation["physical_workspace"]["reserved_global_bytes"]+profiles.timeline.peak,
        pool["num_banks"],program["experimental_owned_forward"]["actual_allocator_safety_reserve_bytes"],
        256*1024**2,None,0)
    for layer,base in fixed.items():
        rows.append(Choice(str(layer),base,binding_identity,(),costs[base],0.,0.,True,True))
        for role,replacements in records.get(layer,{}).items():
            if len(replacements)!=2:
                continue
            obs_role=next(x for x in replacements if x["key"][1]==2)
            prefix=obs_role["hold"]
            memory=tuple(Hold(f'cell:{row["cell"]}',row["actual_backing_global_bytes"],
                              prefix["producer_event"],prefix["consumer_event"]+1,0)
                         for row in prefix["seams"])
            rows.append(Choice(str(layer),role,binding_identity,memory,costs[role],0.,0.,True,True))
    head_review=read(checked_reference(program["original_head_loss_owned_region"]["recipe"])["path"])
    cycle,=program["variant_schedule"]["cycle"]
    documents=module_documents(program)
    heads=[call for call in program["blocks"][cycle["block"]] if call["kind"]=="submit"
           and call["binary_id"] in head_review["runtime_target_binary_ids"]]
    head,=heads
    room=max(device_bytes(operand)
        for op in documents[head["binary_id"]]["programs"][head["program"]]["operations"]
        for operand in [op["type"].get("out")] if isinstance(operand, dict) and "desc" in operand)

    selected_plan=plan(resources,rows,binding_identity=binding_identity,
        baseline_events=((0,resources.baseline_peak_bytes),),beam_width=64,
        placement_reserve_bytes=room,allow_estimated_costs=False)
    selection = selected_plan["selected"]
    selected = (fixed if not isinstance(selection, list) else
                {int(row["region"]): row["identity"] for row in selection})
    scenario=forecast(profiles,records,selected)
    if not scenario["fits"]:
        selected = fixed
        scenario = forecast(profiles, records, selected)
    promotions=[]
    for layer,role in selected.items():
        for name,choices in records.get(layer, {}).items():
            if len(choices)==2 and costs[name]<costs[role] and name=="retain_full_prefix":
                promotions.append((costs[role]-costs[name],layer,name))
    promotions.sort(reverse=True)
    scenarios=[]
    chosen = fixed
    for count in range(len(promotions), -1, -1):
        candidate = dict(selected) | {layer: name for _, layer, name in promotions[:count]}
        priced=forecast(profiles,records,candidate)
        scenarios.append(dict(additional_choices=count, placement=priced))
        if priced["fits"]:
            chosen=candidate
            break
    return chosen, dict(
        initial_counts=dict(Counter(selected.values())),
        final_counts=dict(Counter(chosen.values())), original_cost_model=selected_plan,
        initial_placement=scenario, original_address_replay=profiles.timeline.original_placement,
        promotions=scenarios, declined=declined, allocation_or_training_qualification=False,
    )
