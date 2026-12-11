"""Reuse the original deferred physical state-transfer allocation policy."""

from pathlib import Path
from hashlib import sha256
import json
import re

from .ownership import _owned_arena_boundary
from .structural import pin, read

RETAINED_STATE_TRANSFER = "original_prelaunch_state_transfer"
PREPARED_RETIREMENT_POLICY = "original_retained_deferred_phi"
STATE_TRANSFER_AUTHORITY = Path(__file__).parent / "resources/original-retained-state-transfer.json"
RESERVE_SNAPSHOTS = "preallocate_persistent_state_phi_snapshots"


def uses_original_deferred_phi(program):
    return ('original_deferred-phi_retirement_retry' in program
            or PREPARED_RETIREMENT_POLICY in program)


def _defer_snapshots(program):
    return dict(program, experimental_owned_forward=dict(
        program['experimental_owned_forward'], preallocate_persistent_state_phi_snapshots=False,
    ))


def _actual_eager_reservation(worker_log):
    prefix = 'PRE_RESERVED_PHI_SNAPSHOTS '
    rows = [json.loads(line[len(prefix):]) for line in Path(worker_log['path']).read_text().splitlines()
            if line.startswith(prefix)]
    if len(rows) != 1:
        return None
    reserved, = rows
    if (reserved.get('before_workspace_and_trace') is not True
            or reserved.get('source') != 'ACTUAL_UNIQUE_INITIAL_PERSISTENT_STATE_BANK_PAGE_GEOMETRY'
            or reserved['owners'] <= 0 or reserved['physical_bytes'] <= 0):
        return None
    return reserved


def _original_dependencies():
    from importlib.util import find_spec

    return [pin(find_spec(module).origin) for module in (
        'prepare_deferred_phi_reservation9797', 'validate_optional_physical_phi9516',
        'validate_native_physical_phi8627',
    )]


def plan_retained_deferred_phi(program, worker_log):
    """Restore measured original snapshot deferral after verified Small-L1 preparation."""
    owned = program.get('experimental_owned_forward', {})
    reset = program.get('experimental_epoch_disjoint_reset_targets', {})
    if (uses_original_deferred_phi(program)
            or owned.get('preallocate_persistent_state_phi_snapshots') is not True
            or program.get('trace_replay') is not False
            or program.get('device_schedule', {}).get('mode') != 'full_step_resident'
            or 'experimental_zero_request_sharded_small_L1_guards' not in program
            or 'experimental_compiled_workspace_offsets' in program
            or reset.get('contract') != 'WRAPPER_RETAINED_SOURCE_DEAD_EPOCH_RESET_TARGET_REUSE_V2'
            or reset.get('actual_future_live_physical_overlap_check_required_before_first_recurrent_capture') is not True):
        return program, None
    from .source_prefix_initialization import original_retained_decoder_scope

    retained = original_retained_decoder_scope(program)
    if retained is None:
        return program, None
    reserved = _actual_eager_reservation(worker_log)
    if reserved is None:
        return program, None
    proof = dict(retained_scope=retained, measured_previous_eager_reservation=reserved,
                 original_implementations=_original_dependencies())
    candidate = _defer_snapshots(program)
    candidate[PREPARED_RETIREMENT_POLICY] = proof
    return candidate, proof


def _state_transfer_contract(program):
    """Identify the original logical owners and their exact state producers."""
    schedule = program["variant_schedule"]
    if schedule["startup"] or len(schedule["cycle"]) != 1:
        return None
    cycle, = schedule["cycle"]
    owned = program["experimental_owned_forward"]
    initial = owned["optimizer_state_cells"]
    initial_roots = set(initial)
    roots = initial_roots | {row["source"] for row in cycle["bindings"]
                            if row["kind"] == "cell" and row["destination"] in initial_roots}
    images = {row["image"]["binary_id"]: row["image"]["sha256"] for row in program["modules"]}
    layouts = {row["label"]: row for row in program["layouts"]}
    producers = []
    for block in ("initialization", "first", cycle["block"]):
        for index, op in enumerate(program["blocks"][block]):
            if not roots.intersection(op["outputs"]):
                continue
            owner = dict(block=block, event=index, kind=op["kind"],
                         inputs=op["inputs"], outputs=op["outputs"])
            if op["kind"] == "submit":
                owner.update(binary=images[op["binary_id"]], program=op["program"])
            elif op["kind"] == "toLayout":
                row = layouts[op["layout"]]
                owner.update(layout_binary=images[row["binary_id"]],
                             layout_program=row["program"], layout_port=row["port"],
                             retain_option=op["retain_option"])
            producers.append(owner)
    document = dict(schema=program["schema"], owner_contract=owned["contract"], initial_owners=initial,
                    cycle_bindings=cycle["bindings"], cycle_entry_bindings=cycle["entry_bindings"],
                    state_producers=producers)
    return sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def prepare_original_state_transfer(program, *, runtime_contract):
    """Carry the archived retained plan's original default state allocation."""
    from .original_runtime_authority import matches_retained_preparation_runtime
    from .source_prefix_initialization import SOURCE_PREFIX_PROOF, original_retained_decoder_scope

    owned = program["experimental_owned_forward"]
    if (program["trace_replay"] or program["device_schedule"]["mode"] != "full_step_resident"
            or owned.get(RESERVE_SNAPSHOTS) is not True or SOURCE_PREFIX_PROOF not in program
            or program.get("initial_optimizer_step") != 0
            or any(key in program for key in ("experimental_bounded_physical_phi_cycles",
                "experimental_compiled_workspace_offsets", "terminal_evaluation", "evaluation_schedule",
                "checkpoint_schedule", "geometry_variants", "input_window_variants", "source_execution_variants"))):
        return program
    retained = original_retained_decoder_scope(program)
    if retained is None:
        return program
    authority = read(STATE_TRANSFER_AUTHORITY)
    if (authority["schema"] != "ORIGINAL_RETAINED_STATE_TRANSFER_POLICY_V1"
            or authority["original_eager_setting_present"] is not False):
        raise ValueError("Original retained state-transfer authority changed")
    if not matches_retained_preparation_runtime(
            program, runtime_contract, authority["qualified_runtime_source_manifest_sha256"]):
        return program
    logical = _state_transfer_contract(program)
    if logical != authority["state_transfer_contract_sha256"]:
        return program
    forward = dict(owned)
    del forward[RESERVE_SNAPSHOTS]
    proof = dict(authority=pin(STATE_TRANSFER_AUTHORITY), retained_decoder=retained,
                 state_transfer_contract_sha256=logical)
    return dict(program, experimental_owned_forward=forward, **{RETAINED_STATE_TRANSFER: proof})


def verify_original_state_transfer(program):
    proof = program[RETAINED_STATE_TRANSFER]
    authority = proof["authority"]
    current_authority = pin(STATE_TRANSFER_AUTHORITY)
    owner = program["experimental_owned_forward"]
    if (RESERVE_SNAPSHOTS in owner or authority["sha256"] != current_authority["sha256"]
            or pin(authority["path"]) != authority):
        raise ValueError("Original retained state-transfer policy changed")
    before = dict(program, experimental_owned_forward=dict(owner, **{RESERVE_SNAPSHOTS: True}))
    del before[RETAINED_STATE_TRANSFER]
    current_policy = read(STATE_TRANSFER_AUTHORITY)
    contract = dict(source_manifest_sha256=current_policy["qualified_runtime_source_manifest_sha256"])
    # The same authority may be referenced through another intact Fit snapshot.
    expected = dict(program, **{RETAINED_STATE_TRANSFER: dict(proof, authority=current_authority)})
    if prepare_original_state_transfer(before, runtime_contract=contract) != expected:
        raise ValueError("Original retained state-transfer binding did not reproduce")
    return before


def original_deferred_phi_retry(program, failure, worker_log, *, fragmented=False):
    owned = program.get('experimental_owned_forward', {})
    if (_owned_arena_boundary(program, failure) is None
            or owned.get('preallocate_persistent_state_phi_snapshots') is not True
            or worker_log is None or 'allocator_failure_snapshot' not in failure):
        return None

    fields = {key: int(value) for key, value in re.findall(r';([a-z_]+)=(\d+)', failure['error'])}
    requested = fields['requested_aligned_per_bank']
    available = fields['free_per_bank']
    if fragmented:
        largest = fields['largest_free_per_bank']
        if not largest < requested <= available:
            return None
        available = largest
    shortfall = requested - available
    if shortfall <= 0:
        return None

    snapshot_identity = failure['allocator_failure_snapshot']
    if pin(snapshot_identity['path']) != snapshot_identity or pin(worker_log['path']) != worker_log:
        raise ValueError('Original deferred-phi retry evidence changed')
    snapshot = read(snapshot_identity['path'])
    segments = snapshot['physical_segments_base_and_per_bank_bytes']
    if (len(segments) != fields['segments']
            or sum(size for _, size in segments) != fields['reserved_per_bank']
            or snapshot['reserved_global_bytes'] != fields['reserved_per_bank'] * fields['banks']):
        raise ValueError('Reported arena capacity differs from the physical allocation ledger')

    reserved = _actual_eager_reservation(worker_log)
    if reserved is None or reserved['physical_bytes'] < shortfall * fields['banks']:
        return None

    offsets = None
    if 'experimental_compiled_workspace_offsets' in program:
        from .interval_workspace import _verified_fixed_offset_failure

        previous = _verified_fixed_offset_failure(program, failure)
        if previous is None:
            return None
        _, offsets = previous

    # Original 9797: defer the same typed snapshots until the actual physical
    # dependency graph requires them. The C++ allocator and reserve stay intact.
    original, proof, verifier = _original_dependencies()
    candidate = _defer_snapshots(program)
    receipt = dict(
        source=original, worker_log=worker_log, phase=failure['phase'],
        workspace_dependencies=[worker_log, snapshot_identity, proof, verifier],
        actual_eager_snapshot_reservation=reserved, observed_shortfall_per_bank=shortfall,
        actual_physical_phi_graph_must_be_verified=True,
        physical_capacity_of_retry_unverified=True,
    )
    if offsets is not None:
        # The arena changes when the snapshot is deferred. Its previously
        # verified offsets are evidence only and cannot be reused in the new arena.
        del candidate['experimental_compiled_workspace_offsets']
        receipt['workspace_dependencies'].append(offsets)
        receipt['obsolete_fixed_offsets_removed_after_state_transfer_change'] = True
    if fragmented:
        receipt['observed_largest_free_per_bank'] = available
    return candidate, receipt
