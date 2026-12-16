"""Original private BF16 input normalization, with packaged resource locations.

Selectors, the normalizer's numerical body and the lossless prefix linker are
reused from the original engine. Only preparation paths are installation-local.
"""

from .original_optimizer_loader import original_module
import collections
import copy
import hashlib
import json
import math
import re
import shutil
import subprocess
from pathlib import Path

from .structural import pin, read

FORBIDDEN = {'CpuOp', 'CallOp', 'FuncCallOp', 'LoadCachedOp',
             'CaptureOrExecuteTraceOp', 'ExecuteTraceOp', 'BeginTraceCaptureOp'}

def save(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2); stream.write('\n')

def sha(path):
    return pin(path)['sha256']



def refs(x):
    if isinstance(x,dict):
        if 'global_id' in x and 'desc' in x:yield x['global_id']
        else:
            for value in x.values():yield from refs(value)
    elif isinstance(x,list):
        for value in x:yield from refs(value)

def tensors(x):
    if isinstance(x,dict):
        if 'global_id' in x and 'desc' in x:yield x
        else:
            for v in x.values():yield from tensors(v)
    elif isinstance(x,list):
        for v in x:yield from tensors(v)

def select(document, *, preserve_literal_roots=False):
    roots = document['programs']
    if not roots or (len(roots) != 1 and not preserve_literal_roots):
        return [], collections.Counter(multiple_programs=1)
    if any(op['type_type'] in FORBIDDEN for root in roots[1:] for op in root['operations']):
        return [], collections.Counter(secondary_root_controlflow=1)
    p = roots[0]
    if p.get('private', False):
        return [], collections.Counter(private_program=1)
    if any(x['type_type'] in FORBIDDEN for x in p['operations']):
        return [], collections.Counter(CPU_cache_or_controlflow=1)
    return row_to_tile_ports(p)


def row_to_tile_ports(program):
    """Find inputs consumed only by an exact BF16 layout conversion and retirement."""
    rejected = collections.Counter()
    ops = program['operations']
    rows = []
    inputs = {x['global_id'] for x in program['inputs']}
    for port, source in enumerate(program['inputs']):
        gid = source['global_id']
        uses = [(i, o) for i, o in enumerate(ops) if gid in set(refs(o['type']))]
        roots = [(i, o) for i, o in uses
                 if o['type_type'] == 'ToLayoutOp' and o['type']['in'] == source]
        if len(roots) != 1:
            rejected['not_unique_root_layout'] += 1; continue
        ci, root = roots[0]; t = root['type']; target = t['out']
        d = target['desc']; memory = d['layout']['memory_desc']
        old = source['desc']['layout']['memory_desc']; shape = d['shape']
        reason = None
        if t.get('dtype') is not None or t['layout'] != 'Tile':
            reason = 'dtype_change_or_not_Tile'
        elif any(m['data_type'] != 'BFloat16' or m['storage_type'] != 'Device'
                 for m in (memory, old)):
            reason = 'not_Device_BF16_boundary'
        elif memory['tile_shape'] != dict(x=32, y=32) or old['tile_shape'] != dict(x=1, y=1):
            reason = 'not_Row_to_Tile32'
        elif memory['memory_config'] != dict(buffer_type='DRAM', tensor_memory_layout='Interleaved') or old['memory_config'] != memory['memory_config']:
            reason = 'memory_contract_not_covered'
        elif any(q['mesh_shape'] != [1, 1] or q['shard_status'] != 'Unsharded' or
                 q['local_shape'] != shape or q['shape'] != shape for q in (d, source['desc'])):
            reason = 'mesh_shape_or_sharding'
        elif len(shape) < 2 or any(type(n) is not int or n <= 0 for n in shape) or shape[-1] % 32 or shape[-2] % 32:
            reason = 'unaligned_physical_geometry_not_covered'
        elif target['global_id'] in inputs or any(gid in set(refs(o)) for o in program['outputs']):
            reason = 'input_output_alias_contract'
        retire = [i for i, o in uses if o['type_type'] == 'DeallocateOp' and o['type']['force'] is False]
        if reason is None and (len(retire) != 1 or not ci < retire[0] or
                               any(i not in (ci, retire[0]) for i, o in uses)):
            reason = 'other_input_effect_or_retirement'
        if reason:
            rejected[reason] += 1; continue
        rows.append(dict(port=port, conversion=ci, retirement=retire[0],
                         input=source, target=target, shape=shape))
    return rows, rejected


def original_transport_image(document):
    """Unchanged Source layout/transport programs retain their original owner.

    This is preparation selection,not a relaxation of select()/verify_prefix().
    Numerical,opaque,creator and scoped programs receive no new exemption.
    """
    if len(document['programs']) != 1:
        return False
    root = document['programs'][0]
    kinds = {op['type_type'] for op in root['operations']}
    return (bool(root['inputs']) and bool(root['outputs']) and bool(kinds)
        and kinds <= {'ToLayoutOp', 'ConcatOp', 'ReshapeOp', 'PermuteOp',
                     'SliceOp', 'PadOp', 'DeallocateOp', 'GetDeviceOp'})


_LITERAL_RMS_INCLUDE = re.compile(
    r'(?m)^#include "(/[^"\n]*/ttnn/cpp/ttnn/operations/normalization/'
    r'layernorm/device/kernels/compute/layernorm_compute_utils\.h)"$')


def original_private_input_contract(document):
    """Identify the complete original module ABI and numerical table."""
    from .structural import strip

    roots = document['programs']
    if (len(roots) != 1 or roots[0].get('private', False)
            or not any(op['type_type'] == 'ToLayoutOp' for op in roots[0]['operations'])):
        return None
    program, = strip(roots)

    def include_content(match):
        try:
            digest = sha(match[1])
        except OSError:
            return match[0]
        return '#include "@original_rms_source/' + digest + '"'

    for operation in program['operations']:
        if operation['type_type'] != 'GenericOp':
            continue
        descriptor = operation['type'].get('program') or {}
        for kernel in descriptor.get('kernels', ()):
            source = kernel.get('source')
            if isinstance(source, str):
                kernel['source'] = _LITERAL_RMS_INCLUDE.sub(include_content, source)
    contract = dict(schema_hash=document['schema_hash'], program=program)
    encoded = json.dumps(contract, sort_keys=True, separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def qualified_private_input_policy(program, *, steps, initial_optimizer_step, source_observations=None,
                                   prepacked_initialization=False, projected_losses=()):
    """Select original private input and resource contracts from actual modules."""
    schema = program['schema']
    variants_v3 = 'experimental_compact_training_program_variants_v3'
    if schema not in (variants_v3, 'experimental_compact_iteration_program_v4'):
        return set(), None
    catalog = read(Path(__file__).parent/'resources/normalization/original-v3-contracts.json')
    if catalog['schema'] != 'ORIGINAL_V3_PRIVATE_INPUT_MODULE_CONTRACTS_V1':
        raise ValueError('Original private-input catalog schema changed')
    qualified = catalog['module_contracts'] if schema == variants_v3 else {}
    local_scopes = [row for row in catalog.get('original_complete_normalization_scopes', ())
                    if row.get('program_schema', variants_v3) == schema
                    and row['geometry'] == program['geometry'] and initial_optimizer_step == 0
                    and 1 <= (source_observations if row.get('whole_plan_selector')
                              and source_observations is not None else steps) <= row['maximum_steps']]
    if not qualified and not local_scopes:
        return set(), None
    expected_ports = dict(qualified)
    standalone_contracts = set(qualified)
    for row in local_scopes:
        for contract, ports in row['module_contracts'].items():
            if expected_ports.setdefault(contract, ports) != ports:
                raise ValueError('Conflicting original private-input ports')
        if row.get('select_individually') is True:
            standalone_contracts.update(row['module_contracts'])
    used = {op['binary_id'] for block in program['blocks'].values()
            for op in block if op['kind'] == 'submit'}
    compatible = {}
    whole_plan = any(row.get('whole_plan_selector') for row in local_scopes)
    literal_parents = {}
    if prepacked_initialization:
        for recipe in program['initializers'].values():
            proof = recipe.get('literal_module_proof')
            if proof is None:
                continue
            module = recipe['source_module']
            bid = module['image']['binary_id']
            if bid in literal_parents:
                continue
            identity = module['metadata']
            if (pin(proof['path']) != proof or pin(identity['path']) != identity
                    or read(proof['path'])['original_metadata'] != identity):
                raise ValueError('Private normalization lost the original literal module interface')
            literal_parents[bid] = original_private_input_contract(read(identity['path']))
    original_selections = set()
    for module in program['modules']:
        bid = module['image']['binary_id']
        if bid not in used:
            continue
        document = read(module['metadata']['path'])
        contract = original_private_input_contract(document)
        if contract not in expected_ports:
            contract = literal_parents.get(bid, contract)
        expected = expected_ports.get(contract)
        if expected is None and not whole_plan:
            continue
        ports, _ = select(document, preserve_literal_roots=bid in literal_parents)
        if whole_plan and ports:
            original_selections.add(bid)
        if [row['port'] for row in ports] == expected:
            compatible[bid] = contract
    def required_contracts(row):
        contracts = set(row['module_contracts'])
        if prepacked_initialization:
            contracts.difference_update(row.get('prepacked_initialization_contracts', ()))
            loss = row.get('typed_terminal_loss_contract')
            if loss is not None and projected_losses and all(
                    ports == row['module_contracts'][loss] for ports in projected_losses.values()):
                contracts.discard(loss)
        return contracts

    complete = [row for row in local_scopes
                if required_contracts(row) <= set(compatible.values())
                and (not row.get('whole_plan_selector') or original_selections == {
                    bid for bid, contract in compatible.items() if contract in row['module_contracts']
                })]
    # A scope matching a strict subset of the verified ports cannot
    # override the complete original contract. Incomparable scopes remain
    # ambiguous, including equal port sets with conflicting ownership policy.
    if len(complete) > 1:
        complete = [
            row for row in complete
            if not any(set(row['module_contracts']) < set(other['module_contracts'])
                       for other in complete)
        ]
    if len(complete) > 1:
        raise ValueError('Ambiguous original complete private-input ownership')
    selected = {bid for bid, contract in compatible.items() if contract in standalone_contracts}
    if complete:
        scope = complete[0]
        selected.update(bid for bid, contract in compatible.items() if contract in scope['module_contracts'])
        loss = scope.get('typed_terminal_loss_contract')
        if loss and projected_losses and all(
                ports == scope['module_contracts'][loss] for ports in projected_losses.values()):
            selected.update(projected_losses)
        return selected, scope
    if schema != variants_v3:
        return selected, None
    selected_contracts = {compatible[bid] for bid in selected}
    # The original literal-reset program pre-stages one full identity per
    # epoch. Keep that choice inside the witnessed complete ABI and horizon.
    reset_scopes = [
        row for row in (*catalog.get('original_literal_reset_scopes', ()),
                        *catalog.get('original_padded_reset_scopes', ()))
        if row['geometry'] == program['geometry'] and initial_optimizer_step == 0
        and 1 <= steps <= row['maximum_steps']
        and selected_contracts == set(row['private_input_contracts'])
    ]
    if len(reset_scopes) > 1:
        raise ValueError('Ambiguous original streamed reset policy')
    return selected, reset_scopes[0] if reset_scopes else None


DIRECT_PRIVATE_PREFIX = "original_direct_private_input_prefix"
POSTLINK_PRIVATE_PREFIX = "original_postlink_private_input_proof"
DIRECT_PRIVATE_POSTLINK_PASSES = {
    "original_packed_matrix_transport", "original_shared_backward_value_reuse",
    "original_outer_layout_generation_reuse", "original_BF16_attention_output_tiles",
}
DIRECT_PREPACKED_PRIVATE_PASSES = {"original_FP32_layout_flow"}
DIRECT_PREPACKED_PRIVATE_OPTIONAL_PASSES = {"original_shared_backward_value_reuse"}
DIRECT_PHI_SNAPSHOT_CELLS = 'direct_original_phi_snapshot_cells'


def typed_private_loss_ports(program, *, before_literal_lowering=False):
    """Read the declared BF16 causal loss and top-gradient inputs on the actual bodies."""
    schedule = program['variant_schedule']
    phases = program['direct_physical_boundaries']['phase_partitions']
    sites = [('first', program['completion_indices']['first'])]
    sites.extend((body['block'], body['completion_index']) for body in schedule['cycle'])
    modules = {m['image']['binary_id']: m['metadata'] for m in program['modules']}
    literal = _literal_creator_modules(program)
    result = {}
    for name, completion_index in sites:
        block = program['blocks'][name]
        done = block[completion_index]
        if (done['kind'] != 'to_host' or len(done['inputs']) != 1
                or done.get('readbacks') != [{'bytes': 2, 'data_type_enum': 2, 'itemsize': 2, 'shape': []}]):
            return {}
        boundary = next((row['end_event_exclusive'] for row in phases[name]
                         if row['phase'] == 'head_loss_and_top_gradient'), None)
        if boundary is None or not 0 < boundary <= completion_index:
            return {}
        op = block[boundary - 1]
        if (op['kind'] != 'submit' or op['program'] != 0 or len(op['outputs']) != 2
                or op['outputs'][0] != done['inputs'][0]):
            return {}
        binary = op['binary_id']
        if not before_literal_lowering and binary not in literal:
            return {}
        item = modules[binary]
        if pin(item['path']) != item:
            raise ValueError('Typed loss metadata changed before private normalization')
        document = read(item['path'])
        root = document['programs'][0]
        if len(root['outputs']) != 2:
            return {}
        scalar, adjoint = (row['desc'] for row in root['outputs'])
        if (scalar['shape'] != [] or adjoint['shape'][:2] != [program['geometry']['B'], program['geometry']['S']]
                or len(adjoint['shape']) != 3
                or any(row['layout']['memory_desc']['data_type'] != 'BFloat16' for row in (scalar, adjoint))
                or not {'RMSNormOp', 'ReductionOp', 'MatmulOp'} <= {o['type_type'] for o in root['operations']}):
            return {}
        ports, _ = select(document, preserve_literal_roots=True)
        result[binary] = [row['port'] for row in ports]
    return result


def _direct_prepacked_initializer(program):
    """Prove the initialized packed state owner from its actual writer and port."""
    if (program.get('initial_optimizer_step', 0) != 0
            or not program.get('original_finite_streamed_reset_horizon')
            or program['variant_schedule']['startup'] or len(program['variant_schedule']['cycle']) != 1
            or any(key in program for key in ('terminal_evaluation', 'evaluation_schedule',
                                             'checkpoint_schedule', 'input_window_variants', 'geometry_variants'))):
        return False
    boundaries = program['direct_physical_boundaries']
    initial = boundaries.get('initial_optimizer_cell')
    init = program['blocks']['initialization']
    recipe = program['initializers'].get('optimizer_state', {})
    creators = [op for op in init if op.get('initializer') == 'optimizer_state']
    if (type(initial) is not int or recipe.get('kind') != 'CPU_creator_segment' or len(creators) != 1):
        return False
    creator, = creators
    shape = creator['shape']
    if (creator['kind'] != 'create_owned_host' or creator['data_type_enum'] != 2
            or len(shape) != 2 or shape[0] % 3 or shape[1] != 32
            or creator['stride'] != [shape[1], 1] or creator['bytes'] != math.prod(shape) * 2
            or creator['bytes'] != recipe['bytes']):
        return False
    users = [op for op in init if set(op['inputs']) & set(creator['outputs'])]
    if len(users) != 1 or users[0]['kind'] != 'toLayout':
        return False
    conversion, = users
    writers = [op for op in init if initial in op['outputs']]
    if (len(writers) != 1 or writers[0]['kind'] != 'submit'
            or not set(conversion['outputs']) <= set(writers[0]['inputs'])):
        return False
    writer, = writers
    module, = [m for m in program['modules'] if m['image']['binary_id'] == writer['binary_id']]
    identity = module['metadata']
    if pin(identity['path']) != identity:
        raise ValueError('Packed state initializer metadata changed')
    compiler = read(identity['path'])['programs'][writer['program']]
    port = compiler['inputs'][writer['inputs'].index(conversion['outputs'][0])]
    output = compiler['outputs'][writer['outputs'].index(initial)]
    return (port['desc'] == output['desc'] and port['desc']['shape'] == shape
            and output['desc']['layout']['memory_desc']['data_type'] == 'BFloat16')


def defer_prepacked_private_inputs(program, *, steps):
    """Keep the compiled ports intact until the complete owner policy can bind."""
    if not _direct_prepacked_initializer(program):
        return False
    losses = typed_private_loss_ports(program, before_literal_lowering=True)
    if not losses:
        return False
    _, scope = qualified_private_input_policy(
        program, steps=steps, initial_optimizer_step=0, prepacked_initialization=True,
        projected_losses=losses)
    return bool(scope and scope.get('prepacked_initialization_contracts')
                and scope.get('typed_terminal_loss_contract'))


def direct_prepacked_private_prefix_ports(program, metal_root):
    """Recover the original recurring normalization around a packed state initializer."""
    owner = program.get('experimental_owned_forward')
    if (metal_root is None or owner is None or 'direct_placement_scope' not in program
            or not _direct_prepacked_initializer(program)):
        return {}
    selected, scope = qualified_private_input_policy(
        program, steps=owner['training_steps'], initial_optimizer_step=0, prepacked_initialization=True,
        projected_losses=typed_private_loss_ports(program))
    if not scope or not scope.get('prepacked_initialization_contracts'):
        return {}
    ports = _postlink_ports(program, metal_root, binaries=selected, preserve_literal_roots=True)
    return ports if ports.keys() == selected else {}


def direct_packed_phi_snapshot_cells(program, *, initialized_owners=None):
    """Resolve the real destination banks of fixed packed-state recurrence."""
    from .direct_placement import _destination_owner

    schedule = program['variant_schedule']
    if schedule['startup'] or len(schedule['cycle']) != 1:
        return []
    cycle, = schedule['cycle']
    name = cycle['block']
    boundaries = program['direct_physical_boundaries']
    destinations = boundaries['optimizer_destination_cells']
    terminals = boundaries['terminal_optimizer_cells']
    if any(type(v) is not int for v in (*destinations.values(), *terminals.values())):
        return []
    entries = {row['destination']: row['source'] for row in cycle['entry_bindings'] if row['kind'] == 'cell'}
    carried = {row['destination']: row['source'] for row in cycle['bindings'] if row['kind'] == 'cell'}
    if carried.get(terminals['first']) != terminals[name] or destinations[name] not in carried:
        return []
    modules = {row['image']['binary_id']: row for row in program['modules']}
    cells = sorted({_destination_owner(program['blocks'][block], modules, terminals[block], label,
                                       entries if block == name else {})
                    for block, label in destinations.items()})
    if initialized_owners is None:
        initialized_owners = program['experimental_owned_forward']['optimizer_state_cells']
    if (len(cells) != 2 or boundaries['initial_optimizer_cell'] in cells
            or not set(cells) <= set(initialized_owners)):
        return []
    return cells


def _original_packed_state_reader_ports(program, *, frozen_compaction=False, initialized_reader=False):
    """Match the original private reader of the actual initialized state."""
    if (not program.get("original_finite_streamed_reset_horizon")
            or program.get("initial_optimizer_step", 0)
            or not direct_packed_phi_snapshot_cells(program)):
        return {}
    catalog = read(Path(__file__).parent / "resources/normalization/original-v3-contracts.json")
    original_ports = {
        contract: ports
        for scope in catalog["original_complete_normalization_scopes"]
        if scope.get("prepacked_initialization_contracts")
        for contract, ports in scope["module_contracts"].items()
    }
    initial = program["direct_physical_boundaries"]["initial_optimizer_cell"]
    layouts = {row["label"]: row for row in program["layouts"]}
    modules = {row["image"]["binary_id"]: row["metadata"] for row in program["modules"]}
    initial_descriptor = None
    if initialized_reader or (frozen_compaction and program.get("original_frozen_static_upload_order") is True):
        writers = [op for op in program["blocks"]["initialization"] if initial in op["outputs"]]
        if len(writers) == 1 and writers[0]["kind"] == "submit":
            writer, = writers
            metadata = modules[writer["binary_id"]]
            if pin(metadata["path"]) != metadata:
                raise ValueError("Original initialized packed writer metadata changed")
            outputs = read(metadata["path"])["programs"][writer["program"]]["outputs"]
            initial_descriptor = outputs[writer["outputs"].index(initial)]["desc"]

    selected = {}
    for op in program["blocks"]["first"]:
        if op["kind"] != "toLayout" or op["inputs"] != [initial]:
            continue
        port = layouts[op["layout"]]
        if port["program"] != 0:
            continue
        metadata = modules[port["binary_id"]]
        if pin(metadata["path"]) != metadata:
            raise ValueError("Original packed reader metadata changed")
        document = read(metadata["path"])
        expected = original_ports.get(original_private_input_contract(document), ())
        rows, _ = select(document)
        actual = [row["port"] for row in rows]
        if initialized_reader:
            # Recover only the input which consumes this initialized bank. Other
            # ports on the same binary still need the global caller proof.
            if initial_descriptor is not None and any(
                    row["port"] == port["port"] and row["target"]["desc"] == initial_descriptor for row in rows):
                ports = selected.setdefault(port["binary_id"], [])
                if port["port"] not in ports:
                    ports.append(port["port"])
        elif port["port"] in expected and actual == expected:
            selected[port["binary_id"]] = expected
        elif initial_descriptor is not None and any(
                row["port"] == port["port"] and row["target"]["desc"] == initial_descriptor for row in rows):
            # The frozen branch can move a reshape inside the compiled reader.
            # Bind the actual initialized device descriptor using the original
            # prefix verifier and whole-graph caller checks.
            selected[port["binary_id"]] = actual
    return selected


def has_original_packed_state_reader(program):
    """Recognize a raw or verified private packed-state reader."""
    proof = program.get(POSTLINK_PRIVATE_PREFIX, {})
    if "packed_state_reader_snapshot_cells" in proof:
        if pin(proof["program"]["path"]) != proof["program"]:
            raise ValueError("Original packed reader program changed")
        normalized = read(proof["program"]["path"])
        parent = normalized["original_program"]
        if pin(parent["path"]) != parent:
            raise ValueError("Original packed reader parent changed")
        before = read(parent["path"])
        scope = _original_packed_state_reader_ports(
            before, frozen_compaction="original_loss_compaction_ports" in proof,
            initialized_reader="initialized_reader_extension" in proof)
        current = {m["image"]["binary_id"]: m for m in program["modules"] if m["image"]["binary_id"] in scope}
        expected = {m["image"]["binary_id"]: m for m in normalized["modules"] if m["image"]["binary_id"] in scope}
        if not scope or current != expected:
            raise ValueError("Original packed reader changed before retirement")
        return True
    return bool(_original_packed_state_reader_ports(program))


def _bind_packed_reader_snapshot_pool(program, metal_root, *, loss_ports=None, full_prefix=None):
    """Pair the lossless ABI with the original explicitly owned phi snapshots."""
    loss_ports = loss_ports or {}
    selected = _original_packed_state_reader_ports(
        program, frozen_compaction=bool(loss_ports), initialized_reader=full_prefix is not None)
    if full_prefix is not None:
        selected = {bid: [p for p in ports if p not in full_prefix.get(bid, ())]
                    for bid, ports in selected.items()}
        selected = {bid: ports for bid, ports in selected.items() if ports}
    forward = program["experimental_owned_forward"]
    if not selected or selected.keys() & loss_ports.keys() or forward.get("preallocate_persistent_state_phi_snapshots"):
        return program, {}
    roots = direct_packed_phi_snapshot_cells(program)
    candidate = dict(program, experimental_owned_forward=dict(forward,
        **{DIRECT_PHI_SNAPSHOT_CELLS: roots}))
    from .ownership import reserve_fixed_optimizer_snapshots

    reserve_fixed_optimizer_snapshots(candidate)
    if full_prefix is not None:
        if not candidate["experimental_owned_forward"].get("preallocate_persistent_state_phi_snapshots"):
            return program, {}
        # Re-run every shared wrapper and mutation check with the two reserved
        # snapshots. Require every existing selection, plus only these readers.
        checked = _postlink_ports(candidate, metal_root)
        def ports(mapping):
            return {(bid, port) for bid, ids in mapping.items() for port in ids}
        if ports(checked) != ports(full_prefix) | ports(selected):
            return program, {}
        return candidate, checked
    combined = {**loss_ports, **selected}
    if (candidate["experimental_owned_forward"].get("preallocate_persistent_state_phi_snapshots") is not True
            or _postlink_ports(candidate, metal_root, binaries=combined) != combined):
        return program, {}
    return candidate, selected


INITIAL_PACKER_PASS = "original_private_initialization_packer"


def initial_packer_ports(program):
    """Find the original private concat that feeds the initialized state."""
    from .optimization import packed_matrix_transport_root

    if (program.get("original_frozen_static_upload_order") is not True
            or not program.get("original_finite_streamed_reset_horizon")):
        return {}
    blocks = program["blocks"]
    initial = program["direct_physical_boundaries"].get("initial_optimizer_cell")
    writers = [op for op in blocks["initialization"]
               if op["kind"] == "submit" and initial in op["outputs"]]
    if len(writers) != 1:
        return {}
    readers = {op["binary_id"] for name, block in blocks.items() if name != "initialization"
               for op in block if op["kind"] == "submit"}
    packers = [op["binary_id"] for op in blocks["initialization"]
               if op["kind"] == "submit" and op["program"] == 0 and op["binary_id"] not in readers
               and len(op["inputs"]) == 3 and len(op["outputs"]) == 1
               and op["outputs"][0] in writers[0]["inputs"]]
    if len(packers) != 1:
        return {}
    binary, = packers
    module, = [mod for mod in program["modules"] if mod["image"]["binary_id"] == binary]
    metadata = module["metadata"]
    if pin(metadata["path"]) != metadata:
        raise ValueError("Original initialization packer metadata changed")
    document = read(metadata["path"])
    if packed_matrix_transport_root(document) is None:
        return {}
    contract = original_private_input_contract(document)
    ports = [row["port"] for row in select(document)[0]]
    catalog = read(Path(__file__).parent / "resources/normalization/original-v3-contracts.json")
    if ports == [0, 1, 2] and any(
        scope["module_contracts"].get(contract) == ports for scope in catalog["original_complete_normalization_scopes"]
    ):
        return {binary: ports}
    return {}


def restore_initial_packer(program, *, directory):
    selected = initial_packer_ports(program)
    if not selected:
        return None
    normalized = normalize_private_inputs(program, directory=directory, only_modules=selected)
    report = directory / "RESULT.json"
    if read(report)["selected_ports_by_binary"] != {str(key): ports for key, ports in selected.items()}:
        return None
    proof = directory / "NORMALIZED.json"
    checked = dict(normalized, **{DIRECT_PRIVATE_PREFIX: pin(report)})
    verify_direct_private_prefix(checked, selected=selected)
    save(proof, checked)
    return normalized, pin(proof)


def verify_initial_packer(program, proof):
    if pin(proof["path"]) != proof:
        raise ValueError("Original private initialization packer proof changed")
    prepared = read(proof["path"])
    parent = prepared["original_program"]
    if pin(parent["path"]) != parent:
        raise ValueError("Original initialization packer parent changed")
    selected = initial_packer_ports(read(parent["path"]))
    dependencies = verify_direct_private_prefix(prepared, selected=selected)
    actual = {mod["image"]["binary_id"]: mod for mod in program["modules"]}
    for mod in prepared["modules"]:
        binary = mod["image"]["binary_id"]
        if binary in selected and actual.get(binary) != mod:
            raise ValueError("Original private initialization packer changed during linking")
    return (proof, *dependencies)


def _literal_creator_modules(program):
    return {recipe["source_module"]["image"]["binary_id"]
            for recipe in program["initializers"].values() if "literal_module_proof" in recipe}


def direct_private_prefix_ports(program):
    """Select a complete original physical input scope from sealed Direct metadata."""
    from .optimization import original_direct_dense_window_scope, original_direct_window_modules

    schedule = program["variant_schedule"]
    if (program["schema"] != "experimental_compact_training_program_variants_v3"
            or schedule["startup"] or len(schedule["cycle"]) != 1
            or any(key in program for key in ("terminal_evaluation", "evaluation_schedule",
                "checkpoint_schedule", "input_window_variants", "geometry_variants"))
            or not original_direct_dense_window_scope(program)):
        return {}
    from functools import cache

    active = {op["binary_id"] for block in program["blocks"].values()
              for op in block if op["kind"] == "submit"}
    windows = original_direct_window_modules(program)
    modules = {row["image"]["binary_id"]: row["metadata"] for row in program["modules"]}

    @cache
    def metadata(path, checksum):
        if pin(path)["sha256"] != checksum:
            raise ValueError("Direct normalization compiler metadata changed")
        return read(path)

    def document(binary):
        item = modules[binary]
        return metadata(item["path"], item["sha256"])

    selected, targets = {}, {}
    literal_modules = _literal_creator_modules(program)
    for bid in sorted(active):
        rows, _ = select(document(bid), preserve_literal_roots=bid in literal_modules)
        if rows:
            selected[bid] = [row["port"] for row in rows]
            targets.update({(bid, 0, row["port"]): row["target"]["desc"] for row in rows})
    if not windows or not windows <= selected.keys() or any(selected[bid] != [0] for bid in windows):
        return {}
    # The original packed reader can be omitted only where the exact same
    # external Tile32 tensor already exists. Keep other conversion chains
    # and split layouts under their original owners.
    layouts = {row["label"]: (row["binary_id"], row["program"], row["port"]) for row in program["layouts"]}
    seen = set()
    initialized = {}
    cycle, = schedule["cycle"]
    blocks = ("initialization", "first", cycle["block"], "finalization")
    if set(program["blocks"]) != set(blocks):
        return {}

    def outputs(op):
        if op["kind"] == "submit":
            return [row["desc"] for row in document(op["binary_id"])["programs"][op["program"]]["outputs"]]
        if op["kind"] == "toLayout":
            return [targets.get(layouts[op["layout"]])]
        return [op] * len(op["outputs"])

    cycle_outputs = {cell: (op["kind"], descriptor)
                     for op in program["blocks"][cycle["block"]]
                     for cell, descriptor in zip(op["outputs"], outputs(op), strict=True)}
    first_exit = {}
    for block in blocks:
        owners = initialized if block == "initialization" else initialized.copy()
        if block == cycle["block"]:
            entry, steady = ({row["destination"]: row for row in cycle[mode]}
                             for mode in ("entry_bindings", "bindings"))
            for cell in entry.keys() | steady.keys():
                first = entry.get(cell, {"kind": "cell", "source": cell})
                repeat = steady.get(cell, {"kind": "cell", "source": cell})
                if first["kind"] == repeat["kind"] == "cell":
                    incoming = first_exit.get(first["source"])
                    recurring = cycle_outputs.get(repeat["source"], initialized.get(repeat["source"]))
                    if incoming is not None and incoming == recurring:
                        owners[cell] = incoming
                        continue
                owners.pop(cell, None)
        for op in program["blocks"][block]:
            kind = op["kind"]
            if kind == "toLayout":
                layout = layouts[op["layout"]]
                target = targets.get(layout)
                if target is not None:
                    incoming = owners.get(op["inputs"][0])
                    if op["retain_option"] != 1 or incoming is None:
                        return {}
                    producer_kind, descriptor = incoming
                    host = (producer_kind in ("create_owned_host", "create_borrowed_host")
                            and descriptor["data_type_enum"] == 2 and descriptor["itemsize"] == 2
                            and descriptor["shape"] == target["shape"])
                    device = producer_kind == "submit" and descriptor == target
                    if not (device or host and layout[0] not in windows):
                        return {}
                    seen.add(layout)
            if kind == "submit" and op["program"] == 0:
                for port in selected.get(op["binary_id"], ()):
                    incoming = owners.get(op["inputs"][port])
                    target_key = op["binary_id"], op["program"], port
                    if incoming is None or incoming[1] != targets[target_key]:
                        return {}
                    # An already tiled compiled producer can supply this port
                    # directly. Its exact descriptor was checked above.
                    seen.add(target_key)
            for cell, descriptor in zip(op["outputs"], outputs(op), strict=True):
                owners[cell] = kind, descriptor
        if block == "first":
            first_exit = owners
    if seen != targets.keys() or shared_layout_conflicts(program, selected, targets=targets):
        return {}
    return selected


def _postlink_ports(program, metal_root, *, binaries=None, preserve_literal_roots=False):
    """Find the original input conversions on the finished recurring graph."""
    cycle, = program["variant_schedule"]["cycle"]
    recurring = {op["binary_id"] for op in program["blocks"][cycle["block"]]
                 if op["kind"] == "submit"}
    active = {op["binary_id"] for block in program["blocks"].values()
              for op in block if op["kind"] == "submit"}
    proposed, targets = {}, {}
    literal = _literal_creator_modules(program) if preserve_literal_roots else set()
    for module in program["modules"]:
        bid = module["image"]["binary_id"]
        if bid not in active or binaries is not None and bid not in binaries:
            continue
        metadata = module["metadata"]
        if pin(metadata["path"]) != metadata:
            raise ValueError("Postlink normalization metadata changed")
        rows, _ = select(read(metadata["path"]), preserve_literal_roots=bid in literal)
        if rows:
            proposed[bid] = [row["port"] for row in rows]
            targets.update({(bid, 0, row["port"]): row["target"]["desc"] for row in rows})
    if not recurring.intersection(proposed):
        return {}
    blocked = shared_layout_conflicts(program, proposed, targets=targets, trusted_metal_root=metal_root)
    selected = {bid: [port for port in ports if (bid, 0, port) not in blocked]
                for bid, ports in proposed.items()}
    return {bid: ports for bid, ports in selected.items() if ports}


def _postlink_concat_candidates(program, source_root):
    from .tiled_concat import literal_matches, qualified_matches

    tiled = {row["image"]["binary_id"] for row, has_device, _ in qualified_matches(program, source_root)
             if not has_device}
    literal = {row["image"]["binary_id"] for row, has_device in literal_matches(program, source_root)
               if not has_device}
    return tiled, literal - tiled


def original_loss_compaction_prefix_ports(program, metal_root=None, *, include_independent=False):
    """Reuse the original private vocabulary handoff on independently proved callers."""
    from .bf16_loss_layout import _caller_proof, _compact_port

    variants = program["variant_schedule"]
    if (program.get("original_frozen_static_upload_order") is not True
            or variants["startup"] or len(variants["cycle"]) != 1
            or any(key in program for key in (
                "terminal_evaluation", "evaluation_schedule", "checkpoint_schedule", "input_window_variants",
                "geometry_variants"))):
        return {}
    catalog_path = Path(__file__).parent / "resources/normalization/original-v3-contracts.json"
    catalog = read(catalog_path)
    contracts = {contract: ports for scope in catalog["original_complete_normalization_scopes"]
                 if scope.get("whole_plan_selector") is True
                 for contract, ports in scope["module_contracts"].items()}
    metadata = {row["image"]["binary_id"]: read(row["metadata"]["path"]) for row in program["modules"]}
    selected = {}
    for binary, document in metadata.items():
        if len(document["programs"]) != 1:
            continue
        proof = _compact_port(document["programs"][0])
        if proof is None:
            continue
        port, = proof["ports"]
        if (contracts.get(original_private_input_contract(document)) == [port["port"]]
                and _caller_proof(program, metadata, binary, proof)):
            selected[binary] = [port["port"]]
    if not selected or _postlink_ports(program, metal_root, binaries=selected) != selected:
        return {}
    if not include_independent:
        return selected
    candidates = dict(selected)
    for binary, document in metadata.items():
        expected = contracts.get(original_private_input_contract(document))
        if expected is not None and [row["port"] for row in select(document)[0]] == expected:
            candidates[binary] = expected
    compatible = _postlink_ports(program, metal_root, binaries=candidates)
    if any(compatible.get(binary) != ports for binary, ports in selected.items()):
        return selected
    return {binary: ports for binary, ports in compatible.items() if candidates[binary] == ports}


def _independent_frozen_ports(program, metal_root, *, selected):
    if "original_packed_window_transport" not in program or not selected:
        return {}
    candidates = original_loss_compaction_prefix_ports(program, metal_root, include_independent=True)
    combined = {**candidates, **selected}
    if _postlink_ports(program, metal_root, binaries=combined) != combined:
        return {}
    return {binary: ports for binary, ports in candidates.items() if binary not in selected}


def _independent_tiled_activation_ports(program, metal_root, selected):
    from .bf16_activation_layout import select as activation_sites

    candidates = {binary: [proof["port"]]
                  for binary, proof in activation_sites(program).items()}
    if not candidates or candidates.keys() & selected.keys():
        return {}
    combined = {**selected, **candidates}
    if _postlink_ports(program, metal_root, binaries=combined, preserve_literal_roots=True) != combined:
        return {}
    return candidates


def prepare_postlink_private_prefix(program, *, directory, profile):
    """Preserve the settled numerical link before restoring its private ABI."""
    from tt_finetune.runtime.native_threefry_inputs import DIRECT_SINGLE_PHASE_CONTRACT

    from .optimization import original_pass_root
    from .source_prefix_initialization import DIRECT_STREAMED_PASS
    from .stochastic_attention import restore_normalized_rng, verified_packed_rng_windows

    lanes = () if profile is None else profile["devices"]
    composition = program.get("original_optimization_composition")
    schedule = program["variant_schedule"]
    existing_abi = program.get("module_ABI_extension")
    if (len(lanes) != 1 or composition is None or POSTLINK_PRIVATE_PREFIX in program
            or (existing_abi is not None
                and existing_abi != {"kind": "normalized_private_inputs", "version": 1})
            or not program.get("original_finite_streamed_reset_horizon")
            or schedule["startup"] or len(schedule["cycle"]) != 1):
        return program
    if pin(composition["path"]) != composition:
        raise ValueError("Postlink normalization lost its verified optimizer")
    linked = read(composition["path"])
    passes = {row["pass_name"] for row in linked["selections"]}
    metal_root = lanes[0]["metal_root"]
    loss_ports = original_loss_compaction_prefix_ports(program, metal_root)
    original = program
    packed_ports = {}
    if existing_abi is None or (loss_ports and DIRECT_PRIVATE_PREFIX not in program):
        program, packed_ports = _bind_packed_reader_snapshot_pool(program, metal_root, loss_ports=loss_ports)
    shared_values = {"original_FP32_layout_flow", "original_shared_backward_value_reuse"} <= passes
    packed_single_phase = (
        program.get("original_compiled_threefry_inputs", {}).get("contract") == DIRECT_SINGLE_PHASE_CONTRACT
        and "experimental_sfpu_rng_program" not in program
        and {"original_packed_window_before_layout", "original_FP32_layout_flow",
             "original_outer_layout_generation_reuse"} <= passes
        and verified_packed_rng_windows(program, linked)
    )
    if not (shared_values or packed_single_phase or loss_ports or packed_ports):
        return program
    source_root = original_pass_root()
    concat_scope = None
    if not (loss_ports or packed_ports or packed_single_phase) and DIRECT_STREAMED_PASS not in passes:
        tiled, literal = _postlink_concat_candidates(program, source_root)
        concat_scope = tiled | literal
        if not concat_scope:
            return program
    if existing_abi is not None and ((concat_scope is None and not loss_ports) or DIRECT_PRIVATE_PREFIX in program):
        # A completed normalization can compose with a disjoint concat
        # prefix. Other cases still use their original single-prefix path.
        return program
    extended_reader = False
    if loss_ports:
        selected = {**loss_ports, **packed_ports}
        independent = _independent_frozen_ports(program, metal_root, selected=selected)
        selected.update(independent)
    else:
        selected = packed_ports or _postlink_ports(program, metal_root, binaries=concat_scope)
        if selected and not packed_ports and concat_scope is None and existing_abi is None:
            program, packed_ports = _bind_packed_reader_snapshot_pool(
                program, metal_root, full_prefix=selected)
            if packed_ports:
                selected = packed_ports
                extended_reader = True
    if not selected:
        return program
    existing_guards = set(program.get("incoming_BF16_guard_layout_labels", ()))
    if any(row["binary_id"] in selected and row["label"] in existing_guards for row in program["layouts"]):
        return original
    activation = _independent_tiled_activation_ports(program, metal_root, selected)
    selected.update(activation)
    normalized = normalize_private_inputs(program, directory=directory, only_modules=selected,
                                          trusted_metal_root=metal_root,
                                          preserve_literal_roots=bool(activation))
    report = directory / "RESULT.json"
    if {str(bid): ports for bid, ports in selected.items()} != read(report)["selected_ports_by_binary"]:
        # The original normalizer may decline an atomic group of ABI changes.
        if loss_ports or packed_ports:
            raise ValueError("Original qualified private handoff changed")
        return program
    normalized[DIRECT_PRIVATE_PREFIX] = pin(report)
    verify_direct_private_prefix(normalized, selected=selected)
    output = directory / "NORMALIZED.json"
    save(output, normalized)
    proof = dict(program=pin(output), metal_root=metal_root)
    if activation:
        from . import bf16_activation_layout, compiled_tensor_effects

        proof["tiled_activation_ports"] = {
            "selected": {str(binary): ports for binary, ports in activation.items()},
            "sources": [pin(bf16_activation_layout.__file__), pin(compiled_tensor_effects.__file__)],
        }
    if extended_reader:
        proof["initialized_reader_extension"] = True
    if packed_ports:
        proof["packed_state_reader_snapshot_cells"] = program["experimental_owned_forward"][DIRECT_PHI_SNAPSHOT_CELLS]
    if loss_ports:
        proof["original_loss_compaction_ports"] = {str(key): ports for key, ports in loss_ports.items()}
        proof["original_loss_compaction_catalog"] = pin(
            Path(__file__).parent / "resources/normalization/original-v3-contracts.json")
        if independent:
            proof["original_independent_frozen_input_ports"] = {
                str(binary): ports for binary, ports in independent.items()
            }
    if concat_scope is not None:
        from .launch import sdk_library_directories
        from .optimization import OriginalOptimizationPipeline
        from .tiled_concat import literal_matches, qualified_matches, restore, restore_literal
        import os

        tiled &= set(selected)
        literal &= set(selected)
        linked_tiled = {row["image"]["binary_id"] for row, has_device, _ in qualified_matches(normalized, source_root)
                        if has_device}
        linked_literal = {row["image"]["binary_id"] for row, has_device in literal_matches(normalized, source_root)
                          if has_device}
        if not (tiled <= linked_tiled and literal <= linked_literal):
            return program
        environment = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join(sdk_library_directories(profile)))
        if tiled:
            pipeline = OriginalOptimizationPipeline(source_root=source_root,
                directory=directory / "original-tiled-concat", environment=environment)
            receipt = restore(pipeline, normalized, binaries=tiled)
            if receipt is None:
                raise ValueError("Original postlink tiled concat lost its qualified replacement")
            proof["tiled_concat"] = pin(receipt)
        if literal:
            pipeline = OriginalOptimizationPipeline(source_root=source_root,
                directory=directory / "original-literal-concat", environment=environment)
            binding = pipeline._binding(normalized, "input")
            normalized, _, receipt = restore_literal(pipeline, normalized, binding, binaries=literal)
            if receipt is None:
                raise ValueError("Original postlink literal concat lost its qualified replacement")
            proof["literal_concat"] = dict(receipt=pin(receipt), binding=pin(binding))
    if packed_single_phase:
        if not verified_packed_rng_windows(normalized, linked):
            return original
        normalized, receipt = restore_normalized_rng(
            normalized, source_root=source_root, directory=directory / "original-standalone-rng", profile=profile)
        if receipt is not None:
            proof["standalone_rng"] = receipt
    return dict(normalized, **{POSTLINK_PRIVATE_PREFIX: proof})


def verify_postlink_private_prefix(program):
    """Restore the verified linker projection and retain all later safety policy."""
    proof = program[POSTLINK_PRIVATE_PREFIX]
    output = proof["program"]
    if pin(output["path"]) != output:
        raise ValueError("Postlink normalized program changed")
    normalized = read(output["path"])
    identity = normalized["original_program"]
    if pin(identity["path"]) != identity:
        raise ValueError("Postlink normalization parent changed")
    parent = read(identity["path"])
    literal = proof.get("literal_concat")
    tiled = proof.get("tiled_concat")
    binaries = None
    if tiled is not None or literal is not None:
        from .optimization import checked_reference, original_pass_root
        from .tiled_concat import verify_postlink_literal, verify_postlink_tiled

        source_root = original_pass_root()
        tiled_candidates, literal_candidates = _postlink_concat_candidates(parent, source_root)
        binaries = tiled_candidates | literal_candidates
    loss_ports = {}
    if "original_loss_compaction_ports" in proof:
        catalog = Path(__file__).parent / "resources/normalization/original-v3-contracts.json"
        if pin(catalog) != proof["original_loss_compaction_catalog"]:
            raise ValueError("Original vocabulary compaction contract catalog changed")
        loss_ports = original_loss_compaction_prefix_ports(parent, proof["metal_root"])
        if {str(key): ports for key, ports in loss_ports.items()} != proof["original_loss_compaction_ports"]:
            raise ValueError("Original vocabulary compaction ownership changed")
    packed_snapshots = proof.get("packed_state_reader_snapshot_cells")
    extended_reader = "initialized_reader_extension" in proof
    if extended_reader and (proof["initialized_reader_extension"] is not True or not packed_snapshots
                            or loss_ports or binaries is not None):
        raise ValueError("Invalid initialized reader snapshot scope")
    if packed_snapshots is not None:
        before = dict(parent, experimental_owned_forward=dict(parent["experimental_owned_forward"]))
        for key, value in (
                (DIRECT_PHI_SNAPSHOT_CELLS, packed_snapshots),
                ("preallocate_persistent_state_phi_snapshots", True)):
            if before["experimental_owned_forward"].pop(key) != value:
                raise ValueError("Original packed reader snapshot pool changed")
        candidate, packed_ports = _bind_packed_reader_snapshot_pool(
            before, proof["metal_root"], loss_ports=loss_ports,
            full_prefix=_postlink_ports(before, proof["metal_root"]) if extended_reader else None)
        if not packed_ports or candidate != parent:
            raise ValueError("Original packed reader snapshot pool no longer applies")
        selected = {**loss_ports, **packed_ports}
    else:
        selected = loss_ports or _postlink_ports(parent, proof["metal_root"], binaries=binaries)
    if "original_independent_frozen_input_ports" in proof:
        independent = _independent_frozen_ports(parent, proof["metal_root"], selected=selected)
        if (not loss_ports or not independent
                or {str(binary): ports for binary, ports in independent.items()}
                    != proof["original_independent_frozen_input_ports"]):
            raise ValueError("Original independent frozen input ownership changed")
        selected.update(independent)
    activation = proof.get("tiled_activation_ports")
    if activation is not None:
        from . import bf16_activation_layout, compiled_tensor_effects

        ports = _independent_tiled_activation_ports(parent, proof["metal_root"], selected)
        if (not ports or {str(binary): spec for binary, spec in ports.items()} != activation["selected"]
                or activation["sources"] != [pin(bf16_activation_layout.__file__), pin(compiled_tensor_effects.__file__)]):
            raise ValueError("Original normalized BF16 activation ports changed")
        selected.update(ports)
    dependencies = verify_direct_private_prefix(normalized, selected=selected)
    if activation is not None:
        dependencies = (*dependencies, *activation["sources"])
    if "original_loss_compaction_catalog" in proof:
        dependencies = (*dependencies, proof["original_loss_compaction_catalog"])
    if literal is not None:
        literal_binding = read(checked_reference(literal["binding"])["path"])
        literal_parent = read(checked_reference(literal_binding["program"])["path"])
        if tiled is None and literal_parent != normalized:
            raise ValueError("Original literal concat changed its normalized parent")
        program, link_dependencies = verify_postlink_literal(
            program, literal_parent, receipt=literal["receipt"], normalized_binding=literal["binding"],
            binaries=literal_candidates & set(selected), source_root=source_root)
        dependencies = (*dependencies, *link_dependencies)
    if tiled is not None:
        program, link_dependencies = verify_postlink_tiled(program, normalized, receipt=tiled,
            binaries=tiled_candidates & set(selected), source_root=source_root)
        dependencies = (*dependencies, *link_dependencies)
    if "standalone_rng" in proof:
        from .stochastic_attention import verify_normalized_rng

        program, link_dependencies = verify_normalized_rng(program, normalized, proof["standalone_rng"])
        dependencies = (*dependencies, *link_dependencies)
    restored = dict(program)
    del restored[POSTLINK_PRIVATE_PREFIX]
    for key in normalized.keys() | parent.keys():
        if normalized.get(key) == parent.get(key):
            continue
        if program.get(key) != normalized.get(key):
            raise ValueError("Postlink normalization output changed: " + key)
        if key in parent:
            restored[key] = parent[key]
        else:
            del restored[key]
    labels = set(normalized["incoming_BF16_guard_layout_labels"])
    before = [row for row in normalized["layouts"] if row["label"] in labels]
    after = [row for row in program["layouts"] if row["label"] in labels]
    if before != after:
        raise ValueError("Postlink normalization lost a guarded caller layout")
    for name, block in normalized["blocks"].items():
        def guards(ops):
            return [op for op in ops if op["kind"] == "toLayout" and op["layout"] in labels]

        if guards(block) != guards(program["blocks"][name]):
            raise ValueError("Postlink normalization changed a guarded conversion")
    if packed_snapshots is not None:
        owner = dict(restored["experimental_owned_forward"])
        if (owner.pop(DIRECT_PHI_SNAPSHOT_CELLS) != packed_snapshots
                or owner.pop("preallocate_persistent_state_phi_snapshots") is not True):
            raise ValueError("Original packed reader lost its snapshot owners")
        restored["experimental_owned_forward"] = owner
    return restored, (output, *dependencies)


def verify_direct_private_prefix(program, *, linked=None, selected=None):
    """Bind the original lossless prefix and every unchanged BF16 guard endpoint."""
    from .optimization import original_direct_window_modules

    identity = program[DIRECT_PRIVATE_PREFIX]
    if pin(identity["path"]) != identity:
        raise ValueError("Direct normalization proof changed")
    report = read(identity["path"])
    parent_identity = program["original_program"]
    if (report["parent"] != parent_identity or pin(parent_identity["path"]) != parent_identity
            or report["status"] != "ORIGINAL_NORMALIZED_PREPARATION_HOST_READY;NATIVE_TRAINING_PENDING"):
        raise ValueError("Direct normalization lost its raw compiler input")
    parent = read(parent_identity["path"])
    postlink = selected is not None
    if selected is None:
        selected = direct_private_prefix_ports(parent)
        if not selected:
            selected = direct_prepacked_private_prefix_ports(parent, report.get("trusted_metal_root"))
            postlink = bool(selected)
    if not selected or {str(key): ports for key, ports in selected.items()} != report["selected_ports_by_binary"]:
        raise ValueError("Direct normalization did not select the complete typed scope")
    for key in ("blocks", "layouts", "initializers", "ports", "variant_schedule",
                "direct_placement_scope", "direct_physical_boundaries"):
        if parent[key] != program[key]:
            raise ValueError("Direct input normalization changed " + key)
    proofs = {}
    for item in program["ABI_variant_proofs"]:
        if pin(item["path"]) != item:
            raise ValueError("Direct normalization variant proof changed")
        proof = read(item["path"])
        proofs[proof["variant"]["sha256"]] = (item, proof)
    old = {row["image"]["binary_id"]: row for row in parent["modules"]}
    dependencies = [identity, parent_identity, report["factory"], *(item for item, _ in proofs.values())]
    if [row["image"]["binary_id"] for row in program["modules"]] != list(old):
        raise ValueError("Direct normalization changed caller Binary roles")
    verified_variants = {}
    for module in program["modules"]:
        bid = module["image"]["binary_id"]
        replacement = proofs.get(module["image"]["sha256"])
        if bid not in selected:
            if module != old[bid]:
                raise ValueError("Direct normalization changed an unselected image")
            continue
        if replacement is None:
            raise ValueError("Direct normalization prefix lacks its literal compiled bytes")
        item, evidence = replacement
        if postlink:
            if (module["image"] != dict(binary_id=bid, **evidence["variant"])
                    or module["metadata"] != evidence["expected_metadata"]):
                raise ValueError("Postlink normalization changed an emitted variant")
            if item["sha256"] not in verified_variants:
                verified_variants[item["sha256"]] = verify_prefix(module, item)
            ancestor = verified_variants[item["sha256"]]
            original = dict(ancestor, image=dict(ancestor["image"], binary_id=bid))
        else:
            original = verify_prefix(module, item)
        expected = old[bid]
        if postlink and original != expected:
            # Several independently owned instances can share generated bytes.
            # Verify each instance's own files even if its variant was emitted once.
            for field in ("image", "metadata"):
                pinned = expected[field]
                artifact = pin(pinned["path"])
                if (artifact["sha256"] != pinned["sha256"]
                        or dict(original[field], path=artifact["path"]) != pinned):
                    raise ValueError("Postlink normalization changed a compiled instance: " + field)
                dependencies.append(artifact)
        elif original != expected:
            raise ValueError("Direct normalization prefix differs from the original compiled bytes")
        if sorted(row["port"] for row in evidence["selected_ports"]) != selected[bid]:
            raise ValueError("Direct normalization changed the checked input ports")
        dependencies.extend(evidence[key] for key in (
            "original", "original_metadata", "variant", "expected_metadata", "full_decoded_metadata",
            "factory", "normalization_qualification"))
        dependencies.extend(item for row in evidence["selected_ports"] for item in row["normalizer"].values())
    if not postlink and original_direct_window_modules(program):
        raise ValueError("A non-normalized original packed-window role remains")
    guards = {row["label"]: row for row in program["layouts"]
              if row["program"] == 0 and row["port"] in selected.get(row["binary_id"], ())}
    all_guards = set(guards) | set(parent.get("incoming_BF16_guard_layout_labels", ()))
    if (not guards or [row["label"] for row in program["layouts"] if row["label"] in all_guards]
            != program["incoming_BF16_guard_layout_labels"]):
        raise ValueError("Direct normalization lost its original BF16 layout guards")
    if linked is not None:
        for key in (DIRECT_PRIVATE_PREFIX, "incoming_BF16_guard_layout_labels", "module_ABI_extension",
                    "normalization_word_map_sha256", "original_numerical_payloads_modified",
                    "new_transport_payloads", "module_private_copy_normalization",
                    "external_toLayout_APIs_and_retention_semantics_preserved"):
            if linked[key] != program[key]:
                raise ValueError("Direct normalizer guard changed during linking: " + key)
        layouts = {row["label"]: row for row in linked["layouts"]}
        modules = {row["image"]["binary_id"]: row for row in linked["modules"]}
        from functools import cache

        @cache
        def descriptor(binary, index, port):
            item = modules[binary]["metadata"]
            if pin(item["path"]) != item:
                raise ValueError("Linked Direct normalization guard metadata changed")
            return read(item["path"])["programs"][index]["inputs"][port]["desc"]

        for label, row in guards.items():
            if layouts.get(label) != row:
                raise ValueError("Direct normalizer guard changed its caller mapping")
            memory = descriptor(row["binary_id"], row["program"], row["port"])["layout"]["memory_desc"]
            if (memory["data_type"] != "BFloat16" or memory["storage_type"] != "Device"
                    or memory["tile_shape"] != {"x": 32, "y": 32}):
                raise ValueError("Direct normalizer guard has a different tiled BF16 contract")
        for block, events in program["blocks"].items():
            for before, after in zip(events, linked["blocks"][block], strict=True):
                if before["kind"] == "toLayout" and before["layout"] in guards:
                    if (after["kind"], after["layout"], after["outputs"], after["retain_option"]) != (
                            before["kind"], before["layout"], before["outputs"], before["retain_option"]):
                        raise ValueError("Direct linker removed a proved BF16 boundary")
    return tuple({item["path"]: item for item in dependencies}.values())


def resources(directory):
    """Verify the original helper/word-domain artifacts before preparation."""
    root = Path(__file__).parent/'resources/normalization'
    manifest = read(root/'manifest.json')
    assert manifest['schema'] == 'ORIGINAL_NATIVE_PRIVATE_INPUT_NORMALIZATION_RESOURCES_V1'
    for name, item in manifest['files'].items():
        path = root/name
        assert Path(name).name == name and path.stat().st_size == item['bytes']
        assert sha(path) == item['sha256'], ('NORMALIZER_RESOURCE_CHANGED', name)
    proof = read(root/'qualification.json')
    assert proof['normalizer_word_mismatches'] == 0
    assert proof['all65536_words_observed_and_compared']
    assert proof['normalization_idempotent_on_entire_word_domain']
    assert sha(root/'word-map.bin') == proof['actual_original_layout_word_map']['sha256']
    component = read(root/'component-qualification.json')
    assert component['status'] == 'NORMALIZED_LINKED_MODULE_ORIGINAL_WORDS_AND_PRIVATE_OWNERSHIP_PASS'
    assert component['outputs_exact_after_external_source_overwrites']
    assert component['outputs_valid_after_input_wrappers_released']
    from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource
    sdk = NativeRuntimeSource.packaged().manifest()
    runtime, = [v for v in sdk['files'] if v['root'] == 'runtime_root'
                and v['path'] == 'lib64/libTTMLIRRuntime.so']
    assert runtime['sha256'] == manifest['qualified_sdk_runtime_sha256']
    import tt_finetune
    package = Path(tt_finetune.__file__).resolve().parent
    assert sha(package/'kernels/tt_lang_typed_head_words.py') == manifest['reader_writer_owner_sha256']
    assert sha(package/'kernels/cpp/dense_column_permutation_writer.cpp') == manifest['writer_sha256']
    # Wheel installers need not preserve executable permission on data files.
    # Copy exact original tools into the owned preparation output, never modify
    # an installed prefix or invoke a development-tree executable.
    tools = Path(directory)/'host-tools'
    tools.mkdir()
    for name in ('prefix-linker', 'port-relinker', 'flatc'):
        target = tools/name
        shutil.copy2(root/name, target)
        target.chmod(0o755)
        assert sha(target) == manifest['files'][name]['sha256']
    return root, tools, manifest


def shared_layout_conflicts(program, proposed_ports, *, targets=None, trusted_metal_root=None):
    """Keep a directly shared device wrapper's producer and submit ABIs compatible."""
    proposed = {(binary, 0, port) for binary, ports in proposed_ports.items() for port in ports}
    if not proposed:
        return set()
    layouts = {row['label']: (row['binary_id'], row['program'], row['port'])
               for row in program['layouts']}
    edges = set()
    producer_retain = collections.defaultdict(set)
    blocks = program['blocks']
    visited = set()

    def execute(name, state):
        visited.add(name)
        for event in blocks[name]:
            if event['kind'] == 'submit':
                for index, cell in enumerate(event['inputs']):
                    consumer = (event['binary_id'], event['program'], index)
                    for owner in state.get(cell, ()):
                        if owner != consumer and (owner in proposed or consumer in proposed):
                            edges.add((owner, consumer))
            for cell in event['outputs']:
                if event['kind'] == 'toLayout':
                    owner = layouts[event['layout']]
                    state[cell] = frozenset((owner,))
                    producer_retain[owner].add(event.get('retain_option'))
                else:
                    state.pop(cell, None)

    def bind(state, bindings):
        # A phi reads all inputs before it reassigns any destinations.
        assignments = [(row['destination'], state.get(row['source']) if row['kind'] == 'cell' else None)
                       for row in bindings]
        for cell, owners in assignments:
            if owners:
                state[cell] = owners
            else:
                state.pop(cell, None)

    terminal = program.get('terminal_evaluation', {})
    evaluation = program.get('evaluation_schedule', {})
    terminal_blocks = [f['block'] for f in terminal.get('frames', ())]
    if evaluation.get('terminal_evaluation_enabled', True):
        terminal_blocks.extend(dict.fromkeys(s['block'] for s in evaluation.get('sites', ())
                                             if s['block'].startswith('terminal_evaluation_')))

    def finish(state, bindings, block):
        tail = state.copy()
        bind(tail, bindings)
        alternate = terminal.get('additional_recordings', {}).get(block)
        observations = ([row['block'] for row in alternate['frames']] if alternate is not None
                        else terminal_blocks if terminal.get('entry_body', block) == block else ())
        if observations:
            # Event evaluation enters through the completed generation's final
            # bindings. Legacy terminal evaluation may carry its own entry phi.
            if alternate is None and 'entry_bindings' in terminal:
                evaluated = state.copy()
                bind(evaluated, terminal['entry_bindings'])
            else:
                evaluated = tail.copy()
            for name in observations:
                execute(name, evaluated)
            if 'finalization' in blocks:
                execute('finalization', evaluated)
        if 'finalization' in blocks:
            execute('finalization', tail)

    state = {}
    for name in ('initialization', 'initial_evaluation', 'first'):
        if name in blocks:
            execute(name, state)
    schedule = program.get('variant_schedule')
    if schedule:
        startup, cycle = schedule['startup'], schedule['cycle']
        finals = schedule.get('startup_final_bindings_by_step', {})
        if '1' in finals:
            finish(state, finals['1'], 'first')
        for step, row in enumerate(startup, start=2):
            bind(state, row.get('entry_bindings', row['bindings']))
            execute(row['block'], state)
            if str(step) in finals:
                finish(state, finals[str(step)], row['block'])
        finish(state, schedule['startup_final_bindings'], startup[-1]['block'] if startup else 'first')
    else:
        finish(state, program.get('first_step_final_bindings', ()), 'first')
        cycle = [dict(block='body', entry_bindings=program.get('first_bindings', ()),
                      bindings=program.get('steady_bindings', ()), final_bindings=program.get('final_bindings', ())
                      )] if 'body' in blocks else []

    def traverse(state, entry):
        for row in cycle:
            bind(state, row.get('entry_bindings', row['bindings']) if entry else row['bindings'])
            execute(row['block'], state)
            finish(state, row['final_bindings'], row['block'])

    if cycle:
        traverse(state, True)
        while True:
            # A carried wrapper may advance through several parallel bindings before use.
            after = state.copy()
            traverse(after, False)
            for cell, owners in state.items():
                after[cell] = after.get(cell, frozenset()) | owners
            if state == after:
                break
            state = after
    for name in blocks.keys() - visited:
        execute(name, {})

    # Compare physical descriptors (including dtype, placement, sharding, logical
    # shape and tile geometry), never an assumed layout for an unselected port.
    metadata = {m['image']['binary_id']: m['metadata'] for m in program['modules']}
    fixed_inputs = {}
    conversion_targets = {}
    if targets is None:
        targets = {}
        for binary in proposed_ports:
            item = metadata[binary]
            assert pin(item['path']) == item
            rows, _ = select(read(item['path']))
            for row in rows:
                targets[binary, 0, row['port']] = row['target']['desc']

    def fixed_program(binary, index):
        item = metadata[binary]
        assert pin(item['path']) == item
        return read(item['path'])['programs'][index]

    def effective_descriptor(port):
        if port in proposed:
            return targets[port]
        binary, index, input_port = port
        key = (binary, index)
        if key not in fixed_inputs:
            fixed_inputs[key] = [tensor['desc'] for tensor in fixed_program(*key)['inputs']]
        return fixed_inputs[key][input_port]

    def receives_tile(consumer, descriptor):
        binary, index, port = consumer
        key = (binary, index)
        if key not in conversion_targets:
            receiver = fixed_program(binary, index)
            rows, _ = row_to_tile_ports(receiver)
            conversion_targets[key] = {
                row['port']: row['target']['desc'] for row in rows
                if receiver['operations'][row['conversion']]['type'].get('memcfg')
                == row['target']['desc']['layout']['memory_desc']['memory_config']
            }
        # The pinned SDK's ToLayout operates on the actual runtime tensor.
        # Only the explicit conversion and non-forced retirement may see the
        # incoming wrapper. Leave the receiver's compiled program unchanged.
        return conversion_targets[key].get(port) == descriptor

    # The previous-state snapshot of an in-place optimizer update can be
    # materialized by its layout round trip. Keep that copy if changing a
    # private input would make the entire chain alias the old state bank.
    boundaries = program.get('direct_physical_boundaries', {})
    destinations = boundaries.get('optimizer_destination_cells', {})
    terminal_states = boundaries.get('terminal_optimizer_cells', {})
    protected_copies = set()
    from .original_bounded_state_transfer import PAGED_STATE_PAIR

    paged_state_pair = program.get(PAGED_STATE_PAIR)
    approved_snapshots = program.get('experimental_owned_forward', {}).get(DIRECT_PHI_SNAPSHOT_CELLS)
    if approved_snapshots and (
            program['experimental_owned_forward'].get('preallocate_persistent_state_phi_snapshots') is not True
            or approved_snapshots != direct_packed_phi_snapshot_cells(program)):
        raise ValueError('Original optimizer snapshot pool differs from the compiled recurrence')
    if destinations and terminal_states and not approved_snapshots:
        from .direct_placement import state_lanes

        state_cells = {cell for value in terminal_states.values() for cell in state_lanes(value)}
        for row in cycle:
            name = row['block']
            destinations_at_entry = set(state_lanes(destinations[name]))
            writers = {cell: op for op in blocks[name] for cell in op['outputs']}
            for binding in row['bindings']:
                if binding['kind'] != 'cell' or binding['destination'] not in destinations_at_entry:
                    continue
                source = binding['source']
                chain = []
                seen = set()
                while (source not in state_cells and source not in seen
                       and source in writers and writers[source]['kind'] == 'toLayout'):
                    seen.add(source)
                    op = writers[source]
                    chain.append(layouts[op['layout']])
                    source, = op['inputs']
                if source not in state_cells or not chain:
                    continue
                if paged_state_pair and source == terminal_states['first']:
                    # Only the paired recurring destination can alias the
                    # first body's terminal bank. The bounded runtime proves
                    # and schedules that permutation before launch.
                    continue
                state_descriptor = effective_descriptor(chain[0])
                if not all(effective_descriptor(port) == state_descriptor for port in chain):
                    continue
                for port in chain:
                    if port in proposed:
                        binary, index, input_port = port
                        original = fixed_program(binary, index)['inputs'][input_port]['desc']
                        if original != state_descriptor:
                            protected_copies.add(port)

    proposed.difference_update(protected_copies)
    targets = {port: descriptor for port, descriptor in targets.items() if port in proposed}
    neighbors = collections.defaultdict(set)
    blocked = protected_copies.copy()
    mismatches = []
    for left, right in sorted(edges):
        if left not in proposed and right not in proposed:
            continue
        if left in proposed and right in proposed:
            neighbors[left].add(right)
            neighbors[right].add(left)
        left_descriptor = effective_descriptor(left)
        if left_descriptor != effective_descriptor(right):
            mismatches.append((left, right))
            blocked.update(port for port in (left, right) if port in proposed)
    # Select the intact source-compatible composition or keep the existing
    # strict shared-wrapper planner. Avoid hybridizing an unresolved graph.
    if (program['schema'] in ('experimental_compact_training_program_variants_v3',
                              'experimental_compact_iteration_program_v4')
            and mismatches and all(left in proposed and right not in proposed
                         and producer_retain[left] == {1}
                         and receives_tile(right, effective_descriptor(left))
                         for left, right in mismatches)):
        converted_ports = collections.defaultdict(dict)
        for left, (binary, index, port) in mismatches:
            converted_ports[binary, index][port] = effective_descriptor(left)
        effects = {module: converted_input_effects(fixed_program(*module), incoming,
                                                   trusted_metal_root=trusted_metal_root)
                   for module, incoming in converted_ports.items()}
        if all(effect is not None for effect in effects.values()) and shared_layout_ownership(
                program, metadata, mismatches, targets=targets, effects=effects):
            return protected_copies
    queue = list(blocked)
    while queue:
        port = queue.pop()
        for neighbor in neighbors[port] - blocked:
            blocked.add(neighbor)
            queue.append(neighbor)
    return blocked


def converted_input_effects(program, incoming, *, trusted_metal_root=None):
    """Prove no write or escape when a receiver's tiled result can alias its input."""
    from .compiled_tensor_effects import generic_key, outputs, summarize, swiglu_contract
    from .rmsnorm_forward_effects import fused_rmsnorm_forward_effects

    candidate = copy.deepcopy(program)
    replacements = {candidate['inputs'][port]['global_id']: desc for port, desc in incoming.items()}
    for tensor in tensors(candidate):
        if tensor['global_id'] in replacements:
            tensor['desc'] = replacements[tensor['global_id']]
    known = {}
    for op in candidate['operations']:
        name, values = op['type_type'], op['type']
        if name != 'GenericOp':
            if name not in ('GetDeviceOp', 'DeallocateOp') and not outputs(op) and tuple(refs(values)):
                return None
            continue
        descriptor = dict(program=values['program'],
                          descriptors=[x['desc'] for x in values['io_tensors']],
                          additional_args=values.get('additional_args', ()),
                          additional_args_type=values.get('additional_args_type', ()))
        signature = hashlib.sha256(json.dumps(descriptor, sort_keys=True,
            separators=(',', ':')).encode()).hexdigest()
        # Original BF16 residual add. This pins the exact reader, compute,
        # writer, tensor descriptors, core placement, CBs and argument ABI.
        if signature == 'e813f82bd15854a5b271a997946dcb41e412c03506fe1197598fb1976b4ae416':
            effect = dict(reads=[0, 1], writes=[2], unused_ports=[])
        else:
            try:
                effect = swiglu_contract(op)
            except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                # A different emitted kernel has no original effect proof.
                effect = None
        if effect is None:
            effect = fused_rmsnorm_forward_effects(values, trusted_metal_root)
        if effect:
            known[generic_key(op)] = effect
    try:
        effect = summarize(candidate, known)
    except (AssertionError, KeyError, IndexError, ValueError):
        return None
    protected = {('arg', port) for port in incoming}
    if effect['writes'] & protected or any(origin & protected for origin in effect['results']):
        return None
    return effect


def shared_layout_ownership(program, metadata, mismatches, *, targets, effects):
    """Recheck actual aliases, updates and terminal bindings with original effects."""
    from .original_optimizer_loader import original_source

    from .original_linear_metadata_lifetimes import suffix_keeps
    from .outer_layout_proof import indexed_caller
    from .compiled_tensor_effects import instantiate
    ExactCallerValues = original_module('exact_caller_values_5967').ExactCallerValues

    blocks = program['blocks']
    schedule = program['variant_schedule']
    if (schedule['startup'] or len(schedule['cycle']) != 1
            or any(program.get(key) for key in ('terminal_evaluation', 'evaluation_schedule',
                'geometry_variants', 'input_window_variants', 'source_execution_variants'))):
        return False
    cycle, = schedule['cycle']
    body = cycle['block']
    if blocks.keys() - {'initialization', 'first', 'finalization', 'body', body}:
        return False
    if 'body' in blocks and blocks['body'] != blocks[body]:
        return False

    allowed = collections.defaultdict(set)
    for left, right in mismatches:
        allowed[right].add(left)
    producers = {left for left, _ in mismatches}
    layouts = {row['label']: (row['binary_id'], row['program'], row['port'])
               for row in program['layouts']}
    docs = {}
    for bid, item in metadata.items():
        assert pin(item['path']) == item
        docs[bid] = read(item['path'])
    authority = original_source('prepare_outer_layout_generation_reuse10668')
    try:
        solver = indexed_caller(ExactCallerValues, authority) if authority else ExactCallerValues
        caller = solver(program, docs)
        caller.effects.update(effects)
        for label, owner in layouts.items():
            if owner in targets:
                caller.layouts[label] = targets[owner]['layout']['memory_desc']
        protected, converted = set(), {}
        received = set()
        overwrites = {}
        for left, data in docs.items():
            for index, root in enumerate(data['programs']):
                if not root.get('private', False):
                    sites = complete_destination_overwrites(root)
                    if sites:
                        overwrites[left, index] = sites

        pins = set(program['bootstrap_cache_input_cells_retained_through_device_close'])

        def prior_cells(live, bindings):
            assignments = {row['destination']: row for row in bindings}
            return (live - assignments.keys()) | {assignments[cell]['source']
                for cell in live & assignments.keys() if assignments[cell]['kind'] == 'cell'}

        def entry_cells(block, tail):
            return set(suffix_keeps(blocks[block], tail, pins, (), {0})[0])

        first_finish = schedule['startup_final_bindings']
        steady_finish = cycle['final_bindings']
        terminal_cells = entry_cells('finalization', set())
        body_tail = prior_cells(terminal_cells, steady_finish)
        while True:
            steady_live = entry_cells(body, body_tail)
            expanded = body_tail | prior_cells(steady_live, cycle['bindings'])
            if expanded == body_tail:
                break
            body_tail = expanded
        tails = {'first': prior_cells(terminal_cells, first_finish)
            | prior_cells(steady_live, cycle['entry_bindings']), body: body_tail}
        live_after = {}
        for block, tail in tails.items():
            events = blocks[block]
            queries = {i + 1 for i, op in enumerate(events)
                       if op['kind'] == 'submit' and (op['binary_id'], op['program']) in overwrites}
            live_after[block] = suffix_keeps(events, tail, pins, (), queries)

        def replaces_dead_values(key, args, outputs, hit, scope):
            replacement = overwrites.get(key, ())
            for port in range(len(args)):
                if not (args[port] & hit):
                    continue
                if port not in replacement or any(
                        args[port] & other for i, other in enumerate(args) if i != port):
                    return False
            _, block, index = scope
            after = live_after.get(block, {}).get(index + 1)
            return after is not None and all(not (caller.origins.get(cell, set()) & hit)
                for cell in after if cell not in outputs)

        def walk(block, epoch):
            for index, event in enumerate(blocks[block]):
                scope = (epoch, block, index)
                args = [caller.origins[cell] for cell in event['inputs']]
                kind = event['kind']
                if kind == 'submit':
                    key = (event['binary_id'], event['program'])
                    effect = caller.effects[key]
                    hit = protected & instantiate(effect['writes'], args, scope)
                    if hit:
                        if not replaces_dead_values(key, args, event['outputs'], hit, scope):
                            return False
                        protected.difference_update(hit)
                    if key in effects:
                        for i, origins in enumerate(args):
                            accepted = allowed.get((*key, i))
                            if accepted is None:
                                continue
                            actual = {converted[token] for token in origins if token in converted}
                            if not actual or actual - accepted:
                                return False
                            received.update((producer, (*key, i)) for producer in actual)
                        if any(protected & instantiate(row, args, scope) for row in effect['results']):
                            return False
                caller.execute(event, scope)
                if kind == 'toLayout' and layouts[event['layout']] in producers:
                    owner = ('outer_layout', scope)
                    out, = event['outputs']
                    if not args[0]:
                        return False
                    origins = caller.origins[out]
                    if owner not in origins:
                        # A retained HOST-to-device transfer owns its device
                        # backing independently of the borrowed HOST buffer.
                        created = ('HOST_device', scope)
                        if (origins != {created}
                                or caller.layouts[event['layout']]['storage_type'] != 'Device'
                                or any(token[0] != 'HOST' for token in args[0])):
                            return False
                        owner = created
                    converted[owner] = layouts[event['layout']]
                    if owner[0] == 'outer_layout':
                        protected.update(args[0])
                    protected.add(owner)
            return True

        def steady_signature():
            # These equivalence classes preserve all origin intersections,
            # protected reads, conversion sources and HOST creation effects.
            groups = collections.defaultdict(list)
            for cell in sorted(steady_live):
                for token in caller.origins[cell]:
                    groups[token].append(cell)
            return frozenset((token[0] == 'HOST', token in protected, converted.get(token), tuple(cells))
                             for token, cells in groups.items())

        def check_finish(bindings, epoch):
            # Finishing is a separate permitted branch of the same live state.
            saved = caller.values, caller.origins, caller.serial, protected.copy(), converted.copy()
            caller.values = caller.values.copy()
            caller.origins = type(caller.origins)()
            caller.origins.update(saved[1].items())
            try:
                caller.bind(bindings, epoch)
                return walk('finalization', epoch)
            finally:
                caller.values, caller.origins, caller.serial = saved[:3]
                protected.clear()
                protected.update(saved[3])
                converted.clear()
                converted.update(saved[4])

        if not (walk('initialization', 0) and walk('first', 1) and check_finish(first_finish, 1)):
            return False
        caller.bind(cycle['entry_bindings'], 2)
        ownership = steady_signature()
        if not (walk(body, 2) and check_finish(steady_finish, 2)):
            return False
        caller.bind(cycle['bindings'], 3)
        if steady_signature() != ownership:
            return False
        return received == set(mismatches)
    except (AssertionError, IndexError, KeyError, TypeError, ValueError):
        return False


def complete_destination_overwrites(program):
    """Recognize original full writers that replace a published destination before its first read."""
    contract = original_module('full_word_value_contracts_5964').contract

    inputs = {tensor['global_id']: port for port, tensor in enumerate(program['inputs'])}
    returned = {value['global_id'] for value in program['outputs']}
    untouched = inputs.keys() & returned
    replacements = set()
    for op in program['operations']:
        current = untouched & set(refs(op['type']))
        untouched.difference_update(current)
        if current and op['type_type'] == 'GenericOp':
            known = contract(op)
            if known and known.get('source_bound_deterministic_full_physical_write'):
                io = op['type']['io_tensors']
                writers = {io[i]['global_id'] for i in known['writes']}
                readers = {io[i]['global_id'] for i in known['reads']}
                replacements.update(inputs[value] for value in current & (writers - readers))
        if not untouched:
            break
    return replacements


def prepare_factory(program_path, out, resource_root, tools, shapes):
    """Build only the geometries selected for the actual serialized prefix variants."""
    out = Path(out).resolve()
    out.mkdir()
    parents = [pin(program_path)]
    authority = resource_root/'body.json'
    numerical = read(authority)
    config, body = numerical['config'], numerical['numerical_body']
    assert config['fp32_dest_acc_en'] is False and config['math_approx_mode'] is False
    template = resource_root/'template.json'
    original = read(template)
    original_descriptor = original['programs'][0]['operations'][0]['type']['program']
    prefix = original_descriptor['kernels'][1]['source'].split('void kernel_main()', 1)[0]
    assert original_descriptor['kernels'][1]['config'] == config
    binding = dict(raw_BFBS=pin(resource_root/'schema.bfbs'), flatc=pin(tools/'flatc'))
    from tt_finetune.kernels.tt_lang_typed_head_words import TypedHeadWordsPlan
    rows = []
    for s in sorted(shapes):
        shape = list(s)
        jobs = math.prod(s)//1024
        per = math.ceil(jobs/110)
        assert 0 < jobs < 2**32 and math.prod(s) % 1024 == 0
        transport = TypedHeadWordsPlan(1, 1, math.prod(s[:-1]), s[-1], False, 'bfloat16').program()
        assert transport['core_range'] == dict(start=[0, 0], end=[10, 9])
        assert sum(x['total_size'] for x in transport['cb_configs']) == 10240
        doc = copy.deepcopy(original)
        program = doc['programs'][0]
        for ref in tensors(program):
            ref['desc']['shape'] = shape
            ref['desc']['local_shape'] = shape
        descriptor = program['operations'][0]['type']['program']
        descriptor['kernels'][0]['source'] = transport['kernels'][0]['cpp_source']
        writer = transport['kernels'][2]['cpp_source']
        marker = 'CircularBuffer outgoing(get_compile_time_arg_val(0));'
        assert writer.count(marker) == 1
        descriptor['kernels'][2]['source'] = writer.replace(marker, 'CircularBuffer outgoing(get_compile_time_arg_val(1));')
        code = prefix + '''void kernel_main() {
  constexpr uint32_t v4=0;
  const uint32_t node=get_absolute_logical_y()*11+get_absolute_logical_x();
  CircularBuffer input(get_compile_time_arg_val(0));
  CircularBuffer output(get_compile_time_arg_val(1));
  for(uint32_t local=0;local<@PER@u;++local){
    const uint32_t job=node*@PER@u+local;
    if(job>=@JOBS@u)continue;
    input.wait_front(1);output.reserve_back(1);
@BODY@
    output.push_back(1);input.pop_front(1);
  }
}
'''
        descriptor['kernels'][1]['source'] = code.replace('@PER@', str(per)).replace('@JOBS@', str(jobs)).replace('@BODY@', body)
        assert descriptor['kernels'][1]['config'] == config
        assert descriptor['cbs'] == original_descriptor['cbs']
        label = 'shape-' + 'x'.join(map(str, s))
        path = out/(label + '.json')
        save(path, doc)
        subprocess.run([str(tools/'flatc'), '--binary', '--strict-json', '--size-prefixed',
            '-o', str(out), str(resource_root/'schema.bfbs'), str(path)], capture_output=True, check=True)
        image = path.with_suffix('.ttnn')
        subprocess.run([str(tools/'port-relinker'), str(image), 'verify'], capture_output=True, check=True)
        rows.append(dict(shape=shape, tiles=jobs, static_jobs_per_core=per,
            normalize=dict(image=pin(image), metadata=pin(path)), L1_CB_requested_bytes_per_core=10240))
    result = out/'FACTORY_001.json'
    save(result, dict(status='GENERIC_NORMALIZER_SHAPES_HOST_READY_TRAINING_PENDING', rows=rows,
        numerical_body_authority=pin(authority), template=pin(template), runtime_schema=binding,
        producer=pin(__file__), source_runs=parents, same_BLOCK_assignment_on_all_three_RISCs=True,
        unchanged_compute_body_and_precision=True, device_qualification='PENDING_WHOLE_TRAINING_STRICT5',
        no_model_name_routing=True, trace_replay=False))
    return result


def build(out, image, metadata, factory, ports, tools, resource_root, *, preserve_literal_roots=False):
    """Original lossless prefix composition; filesystem locations relocated."""
    out = Path(out).resolve()
    out.mkdir()
    proof_path = resource_root/'qualification.json'
    proof = read(proof_path)
    assert proof['normalizer_word_mismatches'] == 0 and proof['all65536_words_observed_and_compared']
    assert proof['normalization_idempotent_on_entire_word_domain']
    assert sha(image['path']) == image['sha256'] and pin(metadata['path']) == metadata
    doc = read(metadata['path'])
    program = doc['programs'][0]
    admitted, _ = select(doc, preserve_literal_roots=preserve_literal_roots)
    byport = {x['port']:x for x in admitted}
    assert ports and len(ports) == len(set(ports)) and set(ports) <= set(byport)
    copies = read(factory)['rows']
    selected = []
    for port in sorted(ports):
        row = copy.deepcopy(byport[port])
        found = [x for x in copies if x['shape'] == row['shape']]
        assert len(found) == 1, 'physical shape has no compatible normalizer artifact'
        row['normalizer'] = found[0]['normalize']
        for key in ('image', 'metadata'):
            assert pin(row['normalizer'][key]['path']) == row['normalizer'][key]
        selected.append(row)
    def ids(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k == 'global_id':
                    yield v
                else:
                    yield from ids(v)
        elif isinstance(x, list):
            for v in x:
                yield from ids(v)
    device_id = max(ids(program)) + 1
    assert 0 < device_id < 2**32
    tool = tools/'prefix-linker'
    variant = out/'normalized-inputs.ttnn'
    command = [str(tool), str(resource_root/'schema.bfbs'), image['path'], str(variant), str(device_id)]
    for row in selected:
        command.extend([str(row['port']), row['normalizer']['image']['path']])
    run = subprocess.run(command, capture_output=True, text=True)
    (out/'relink.log').write_text(run.stdout + run.stderr)
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    assert result['all_original_bytes_preserved'] and result['no_original_math_table_reencoding']
    raw = variant.read_bytes()
    original = Path(image['path']).read_bytes()
    assert raw[result['original_payload_offset']:] == original
    subprocess.run([str(tools/'flatc'), '--json', '--strict-json', '--defaults-json', '--size-prefixed',
        '-o', str(out), str(resource_root/'schema.bfbs'), '--', str(variant)], capture_output=True, check=True)
    actual = read(variant.with_suffix('.json'))
    new = actual['programs'][0]
    retained = doc['programs'][1:]
    _verify_retained_roots(actual['programs'][1:], retained)
    assert len(new['operations']) == len(program['operations']) + len(selected) + 1
    assert new['outputs'] == program['outputs'] and new['operations'][0]['type_type'] == 'GetDeviceOp'
    assert new['operations'][0]['type']['out']['global_id'] == device_id
    for row in result['retained_original_operation_addresses']:
        assert program['operations'][row['old_index']] == new['operations'][row['new_index']], 'retained numerical operation metadata differs'
    for row in selected:
        expected = copy.deepcopy(row['input'])
        expected['desc'] = copy.deepcopy(row['target']['desc'])
        assert new['inputs'][row['port']] == expected
    expected = {k:new[k] for k in ('name', 'inputs', 'outputs', 'operations')}
    expected['private'] = new.get('private', False)
    save(out/'PUBLIC_EXPECTED_METADATA_001.json', dict(schema_hash=doc['schema_hash'], programs=[expected, *retained],
        original_runtime_metadata_ancestry=metadata))
    save(out/'VARIANT_001.json', dict(status='LOSSLESS_NORMALIZED_PREFIX_HOST_STRUCTURAL_PASS_DEVICE_PENDING',
        original=image, original_metadata=metadata, variant=pin(variant),
        expected_metadata=pin(out/'PUBLIC_EXPECTED_METADATA_001.json'), full_decoded_metadata=pin(variant.with_suffix('.json')),
        original_payload_offset=result['original_payload_offset'], link_result=result, selected_ports=selected,
        fresh_device_id=device_id, tool=pin(tool), tool_source=pin(resource_root/'prefix-linker.cpp'),
        producer=pin(__file__), factory=pin(factory), selector=pin(__file__), normalization_qualification=pin(proof_path),
        incoming_adapter_dtype_must_be_BF16_or_preserve_original_narrowing_phase=True,
        no_original_math_payload_reencoding=True, new_private_allocations_and_transport_payloads=True,
        external_toLayout_APIs_and_retention_preserved=True, trace_replay=False, no_model_or_performance_acceptance=True,
        preserved_literal_roots=len(retained)))
    return out/'VARIANT_001.json'


def _verify_retained_roots(decoded, retained):
    assert len(decoded) == len(retained)
    for actual, original in zip(decoded, retained, strict=True):
        assert {key: actual[key] for key in original} == original, 'Retained literal program root changed'


def admit_prepacked_reader_snapshots(program, eligible, targets, blocked, metal_root):
    """Offer verified snapshot storage when a fixed packed reader needs its old state."""
    from .ownership import reserve_fixed_optimizer_snapshots

    if not blocked or not _direct_prepacked_initializer(program):
        return program, blocked
    initial = program['direct_physical_boundaries']['initial_optimizer_cell']
    labels = {op['layout'] for op in program['blocks']['first']
              if op['kind'] == 'toLayout' and op['inputs'] == [initial]}
    readers = {(row['binary_id'], row['program'], row['port']) for row in program['layouts']
               if row['label'] in labels}
    if not blocked.intersection(readers):
        return program, blocked

    initialized = {cell for op in program['blocks']['initialization'] for cell in op['outputs']}
    roots = direct_packed_phi_snapshot_cells(program, initialized_owners=initialized)
    if not roots:
        return program, blocked
    owner = dict(optimizer_state_cells=sorted([initial, *roots]), **{DIRECT_PHI_SNAPSHOT_CELLS: roots})
    candidate = dict(program, experimental_owned_forward=owner)
    reserve_fixed_optimizer_snapshots(candidate)
    if owner.get('preallocate_persistent_state_phi_snapshots') is not True:
        return program, blocked
    checked = shared_layout_conflicts(candidate, eligible, targets=targets, trusted_metal_root=metal_root)
    # Only reclaim initialized packed readers whose blocker is removed by the
    # two proven snapshots. All other wrapper and mutation decisions must agree.
    if checked < blocked and (blocked - checked) <= readers:
        return candidate, checked
    return program, blocked


def normalize_private_inputs(program, *, directory, source_result=None, preserve_original_transports=False,
                             only_modules=None, trusted_metal_root=None, preserve_literal_roots=False,
                             offer_prepacked_snapshots=False):
    """Original whole-plan normalization, preserving distinct runtime caches."""
    from .device_templates import remap_scopes, validate_scopes
    validate_scopes(program)
    directory = Path(directory)
    directory.mkdir()
    resource_root, tools, _ = resources(directory)
    source_path = directory/'BEFORE_NORMALIZATION.json'
    save(source_path, program)
    used = {x['binary_id'] for block in program['blocks'].values() for x in block if x['kind'] == 'submit'}
    if only_modules is not None:
        used.intersection_update(only_modules)
    eligible, targets = {}, {}
    rejected = collections.Counter()
    literal_modules = _literal_creator_modules(program) if preserve_literal_roots else set()
    for mod in program['modules']:
        image, metadata = mod['image'], mod['metadata']
        bid = image['binary_id']
        if bid not in used:
            continue
        assert sha(image['path']) == image['sha256'] and pin(metadata['path']) == metadata
        document = read(metadata['path'])
        if preserve_original_transports and original_transport_image(document):
            rejected['unchanged_original_transport_image_preserved'] += 1
            continue
        rows, why = select(document, preserve_literal_roots=bid in literal_modules)
        rejected.update(why)
        if rows:
            eligible[bid] = {row['port']: tuple(row['shape']) for row in rows}
            targets.update({(bid, 0, row['port']): row['target']['desc'] for row in rows})
    assert eligible, 'No original private input normalization ports'
    blocked = shared_layout_conflicts(program, eligible, targets=targets,
                                      trusted_metal_root=trusted_metal_root)
    if offer_prepacked_snapshots:
        candidate, blocked = admit_prepacked_reader_snapshots(program, eligible, targets, blocked, trusted_metal_root)
        if candidate is not program:
            program = candidate
            source_path = directory/'BEFORE_NORMALIZATION_WITH_SNAPSHOTS.json'
            save(source_path, program)
    for bid, _, port in blocked:
        del eligible[bid][port]
    if blocked:
        rejected['shared_wrapper_layout_conflict'] = len(blocked)
    shapes = {shape for ports in eligible.values() for shape in ports.values()}
    if not shapes:
        # The v4 device-template runtime requires a genuine normalized input
        # and its external BF16 guard; a raw program cannot claim that ABI.
        if program['schema'] == 'experimental_compact_iteration_program_v4':
            raise ValueError('No compatible normalized private input remains for the scoped device-template ABI')
        save(directory/'RESULT.json', dict(status='ORIGINAL_SHARED_INPUT_LAYOUTS_PRESERVED',
            parent=pin(source_path), unique_variants=0, changed_instances=0,
            selected_ports_by_binary={}, rejection_counts=dict(rejected)))
        return program
    factory = prepare_factory(source_path, directory/'factory', resource_root, tools, shapes)
    new = copy.deepcopy(program)
    selected, variants, proofs = {}, {}, []
    for mod in new['modules']:
        image, metadata = mod['image'], mod['metadata']
        bid = image['binary_id']
        ports = eligible.get(bid)
        if not ports:
            continue
        key = (image['sha256'], tuple(ports), sha(factory))
        if key not in variants:
            folder = directory/('variant-' + hashlib.sha256(json.dumps(key, separators=(',', ':')).encode()).hexdigest())
            variants[key] = build(folder, {k:image[k] for k in ('path', 'sha256')}, metadata, factory,
                                  list(key[1]), tools, resource_root,
                                  preserve_literal_roots=bid in literal_modules)
        path = variants[key]
        variant = read(path)
        assert variant['original']['sha256'] == image['sha256']
        assert [x['port'] for x in variant['selected_ports']] == list(key[1])
        mod['image'] = dict(binary_id=bid, **variant['variant'])
        mod['metadata'] = variant['expected_metadata']
        selected[bid] = set(key[1])
        proofs.append(pin(path))
    assert selected, 'No original private input normalization ports'
    old_guards = set(program.get('incoming_BF16_guard_layout_labels', ()))
    guards = [x['label'] for x in new['layouts'] if x['label'] in old_guards or
              (x['program'] == 0 and x['binary_id'] in selected and x['port'] in selected[x['binary_id']])]
    assert guards and len(guards) == len(set(guards))
    qualification = read(resource_root/'qualification.json')
    new.update(module_ABI_extension=dict(kind='normalized_private_inputs', version=1), numerical_images_modified=True,
        original_numerical_payloads_modified=False, new_transport_payloads=True, module_private_copy_normalization=True,
        normalization_word_map_sha256=qualification['actual_original_layout_word_map']['sha256'],
        normalization_qualification=pin(resource_root/'qualification.json'),
        ABI_variant_proofs=list({x['path']:x for x in (*program.get('ABI_variant_proofs', ()), *proofs)}.values()),
        original_program=pin(source_path),
        incoming_BF16_guard_layout_labels=guards, component_ownership_scope=pin(resource_root/'component-qualification.json'),
        external_toLayout_APIs_and_retention_semantics_preserved=True)
    if source_result is not None:
        new['experimental_exploratory_normalized_owned_binding'] = dict(
            contract='EXPLICIT_PERFORMANCE_ONLY_NORMALIZED_OWNED_V1',
            conservative_retention_upgrade_explicit=True, no_alias_or_early_retirement_credit=True,
            source_native5_diagnostic=source_result, source_reference_kind='CURRENT_NATIVE_CAPTURE',
            source_reference_diagnostic=source_result, final_independent_accuracy_and_physical_acceptance='PENDING;NOT_ACCEPTED')
    remap_scopes(program, new)
    assert new['blocks'] == program['blocks'] and new['layouts'] == program['layouts']
    assert new['all_submit_inputs_MAY_READ_WRITE'] and new['no_physical_alias_or_readonly_credit']
    save(directory/'RESULT.json', dict(status='ORIGINAL_NORMALIZED_PREPARATION_HOST_READY;NATIVE_TRAINING_PENDING',
        parent=pin(source_path), factory=pin(factory), unique_variants=len(variants), changed_instances=len(selected),
        selected_ports_by_binary={str(k):sorted(v) for k,v in selected.items()}, rejection_counts=dict(rejected),
        trusted_metal_root=trusted_metal_root,
        within_step_Binary_instances_preserved=True, no_numerical_or_physical_acceptance=True))
    return new


def verify_prefix(module, proof_pin):
    """Verify the original normalized ABI's literal numerical ancestry."""
    assert pin(proof_pin['path']) == proof_pin, 'Normalized prefix proof changed'
    proof = read(proof_pin['path'])
    assert proof['variant']['sha256'] == module['image']['sha256']
    assert proof['expected_metadata'] == module['metadata']
    for key in ('original', 'original_metadata', 'variant', 'expected_metadata', 'full_decoded_metadata',
                'factory', 'normalization_qualification'):
        assert pin(proof[key]['path']) == proof[key], ('Normalized prefix ancestor changed', key)
    offset = proof['original_payload_offset']
    assert type(offset) is int and offset > 0
    source = Path(proof['original']['path'])
    image = Path(module['image']['path'])
    assert image.stat().st_size == offset + source.stat().st_size
    with image.open('rb') as after, source.open('rb') as before:
        after.seek(offset)
        while block := before.read(1024*1024):
            assert after.read(len(block)) == block, 'Original normalized numerical payload changed'
    old = read(proof['original_metadata']['path'])
    after = read(module['metadata']['path'])
    full = read(proof['full_decoded_metadata']['path'])
    assert after['schema_hash'] == old['schema_hash']
    new, *retained = after['programs']
    original, *old_retained = old['programs']
    decoded, *decoded_retained = full['programs']
    assert len(retained) == proof.get('preserved_literal_roots', 0)
    assert retained == old_retained
    _verify_retained_roots(decoded_retained, old_retained)
    assert all(new[k] == decoded[k] for k in ('name', 'inputs', 'outputs', 'operations'))
    assert not new['private'] and not decoded.get('private', False)
    available = {row['port']:row for row in select(old, preserve_literal_roots=bool(retained))[0]}
    selected = proof['selected_ports']
    assert selected and len({r['port'] for r in selected}) == len(selected)
    removed = set()
    for row in selected:
        assert {k:v for k,v in row.items() if k != 'normalizer'} == available[row['port']]
        removed.update((row['conversion'], row['retirement']))
        expected = copy.deepcopy(row['input'])
        expected['desc'] = copy.deepcopy(row['target']['desc'])
        assert new['inputs'][row['port']] == expected
        for item in row['normalizer'].values():
            assert pin(item['path']) == item
    links = proof['link_result']['retained_original_operation_addresses']
    assert [r['old_index'] for r in links] == [i for i in range(len(original['operations'])) if i not in removed]
    for row in links:
        assert original['operations'][row['old_index']] == new['operations'][row['new_index']]
    assert len(new['operations']) == len(original['operations']) + len(selected) + 1
    assert new['outputs'] == original['outputs']
    assert new['operations'][0]['type_type'] == 'GetDeviceOp'
    assert proof['no_original_math_payload_reencoding'] and proof['link_result']['all_original_bytes_preserved']
    assert proof['link_result']['no_original_math_table_reencoding']
    qualification = read(proof['normalization_qualification']['path'])
    assert qualification['normalizer_word_mismatches'] == 0 and qualification['all65536_words_observed_and_compared']
    assert qualification['actual_original_layout_word_map']['sha256'] == 'b44c41edac24c39b0eb2897559e41280318429aaa1a99fa5727b20ae9e39ca68'
    return dict(image=dict(binary_id=module['image']['binary_id'], **proof['original']),
                metadata=proof['original_metadata'])
