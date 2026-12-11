"""Project the original packed AdamW child's external effects in one complete image.

The binding caller supplies the immutable module and manifest pins it obtained
during ordinary preparation. Returned signatures apply only to this module.
Keep runtime alias/lifetime checks and the original evolving-generation guard.
"""
import ast
import json
import inspect
from pathlib import Path
from types import SimpleNamespace

from tt_finetune.kernels.adamw_descriptor_bundle import (
    PHASE_ORDER, PHASE_TENSORS, load_exact_adamw_descriptor_bundle,
)
from tt_finetune.runtime.descriptor_provenance import adamw_owned_source_fingerprint
from tt_finetune.runtime.native_owner_families import sha
from tt_finetune.runtime.native_used_owner_census import artifact_programs, source_generic_census
from .original_optimizer_loader import original_module


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _read_pinned(pin):
    path = Path(pin['path'])
    require(sha(path) == pin['sha256'], f'Stale pin for {path.name}')
    return json.loads(path.read_bytes())


def authority_dependencies():
    """Freeze the catalog, SDK serializer, typed owners and their numerical evidence on cache hits."""
    import tt_finetune
    from tt_finetune._runtime_bootstrap import activate_bundled_runtime
    from tt_finetune.runtime import native_used_owner_census

    activate_bundled_runtime()
    from tt_torch.tt_lang import _serialize_compiled_operation

    package = Path(tt_finetune.__file__).resolve().parent
    catalog = package / '_resources/native_runtime/public_authorities/numerical_families/NUMERICAL_OWNER_FAMILIES.json'
    row, = (rule for rule in json.loads(catalog.read_bytes())['custom_operations']
            if rule.get('family') == 'ORIGINAL_SOURCE555_PACKED_ADAMW_PROGRAM_TABLES_V1')
    paths = {catalog: sha(catalog), Path(native_used_owner_census.__file__): sha(native_used_owner_census.__file__),
             Path(inspect.getsourcefile(_serialize_compiled_operation)): row['sdk_metadata_dependencies']['tt_torch/tt_lang.py']}
    for name in ('kernels/tt_lang_adamw_descriptor_owner.py', 'kernels/tt_lang_adamw_exact.py',
                 'kernels/adamw_descriptor_bundle.py', 'runtime/descriptor_provenance.py'):
        paths[package / name] = row['implementation_sources'][name]
    for record in row['independent_numerical_evidence']:
        paths[package / record['path']] = record['sha256']
    return [dict(path=str(path), sha256=digest) for path, digest in paths.items()]


def _typed_roles(serializer):
    import tt_finetune
    package = Path(tt_finetune.__file__).resolve().parent
    catalog = package / '_resources/native_runtime/public_authorities/numerical_families/NUMERICAL_OWNER_FAMILIES.json'
    rule, = (row for row in json.loads(catalog.read_bytes())['custom_operations']
             if row.get('family') == 'ORIGINAL_SOURCE555_PACKED_ADAMW_PROGRAM_TABLES_V1')
    require(rule['status'] == 'ACCEPTED_PARAMETERIZED_SOURCE_OWNER' and rule['independent_numerical_evidence'],
            'Typed packed AdamW authority missing')
    require(sha(inspect.getsourcefile(serializer)) == rule['sdk_metadata_dependencies']['tt_torch/tt_lang.py'],
            'Changed program-sequence serializer')
    def source(name):
        relative = f'kernels/{name}.py'
        path = package / relative
        require(sha(path) == rule['implementation_sources'][relative], f'Changed role source {name}')
        return ast.parse(path.read_bytes())
    remaps = [n for n in ast.walk(source('tt_lang_adamw_descriptor_owner')) if isinstance(n, ast.Call)
              and isinstance(n.func, ast.Attribute) and n.func.attr == 'remap'
              and isinstance(n.func.value, ast.Name) and n.func.value.id == 'bundle']
    remap, = remaps
    outer = ast.literal_eval(remap.args[0])
    roles = {}
    for function in ast.walk(source('tt_lang_adamw_exact')):
        if not isinstance(function, ast.FunctionDef) or function.name not in PHASE_ORDER:
            continue
        for decorator in function.decorator_list:
            if isinstance(decorator, ast.Call) and isinstance(decorator.func, ast.Name) and decorator.func.id == 'tt_lang_operation':
                argument, = (arg.value for arg in decorator.keywords if arg.arg == 'arg_roles')
                require(function.name not in roles, 'Ambiguous declared child role')
                roles[function.name] = ast.literal_eval(argument)
    require(set(roles) == set(PHASE_ORDER), 'Incomplete child role declarations')
    return outer, roles


def project_packed_optimizer_effects(module, *, manifest):
    generic_key = original_module('decoder_retention_effects_4068').generic_key
    """Return GenericOp effects in IO-position order for this complete, pinned image."""
    from tt_finetune._runtime_bootstrap import activate_bundled_runtime

    activate_bundled_runtime()
    from tt_torch.tt_lang import _serialize_compiled_operation

    descriptor = _read_pinned(manifest)
    require(descriptor.get('owned_source_sha256') == adamw_owned_source_fingerprint(), 'Stale owner source')
    bundle = load_exact_adamw_descriptor_bundle(Path(manifest['path']).parent)
    census = source_generic_census([module])
    meta = _read_pinned(module['metadata'])
    root, = meta['programs']
    ops = root['operations']
    expected = ['GetDeviceOp'] + ['EmptyOp'] * 3 + ['GenericOp'] * 4 + ['DeallocateOp'] * 10
    require(not root['private'] and [o['type_type'] for o in ops] == expected, 'Changed complete optimizer body')
    device = ops[0]['type']
    require(device['mesh'] == {'x':1,'y':1} and device['offset'] == {'x':0,'y':0} and device['chip_ids'] == [0],
            'Changed executable device mesh')
    public = list(reversed(root['inputs']))
    require(len(public) == 8 and root['outputs'] == [public[7]], 'Changed parent destination')
    scratch = [op['type']['out'] for op in ops[1:4]]
    operands = public + scratch
    require(len({v['global_id'] for v in operands}) == 11, 'Aliased child port IDs')
    rows, grad_rows = bundle.rows, bundle.rows + bundle.gradient_prefix_pages * 32
    short = all(port['desc']['shape'] == [32,32] for port in public[5:7])
    templates = [32, 32] if short else [4 * rows, rows]
    heights = [3*rows, grad_rows, 32, 32, 32, *templates, 3*rows, 4*rows, rows, rows]
    types = ['BFloat16','BFloat16','BFloat16','Float32','Float32','BFloat16','Float32','BFloat16','BFloat16','Float32','Float32']
    ports = [{'shape':[height,32], 'dtype':dtype, 'memory':'DRAM'} for height,dtype in zip(heights,types,strict=True)]
    for op, port in zip(ops[1:4],ports[8:],strict=True):
        data = op['type']
        require(data['shape'] == port['shape'] and data['dtype'] == port['dtype'] and data['layout'] == 'Tile'
                and data['memcfg'] == {'tensor_memory_layout':'Interleaved','buffer_type':'DRAM'}
                and data['device'] == ops[0]['type']['out'], 'Changed private tensor allocation')
    require(all(not op['type']['force'] for op in ops[8:]) and
            [op['type']['in'] for op in ops[8:]] == list(reversed(scratch)) + public[:7],
            'Changed retained output or release set')
    outer, roles = _typed_roles(_serialize_compiled_operation)
    children = bundle.remap(outer)
    private = [{'source_operand': src, 'memory':'clone'} for src in (5,6,6)]
    if short:
        for declaration, port in zip(private, ports[8:], strict=True):
            declaration.update(shape=port['shape'], data_format=port['dtype'], layout='tile')
    serialized = json.loads(_serialize_compiled_operation(SimpleNamespace(
        num_tensors=len(public), program_sequence=children, internal_tensors=private)))
    projected = artifact_programs(serialized,ports[:8])
    roles_by_child = {}
    for i, (phase, actual, predicted) in enumerate(zip(PHASE_ORDER, census, projected, strict=True), 4):
        op = ops[i]
        require(actual['program_index'] == 0 and actual['operation_index'] == i
                and op['type']['io_tensors'] == operands and actual['descriptor'] == predicted,
                f'Compiled {phase} differs from the complete typed program')
        key = generic_key(op)
        require(key not in roles_by_child, 'Ambiguous child signature')
        role_map = dict(zip(PHASE_TENSORS[phase], roles[phase], strict=True))
        require(set(role_map.values()) == {'in','out'}, 'Unsupported child role')
        reads = sorted(outer[name] for name, role in role_map.items() if role == 'in')
        writes = sorted(outer[name] for name, role in role_map.items() if role == 'out')
        roles_by_child[key] = {'reads':reads, 'writes':writes,
                               'unused_ports':sorted(set(range(len(operands))) - set(reads) - set(writes))}
    return roles_by_child
