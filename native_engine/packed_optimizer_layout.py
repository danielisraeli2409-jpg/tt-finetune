"""Bind original packed AdamW effects to a single plan's terminal calls."""

from .original_optimizer_loader import original_module
from types import FunctionType

from .optimization import checked_reference, read

MANIFEST = 'direct_packed_optimizer_descriptor_manifest'
NONALIAS = 'direct_packed_optimizer_nonalias'
CONTRACT = 'DIRECT_PACKED_OPTIMIZER_PHYSICAL_NONALIAS_V1'


def terminal_scope(program, pairs):
    """Require the original typed caller ports for every optimizer occurrence."""
    summarize = original_module('inspect_shared_backward_model_5829').summarize
    from .packed_optimizer_effects import project_packed_optimizer_effects

    owners = program['direct_physical_boundaries']
    terminals = owners['terminal_optimizer_cells']
    if not pairs or {pair['block'] for pair in pairs} != set(terminals):
        return None
    images = {m['image']['binary_id']: m for m in program['modules']}
    effects, bodies, sites = {}, {}, set()
    for body, terminal in terminals.items():
        body_pairs = [p for p in pairs if p['block'] == body]
        source_cells = {p['consumer_input'] for p in body_pairs}
        if len(source_cells) != 1:
            return None
        protected_source, = source_cells
        dst = owners['optimizer_destination_cells'][body]
        events = program['blocks'][body]
        calls = [(i, op) for i, op in enumerate(events) if op['kind'] == 'submit'
                 and op['outputs'] == [terminal] and dst in op['inputs']]
        if len(calls) != 1:
            return None
        i, op = calls[0]
        args = op['inputs']
        if len(args) != 8 or args[0] != dst or args.count(dst) != 1:
            return None
        src = args[-1]
        if src == dst or protected_source == dst or args.count(src) != 1:
            return None
        key = op['binary_id'], op['program']
        module = images[key[0]]
        if key not in effects:
            roles = project_packed_optimizer_effects(module, manifest=program[MANIFEST])
            root = read(checked_reference(module['metadata'])['path'])['programs'][key[1]]
            projected = summarize(root, roles)
            external = {w for w in projected['writes'] if w[0] == 'arg'}
            if projected['opaque'] or external != {('arg', 0)} or projected['results'] != [{('arg', 0)}]:
                raise ValueError('Projected optimizer destination does not own its only external write')
            effects[key] = roles
        leaders = sorted({(p['producer_event'], p['producer_cell']) for p in body_pairs})
        for producer, cell in leaders:
            event = events[producer]
            if (producer >= i or event['kind'] != 'toLayout' or event['retain_option'] != 1
                    or event['inputs'] != [protected_source] or event['outputs'] != [cell]):
                raise ValueError('Retained layout wrapper differs from compiler effect scope')
        sites.add((body, i))
        bodies[body] = dict(event=i, binary_id=key[0], program=key[1],
                            image_sha256=module['image']['sha256'], metadata_sha256=module['metadata']['sha256'],
                            source_port=len(args)-1, destination_port=0, source_cell=src, destination_cell=dst,
                            protected=[dict(event=index, cell=cell) for index, cell in leaders])
        if protected_source != src:
            bodies[body]['protected_source_cell'] = protected_source
    observed = {(body, i) for body, events in program['blocks'].items() for i, op in enumerate(events)
                if op['kind'] == 'submit' and (op['binary_id'], op['program']) in effects}
    if observed != sites:
        return None
    return dict(contract=CONTRACT, bodies=bodies), effects


def sealed_interval_scope(program, linked, selections):
    """Bind the selected compiled optimizer ports to the verified layout pass."""
    references = [row['packed_optimizer_layout_scope'] for row in selections
                  if row['pass_name'] == 'original_outer_layout_generation_reuse'
                  and 'packed_optimizer_layout_scope' in row]
    if len(references) != 1:
        raise ValueError('Packed optimizer checks lack the selected whole-block layout proof')
    scope = read(checked_reference(references[0])['path'])
    manifest = checked_reference(scope[MANIFEST])
    if any(value.get(MANIFEST) != manifest or value.get(NONALIAS) != scope[NONALIAS]
           for value in (program, linked)):
        raise ValueError('Packed optimizer physical checks differ from the original linker scope')
    return scope[NONALIAS]


def scope_guard(guard, typed):
    """Inject a checked per-image effect summary into a private original proof instance."""
    summarize = original_module('inspect_shared_backward_model_5829').summarize

    if typed is None:
        return guard
    _, effects = typed
    class ScopedCaller(guard.__globals__['ExactCallerValues']):
        def __init__(self, program, docs):
            super().__init__(program, docs)
            for key, roles in effects.items():
                if any(k in self.known and self.known[k] != v for k, v in roles.items()):
                    raise ValueError('Original AdamW writer conflicts with an existing effect certificate')
                self.effects[key] = summarize(docs[key[0]]['programs'][key[1]], self.known | roles)

    namespace = dict(guard.__globals__, ExactCallerValues=ScopedCaller)
    return FunctionType(guard.__code__, namespace, guard.__name__, guard.__defaults__, guard.__closure__)


def scoped_link_guard(guard, receipt):
    """Recompute all writer scopes in the original link subprocess for this program."""
    proof = read(checked_reference(receipt)['path'])
    previous = None
    def checked(program, docs, pairs, negative=False):
        nonlocal previous
        if previous is None or program is not previous[0] or pairs != previous[1]:
            typed = terminal_scope(program, pairs)
            if typed is None or typed[0] != proof[NONALIAS] or checked_reference(program[MANIFEST]) != proof[MANIFEST]:
                raise ValueError('Packed optimizer linker received a different writer scope')
            previous = (program, pairs, scope_guard(guard, typed))
        return previous[2](program, docs, pairs, negative)
    return checked
