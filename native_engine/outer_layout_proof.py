"""Index live storage aliases for the original HOST proofs."""
from collections import OrderedDict
from contextlib import nullcontext
from hashlib import file_digest, sha256
from inspect import getfile, getsource
from pathlib import Path
import json
import subprocess
import sys
from textwrap import dedent
from types import FunctionType


_ORIGIN_PROOF_SOURCES = {
    'caller_value_generations_5927.py': '5eed827f06d416fff5a250fa3e560e6e034e325e5bdb47eedd8a60ad921d3e25',
    'caller_mutation_value_graph_5977.py': '935499328cc3483c1752c77005d5b8eb4186468aa86d750543d2a8ce57bf147a',
    'exact_caller_values_5967.py': 'b6bd646bec8120d907230c6979cf0e0527270659fa54648931a16ddaa67357d5',
    'inspect_native_repeated_math10913.py': '2b2b6ee94dae3d1bb98718b2d61b9c162cfb3d92b1b6278093270fd17b48479e',
    'inspect_outer_layout_generation_reuse10912.py': '4944b5274fb5e220493c923dcfabdcf682fd6b1ce4d67b9c537a9da542304542',
    'inspect_repeated_outer_layout10667.py': '97ef2bce5d0d74e3c7cda20fec013634411ba1b56082dc642cd56a689999fbe5',
    'modular_shared_value_analysis_002.py': 'c13be1ab7076410677bb88f172bc4629f28eddbffafc1d13d56fa14bff1cfadb',
    'prepare_outer_layout_generation_reuse10668.py': 'e41a89b82bfc8c6d1248f92f5a336f582693b5fcfd052c7b33c3042ecdc30d45',
    'prepare_outer_layout_generation_reuse10914.py': '7a74f3bbc83f9e52a737bc143777acfc4c1a823c65b5cf1207b47124f497396e',
    'prepare_native_private_pure_reuse10918.py': '64ae5d6f7d8f8825fd130d571189da5bcce146dcd825f038967458a0fe95d4db',
    'prepare_exact_callsite_roles11049.py': '3088041943ae91ba313d37186032d24e2770bcacfc096124f6d8cef912a33777',
    'prepare_private_import_copies10749.py': '50c1bdcde23f8bcaa886ad89632bd0a92832cab4d182fe589f9f22eb752cf710',
    'prepare_private_import_copies11262.py': '2ae319d02abad43bbe6a90aba74398c573824f4df52937df777a7b19b9725cff',
}


def _known_origin_updates(authority, exact, original):
    # The index covers only assigned origin sets. The reviewed callers and
    # guards replace those sets or copy them, with no in-place mutation.
    for path in (authority, Path(getfile(exact)), Path(getfile(original))):
        expected = _ORIGIN_PROOF_SOURCES.get(path.name)
        if expected is None:
            return False
        with path.open('rb') as source:
            if file_digest(source, 'sha256').hexdigest() != expected:
                return False
    return True


class OriginCells(dict):
    """Answer an intersection query without scanning every live origin."""

    def __init__(self):
        super().__init__()
        self.cells_by_origin = {}

    def __setitem__(self, cell, origins):
        previous = self.get(cell, set())
        for origin in previous - origins:
            cells = self.cells_by_origin[origin]
            cells.remove(cell)
            if not cells:
                del self.cells_by_origin[origin]
        for origin in origins - previous:
            self.cells_by_origin.setdefault(origin, set()).add(cell)
        super().__setitem__(cell, origins)

    def update(self, rows):
        for cell, origins in rows:
            self[cell] = origins

    def intersecting_cells(self, writes):
        cells = set()
        for origin in writes:
            cells.update(self.cells_by_origin.get(origin, ()))
        return cells


def indexed_caller(exact, authority):
    """Use the same write set with the reviewed Original HOST proof sources."""
    if exact is None or len(exact.__bases__) != 1:
        return exact
    original, = exact.__bases__
    if not _known_origin_updates(authority, exact, original):
        return exact
    execute = original.execute
    source = dedent(getsource(execute))
    scan = (
        '        for cell, tokens in self.origins.items():\n'
        '            if tokens & writes:\n'
        "                self.values[cell] = digest(('unknown_written_generation', scope, self.values[cell]))"
    )
    if source.count(scan) != 1:
        # A changed proof implementation can always use its own exact scan.
        return exact
    query = (
        '        for cell in self.origins.intersecting_cells(writes):\n'
        "            self.values[cell] = digest(('unknown_written_generation', scope, self.values[cell]))"
    )
    scope = dict(execute.__globals__)
    exec(compile(source.replace(scan, query), __file__, 'exec'), scope)

    class IndexedCaller(original):
        def __init__(self, *args):
            super().__init__(*args)
            origins = OriginCells()
            origins.update(self.origins.items())
            self.origins = origins

        execute = scope['execute']

    class IndexedExactCaller(exact, IndexedCaller):
        pass

    return IndexedExactCaller


def indexed_guard(guard):
    """Bind one original proof to an index with exactly the same write set."""
    exact = guard.__globals__.get('ExactCallerValues')
    indexed = indexed_caller(exact, Path(getfile(guard)))
    if indexed is exact:
        return guard
    namespace = dict(guard.__globals__, ExactCallerValues=indexed)
    return FunctionType(guard.__code__, namespace, guard.__name__, guard.__defaults__, guard.__closure__)


def reuse_local_analysis(main, authority):
    """Reuse identical walks within the reviewed local-value proof."""
    proof = main.__globals__['plan_from_generations']
    graph = proof.__globals__['graph']
    analyser = Path(graph.__code__.co_filename)
    for path in (authority, analyser):
        with path.open('rb') as stream:
            if file_digest(stream, 'sha256').hexdigest() != _ORIGIN_PROOF_SOURCES.get(path.name):
                return main
    if proof.__code__.co_filename != str(analyser):
        return main

    proof_globals = dict(proof.__globals__)
    tensor_ids = proof_globals['tensor_ids']
    projection = Path(tensor_ids.__code__.co_filename)
    with projection.open('rb') as stream:
        signed_projection = file_digest(stream, 'sha256').hexdigest() == _ORIGIN_PROOF_SOURCES.get(projection.name)
    if signed_projection and graph.__globals__.get('tensor_ids') is tensor_ids:
        from native_engine.cached_destination_census import _reuse_metadata_projection

        # Both proofs only consume the IDs of immutable compiled operation
        # arguments. Generations, writes and pair decisions remain per use.
        cached_ids = _reuse_metadata_projection(tensor_ids)
        proof_globals['tensor_ids'] = cached_ids
        graph_globals = dict(graph.__globals__, tensor_ids=cached_ids)
        graph = FunctionType(graph.__code__, graph_globals, graph.__name__, graph.__defaults__, graph.__closure__)
        graph.__kwdefaults__ = proof.__globals__['graph'].__kwdefaults__

    by_scope = {scope: OrderedDict() for scope in ('producer', 'consumer')}

    def analyse(root, bound_cells, scope, *, overrides=None, prior_generic=None):
        # The original inspector finishes binding literal scalar words before
        # analysis. Module metadata and graph projections are read-only.
        # A nonempty Generic ledger requires a fresh walk.
        results = by_scope.get(scope)
        if results is None or prior_generic:
            return graph(root, bound_cells, scope, overrides=overrides, prior_generic=prior_generic)
        key = id(root), tuple(bound_cells), None if overrides is None else tuple(overrides.items())
        if key in results:
            results.move_to_end(key)
            return results[key][1]
        result = graph(root, bound_cells, scope, overrides=overrides, prior_generic=prior_generic)
        results[key] = (root, result)
        if len(results) > 64:
            results.popitem(last=False)
        return result

    namespace = dict(proof_globals, graph=analyse)
    cached = FunctionType(proof.__code__, namespace, proof.__name__, proof.__defaults__, proof.__closure__)
    globals_ = dict(main.__globals__, plan_from_generations=cached)
    return FunctionType(main.__code__, globals_, main.__name__, main.__defaults__, main.__closure__)


def literal_module_metadata(modules, read, helper=None, *, share_identical=False):
    """Load immutable compiled metadata and bind literal words where required."""
    documents = {}
    by_module = {}
    scalars_by_image = {}
    verified_paths = {}
    for binary_id, module in modules.items():
        metadata = module['metadata']
        image = module['image']
        image_key = image['path'], image['sha256']
        path = metadata['path']
        contents = None
        if share_identical:
            if path not in verified_paths:
                contents = Path(path).read_bytes()
                verified_paths[path] = sha256(contents).hexdigest()
            if verified_paths[path] != metadata['sha256']:
                raise ValueError("Original layout metadata identity changed")
        rows = ()
        if helper is not None:
            if image_key not in scalars_by_image:
                rows = json.loads(subprocess.check_output(
                    [helper['helper']['path'], image['path']], text=True))['rows']
                identity = json.dumps(rows, sort_keys=True) if share_identical else image_key
                scalars_by_image[image_key] = rows, identity
            rows, literal_identity = scalars_by_image[image_key]
        else:
            literal_identity = None
        key = (None if share_identical else path, metadata['sha256'], literal_identity)
        if key not in documents:
            document = read(path) if contents is None else json.loads(contents)
            for row in rows:
                operation = document['programs'][row['program']]['operations'][row['operation']]
                assert operation['type_type'] == row['kind']
                operation['type']['_exact_scalar_bits'] = {
                    name: value for name, value in row.items()
                    if name not in ('program', 'operation', 'kind', 'output')
                }
            documents[key] = document
        by_module[binary_id] = documents[key]
    return by_module


def reuse_layout_documents(exact_docs):
    """Keep the original layout proof's per-binary literal metadata."""
    authority = Path(getfile(exact_docs))
    with authority.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != _ORIGIN_PROOF_SOURCES.get(authority.name):
            return exact_docs
    scope = exact_docs.__globals__

    def documents(program):
        read, pin = scope['read'], scope['pin']
        helper = read(scope['M'] / 'literal-numeric-attributes-reader-5961' / 'BUILD.json')
        assert pin(helper['helper']['path']) == helper['helper']
        modules = {row['image']['binary_id']: row for row in program['modules']}
        return literal_module_metadata(modules, read, helper, share_identical=True)

    return documents


def write_census_report(path, report):
    """Write the original JSON without building an extra full-size string."""
    with path.open('x') as stream:
        json.dump(report, stream, indent=2)
        stream.write('\n')


def reuse_literal_module_metadata(main, authority):
    """Bind the reviewed caller proofs to shared metadata."""
    with authority.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != _ORIGIN_PROOF_SOURCES.get(authority.name):
            return main
    source = dedent(getsource(main))
    parse = ";docs={bid:read(x['metadata']['path'])for bid,x in mods.items()}"
    if authority.name == 'inspect_native_repeated_math10913.py':
        start = source.index('    for bid,mod in mods.items():\n')
        end = source.index('    state=ExactCallerValues', start)
        source = source[:start] + '    docs=literal_module_metadata(mods,read,helper)\n' + source[end:]
        source = source.replace(parse, '', 1)
        source = source.replace("a.output.open('x').write(json.dumps(report,indent=2)+'\\n')",
                                'write_census_report(a.output, report)', 1)
    else:
        source = source.replace(parse, ';docs=literal_module_metadata(mods,read)', 1)
        # The complete guard is written once and is read-only for the rest of
        # this invocation. Every patched module embeds that same receipt.
        proof = "    pp=a.output/'HOST_PROOF.json';pp.open('x').write(json.dumps(proof,indent=2)+'\\n')"
        assert source.count(proof) == 1
        source = source.replace('pin(pp)', 'proof_pin')
        source = source.replace(proof, proof + '\n    proof_pin=pin(pp)', 1)
        source = source.replace("    report=dict(status='LITERAL_MULTI_PRODUCER",
                                "    assert pin(pp)==proof_pin\n    report=dict(status='LITERAL_MULTI_PRODUCER", 1)
    namespace = dict(main.__globals__, literal_module_metadata=literal_module_metadata,
                     write_census_report=write_census_report)
    exec(compile(source, str(authority), 'exec'), namespace)
    return namespace[main.__name__]


def run_indexed_callsite_roles(main, authority):
    """Run the original role selection before loading its chosen proposals."""
    from native_engine.callsite_census import callsite_index, selected_callsite_pairs

    with authority.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != _ORIGIN_PROOF_SOURCES.get(authority.name):
            return main()
    source = dedent(getsource(main))
    source = source.replace('c=read(a.census);', 'c,offsets=callsite_index(a.census);', 1)
    source = source.replace('newc=copy.deepcopy(c);', "newc=dict(c);newc.pop('pairs');"
                            'selected=list(selected_callsite_pairs(a.census,selected,offsets));', 1)
    source = source.replace("(a.output/'CENSUS.json').write_text(json.dumps(newc,indent=2)+'\\n')",
                            "write_census_report(a.output/'CENSUS.json', newc)", 1)
    namespace = dict(main.__globals__, callsite_index=callsite_index, selected_callsite_pairs=selected_callsite_pairs,
                     write_census_report=write_census_report)
    exec(compile(source, str(authority), 'exec'), namespace)
    return namespace[main.__name__]()


def reuse_private_import_metadata(proof):
    """Keep independent logical effects while sharing repeated port metadata."""
    from native_engine.structural import module_documents

    authority = Path(getfile(proof))
    with authority.open('rb') as stream:
        if file_digest(stream, 'sha256').hexdigest() != _ORIGIN_PROOF_SOURCES.get(authority.name):
            return proof
    source = dedent(getsource(proof))
    parse = "docs={m['image']['binary_id']:read(m['metadata']['path'])for m in program['modules']}"
    assert source.count(parse) == 1
    namespace = dict(proof.__globals__, module_documents=module_documents)
    source = source.replace(parse, 'docs=module_documents(program, share_identical=True)', 1)
    exec(compile(source, str(authority), 'exec'), namespace)
    return namespace[proof.__name__]


def run_layout_link(main, namespace, authority):
    """Run the original linker with one positive walk per identical input."""
    guard = namespace['guard']
    if authority.name not in ('prepare_outer_layout_generation_reuse10668.py',
                              'prepare_outer_layout_generation_reuse10914.py'):
        raise ValueError("Unknown original layout linker")
    with authority.open('rb') as source:
        if file_digest(source, 'sha256').hexdigest() != _ORIGIN_PROOF_SOURCES[authority.name]:
            raise ValueError("The original layout linker changed")

    previous = None

    def checked_guard(program, docs, pairs, negative=False):
        nonlocal previous
        if not negative and previous is not None:
            prior_program, prior_docs, prior_pairs, prior = previous
            if program is prior_program and docs is prior_docs and pairs == prior_pairs:
                return prior
        result = guard(program, docs, pairs, negative)
        if not negative:
            previous = program, docs, pairs, result
        return result

    namespace['guard'] = checked_guard
    main()


def _main():
    from native_engine.cached_destination_census import immutable_caller_metadata, opaque_cached_destinations
    from native_engine.original_optimizer_loader import original_module, original_namespace

    activate = original_module('pure_tiled_writer_contract10630').activate

    arguments = sys.argv[1:]
    flags = set()
    while arguments[0] in ('--index-only', '--reuse-positive-layout-proof'):
        flags.add(arguments[0])
        arguments = arguments[1:]
    packed = None
    if arguments[0] == '--packed-optimizer-layout-scope':
        packed = dict(path=arguments[1], sha256=arguments[2])
        arguments = arguments[3:]
    path = Path(arguments[0]).resolve(strict=True)
    if packed is not None and (path.name != 'prepare_outer_layout_generation_reuse10914.py'
                               or '--reuse-positive-layout-proof' not in flags):
        raise ValueError('Typed packed optimizer scope requires the original whole-block linker')
    sys.argv = [str(path), *arguments[1:]]
    if path.name == 'prepare_exact_callsite_roles11049.py':
        return run_indexed_callsite_roles(original_namespace(path)['main'], path)
    if path.name in ('prepare_private_import_copies10749.py', 'prepare_private_import_copies11262.py'):
        main = original_namespace(path)['main']
        main.__globals__['required_copies'] = reuse_private_import_metadata(main.__globals__['required_copies'])
        return main()
    activate()
    if path.name == 'prepare_native_private_pure_reuse10918.py':
        # The literal linker deep-copies metadata for each rewritten module.
        # Keep its original read and write proofs and cache only parse results.
        reuse_literal_module_metadata(original_namespace(path)['main'], path)()
        return
    # Original census scripts import graph by name. Bind the conservative
    # cached-destination analysis before those imports capture its identity.
    scope = nullcontext() if '--index-only' in flags else opaque_cached_destinations()
    with immutable_caller_metadata(), scope:
        main = original_namespace(path)['main']
        namespace = main.__globals__
        if 'guard' in namespace:
            namespace['guard'] = indexed_guard(namespace['guard'])
            if packed is not None:
                from native_engine.packed_optimizer_layout import scoped_link_guard

                namespace['guard'] = scoped_link_guard(namespace['guard'], packed)
        elif path.name == 'inspect_outer_layout_generation_reuse10912.py':
            # The original CLI delegates to a census which reads this global.
            namespace['ExactCallerValues'] = indexed_caller(namespace['ExactCallerValues'], path)
        else:
            main = indexed_guard(main)
        if path.name == 'inspect_native_repeated_math10913.py':
            main = reuse_local_analysis(main, path)
            main = reuse_literal_module_metadata(main, path)
        if '--reuse-positive-layout-proof' in flags:
            namespace['exact_docs'] = reuse_layout_documents(namespace['exact_docs'])
            run_layout_link(main, namespace, path)
        else:
            main()


if __name__ == '__main__':
    _main()
