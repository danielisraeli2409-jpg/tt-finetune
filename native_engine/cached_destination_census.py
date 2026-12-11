"""Bind the original caller and local value proofs to the same contracts."""

from contextlib import contextmanager
from hashlib import file_digest
from pathlib import Path
import sys
from types import FunctionType

from native_engine.original_optimizer_loader import original_module, run_original_main


_SIGNED_ATTENTION_PROOFS = {
    "full_writer_value_graph_5965.py": "e27993cedae14acfbaf903f8e8c7ec635573f055bd100c88f02706df4a9d732b",
    "caller_mutation_value_graph_5977.py": "935499328cc3483c1752c77005d5b8eb4186468aa86d750543d2a8ce57bf147a",
}


def _reuse_metadata_projection(analyze):
    results = {}

    def cached(value):
        key = id(value)
        entry = results.get(key)
        if entry is not None:
            return entry[1]
        result = analyze(value)
        if len(results) < 16384:
            # Keep the input alive so its identity cannot be reassigned within
            # the proof. No cache entries survive the signed metadata walk.
            results[key] = value, result
        return result

    return cached


@contextmanager
def immutable_caller_metadata():
    """Reuse projections of the same decoded document within a HOST proof."""
    caller = original_module('exact_caller_values_5967')

    original = caller.graph
    path = Path(original.__code__.co_filename)
    expected = _SIGNED_ATTENTION_PROOFS["full_writer_value_graph_5965.py"]
    if path.name != "full_writer_value_graph_5965.py" or not path.is_file():
        yield
        return
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            yield
            return
    # These arguments come from immutable compiled metadata, while the same
    # graph still evolves every numerical and storage identity at each use.
    namespace = dict(original.__globals__)
    for name in ("refs", "tensor_ids", "stable", "full_writer_contract",
                 "deterministic_contract", "ordinary_dma_roles"):
        namespace[name] = _reuse_metadata_projection(namespace[name])
    graph = FunctionType(original.__code__, namespace, original.__name__,
                         original.__defaults__, original.__closure__)
    graph.__kwdefaults__ = original.__kwdefaults__
    caller.graph = graph
    try:
        yield
    finally:
        caller.graph = original


def _share_signed_attention_reads(publisher, local):
    """Reuse the local proof's Q/K/V read set in the caller publisher."""
    attention = "ScaledDotProductAttentionOp"
    published_reads = publisher.__globals__.get("READS")
    local_reads = local.__globals__.get("READS")
    if (published_reads is None or local_reads is None
            or set(local_reads) - set(published_reads) != {attention}
            or any(local_reads.get(kind) != reads for kind, reads in published_reads.items())
            or local_reads[attention] != ("query", "key", "value")):
        return publisher
    for analysis in (publisher, local):
        path = Path(analysis.__code__.co_filename)
        expected = _SIGNED_ATTENTION_PROOFS.get(path.name)
        if expected is None or not path.is_file():
            return publisher
        with path.open("rb") as source:
            if file_digest(source, "sha256").hexdigest() != expected:
                return publisher
    # Both original analyzers already require exact serialized scalar bits and
    # reject otherwise unmodeled tensor operands. Change only the read set.
    namespace = dict(publisher.__globals__, READS={**published_reads, attention: local_reads[attention]})
    shared = FunctionType(publisher.__code__, namespace, publisher.__name__,
                          publisher.__defaults__, publisher.__closure__)
    shared.__kwdefaults__ = publisher.__kwdefaults__
    return shared


def has_cached_destination(program):
    cached = {}
    for operation in program["operations"]:
        args = operation["type"]
        if operation["type_type"] == "LoadCachedOp" and not args["inputs"]:
            cached.update((item["global_id"], item["desc"]) for item in args["outputs"])
        if operation["type_type"] != "MatmulOp":
            continue
        destination = args.get("optional_output_tensor")
        if (destination is not None and destination["global_id"] in cached
                and cached[destination["global_id"]] == destination["desc"] == args["out"]["desc"]):
            return True
    return False


def with_opaque_destination(graph):
    def analyze(program, *args, **kwargs):
        if has_cached_destination(program):
            # ExactCallerValues already ran CallerValues.execute before it
            # asks for value proofs. Keep those conservative caller effects
            # and their opaque outputs. This graph supplies no reuse credit.
            return {"values": {}, "eligible": {}}
        return graph(program, *args, **kwargs)

    return analyze


@contextmanager
def opaque_cached_destinations():
    mutation = original_module('caller_mutation_value_graph_5977')
    caller = original_module('exact_caller_values_5967')

    original_mutation, original_caller = mutation.graph, caller.graph
    shared_publisher = _share_signed_attention_reads(original_caller, original_mutation)
    mutation.graph = with_opaque_destination(original_mutation)
    caller.graph = with_opaque_destination(shared_publisher)
    try:
        yield
    finally:
        mutation.graph, caller.graph = original_mutation, original_caller


def main():
    source = Path(sys.argv[1]).resolve(strict=True)
    sys.argv = [str(source), *sys.argv[2:]]
    original_module('pure_tiled_writer_contract10630').activate()
    with opaque_cached_destinations():
        run_original_main(source)


if __name__ == "__main__":
    main()
