"""Immutable numerical preparation artifacts shared by compatible direct Fits."""

from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import sys

from tt_finetune.text_data.core import atomic_file, file_digest, identity, write_json


def compiler_environment_identity(environment):
    # The descriptor's contents are sealed separately. These paths isolate
    # scratch files and diagnostics and differ intentionally on each request.
    scratch = {"TMPDIR", "TMP", "TEMP", "TT_METAL_LOGS_PATH", "TT_COMPILE_ONLY_SYSTEM_DESC"}
    if (environment.get("TMPDIR")
            and environment.get("PYTEST_XDIST_WORKER") == str(Path(environment["TMPDIR"]) / "ttl-generated")):
        scratch.add("PYTEST_XDIST_WORKER")
    return identity({name: value for name, value in environment.items() if name not in scratch})


def _loaded_dependencies():
    """Seal actual Python and shared library dependencies of the graph worker."""
    paths = {sys.executable}
    paths.update(getattr(module, "__file__", None) for module in tuple(sys.modules.values()))
    for row in Path("/proc/self/maps").read_text().splitlines():
        fields = row.split(maxsplit=5)
        if len(fields) == 6 and ".so" in Path(fields[5]).name:
            paths.add(fields[5])
    return {name: file_digest(name) for name in sorted(str(path) for path in paths
            if path and Path(path).is_absolute() and Path(path).is_file())}


def _artifact_dependencies(value, pins):
    if isinstance(value, list):
        for item in value:
            _artifact_dependencies(item, pins)
    elif isinstance(value, dict):
        path, digest = value.get("path"), value.get("sha256")
        if isinstance(path, str) and isinstance(digest, str):
            if pins.setdefault(path, digest) != digest:
                raise ValueError("Conflicting direct graph artifact identities")
        for item in value.values():
            _artifact_dependencies(item, pins)


@contextmanager
def graph_entry(cache, contract):
    cache = Path(cache)
    cache.mkdir(parents=True, exist_ok=True)
    key = identity(contract)
    with (cache / (key + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield cache / (key + ".json")


def load_graph(entry, contract):
    if not entry.is_file():
        return None, "no_matching_numerical_identity"
    try:
        record = json.loads(entry.read_text())
        if record["contract"] != contract:
            raise ValueError("Direct graph identity differs")
        path = Path(record["graph"]["path"])
        data = path.read_bytes()
        from hashlib import sha256

        if sha256(data).hexdigest() != record["graph"]["sha256"]:
            raise ValueError("Direct graph contents changed")
        graph = json.loads(data)
        pins = dict(record["compiler_dependencies"])
        _artifact_dependencies(graph, pins)
        for name, digest in pins.items():
            if file_digest(name) != digest:
                raise ValueError("Direct graph dependency changed: " + name)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return None, "graph_verification_failed: " + str(error)
    return graph, "exact_numerical_graph_reused"


def publish_graph(entry, contract, path, graph):
    # Region dictionary order is the original compiler instruction order.
    with atomic_file(path, overwrite=False) as stream:
        json.dump(graph, stream, separators=(",", ":"), allow_nan=False)
    write_json(entry, dict(contract=contract, graph=dict(path=str(path), sha256=file_digest(path)),
                           compiler_dependencies=_loaded_dependencies()))
