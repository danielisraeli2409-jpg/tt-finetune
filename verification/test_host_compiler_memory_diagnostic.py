"""The HOST diagnostic reports boundaries without changing compilation or admission."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from native_engine import direct_preparation, direct_regions, launch
from native_engine.direct_graph_cache import compiler_environment_identity
from tt_finetune import native_compiler_metadata
from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture
def compiler(monkeypatch):
    class Client:
        fail = None
        calls = 0

        def devices(self):
            return ["descriptor"]

        def compile_and_load(self, graph, devices, options):
            assert graph == "graph with λ"
            assert devices == ["descriptor"]
            assert options.env_option_overrides == [("enable_const_eval", True)]
            self.calls += 1
            if self.fail == "compile":
                raise RuntimeError("compile failed")
            return "executable"

        def serialize_executable(self, executable):
            assert executable == "executable"
            if self.fail == "serialize":
                raise RuntimeError("serialize failed")
            return b"encoded"

    client = Client()

    def parse(stream):
        assert stream.read() == b"encoded"
        if client.fail == "extract":
            raise RuntimeError("extract failed")
        return "ttir text", "ttnn.region", b"TTNN image"

    def extract(request_path):
        request = json.loads(request_path.read_text())
        directory = Path(request["output"])
        directory.mkdir()
        metadata = directory / "metadata.json"
        metadata.write_text(json.dumps(dict(schema_hash="test", programs=[
            dict(private=False, inputs=[], outputs=[])])))
        (directory / "index.json").write_text(json.dumps({
            image["sha256"]: dict(path=str(metadata), sha256=sha256(metadata.read_bytes()).hexdigest())
            for image in request["images"]}))

    monkeypatch.setitem(sys.modules, "jaxlib",
                        SimpleNamespace(xla_client=SimpleNamespace(CompileOptions=SimpleNamespace)))
    monkeypatch.setitem(sys.modules, "ttxla_tools.serialization", SimpleNamespace(parse_executable=parse))
    monkeypatch.setitem(sys.modules, "tt_torch.tt_lang", SimpleNamespace(iter_registered_operations=lambda: ()))
    monkeypatch.setattr(native_compiler_metadata, "extract", extract)
    monkeypatch.setattr(direct_regions, "open_compile_only_client", lambda _: client)
    return client


def compile_regions(tmp_path, monkeypatch, *, diagnostic):
    directory = tmp_path / ("diagnosed" if diagnostic else "ordinary")
    directory.mkdir()
    (directory / "prepared").mkdir()
    marker = directory / launch.HOST_COMPILER_EVENTS
    if diagnostic:
        marker.touch()
    monkeypatch.setenv("TMPDIR", str(directory))
    interface = dict(training_phase="loss", inputs=[], outputs=[])
    regions = {f"loss.{step}": ("graph with λ", interface) for step in range(2)}
    result = direct_preparation._compile_regions(regions, [], {}, directory=directory / "prepared",
        plugin="pinned", tools={"helpers": {"metadata": "helper"}}, options={"enable_const_eval": True})
    return result, marker


@pytest.mark.parametrize(("failure", "last_stage"), [
    ("compile", "compile_and_load_begin"),
    ("serialize", "serialize_executable_begin"),
    ("extract", "ttser_extract_begin"),
])
def test_failed_compiler_call_leaves_the_exact_boundary(tmp_path, monkeypatch, compiler, failure, last_stage):
    compiler.fail = failure
    with pytest.raises(RuntimeError, match=f"{failure} failed"):
        compile_regions(tmp_path, monkeypatch, diagnostic=True)
    rows = read_lines(tmp_path / "diagnosed" / launch.HOST_COMPILER_EVENTS)
    assert rows[-1]["stage"] == last_stage
    assert all(row["pid"] == os.getpid() for row in rows)
    call = rows[2]
    graph = "graph with λ".encode()
    assert call["region"] == "loss.0" and call["training_phase"] == "loss"
    assert call["stablehlo_sha256"] == sha256(graph).hexdigest()
    assert call["stablehlo_bytes"] == len(graph)
    assert call["compiler_options"] == {"enable_const_eval": True}


def test_diagnostic_preserves_binary_identity_and_existing_compile_reuse(tmp_path, monkeypatch, compiler):
    (ordinary_graph, ordinary_stats), unopened_marker = compile_regions(tmp_path, monkeypatch, diagnostic=False)
    (diagnosed_graph, diagnosed_stats), marker = compile_regions(tmp_path, monkeypatch, diagnostic=True)
    assert not unopened_marker.exists()
    assert compiler.calls == 2
    assert ordinary_stats["compiler_image_hits"] == diagnosed_stats["compiler_image_hits"] == 1
    for name, region in diagnosed_graph.items():
        assert region["interface"] == ordinary_graph[name]["interface"]
        assert Path(region["module"]["image"]["path"]).read_bytes() == b"TTNN image"
    rows = read_lines(marker)
    resolved = [row for row in rows if row["stage"] == "image_resolved"]
    assert [row["reused_compilation"] for row in resolved] == [False, True]
    assert [row["persisted_image"] for row in resolved] == [True, False]
    assert rows[-1]["stage"] == "port_binding_end"


def test_diagnostic_does_not_change_worker_environment_or_graph_identity(tmp_path, monkeypatch):
    plugin = tmp_path / "pjrt_plugin_tt.so"
    plugin.write_bytes(b"pinned")
    source = SimpleNamespace(runtime_root=tmp_path, verify=lambda: None,
        manifest=lambda: {"qualified_pjrt_sha256": sha256(b"pinned").hexdigest()})
    monkeypatch.setattr(NativeRuntimeSource, "packaged", lambda: source)
    monkeypatch.setattr(launch, "sdk_library_directories", lambda _: [])
    lane = dict(metal_root=str(tmp_path), metal_cache=str(tmp_path), index=0, bdf="example")
    monkeypatch.delenv(launch.HOST_COMPILER_MEMORY_DIAGNOSTIC, raising=False)
    ordinary = launch.guarded_worker_environment(lane, {}, job=tmp_path)
    monkeypatch.setenv(launch.HOST_COMPILER_MEMORY_DIAGNOSTIC, "1")
    traced = launch.guarded_worker_environment(lane, {}, job=tmp_path)
    assert launch.HOST_COMPILER_MEMORY_DIAGNOSTIC not in traced
    assert compiler_environment_identity(ordinary) == compiler_environment_identity(traced)


def test_host_supervisor_links_process_samples_and_stops_at_same_reserve(tmp_path, monkeypatch):
    regular = tmp_path / "regular"
    regular.mkdir()
    command = [sys.executable, "-c", """
import subprocess
import sys
subprocess.run([sys.executable, '-c', 'import time; time.sleep(10)'], check=True)
"""]

    def run(job, trace):
        available = iter([11 * launch.GIB, 11 * launch.GIB, 10 * launch.GIB - 1])
        monkeypatch.setattr(launch, "available_bytes", lambda: next(available))
        with pytest.raises(RuntimeError, match="headroom below 10 GiB"):
            launch.supervise(command, environment=os.environ, descriptors=(), job=job, lane=None,
                             profile={}, trace_host_compiler_memory=trace)
        return read_lines(job / "host-memory.jsonl")

    assert set(run(regular, False)[0]) == {"elapsed", "available_bytes"}
    assert not (regular / launch.HOST_COMPILER_EVENTS).exists()
    traced = tmp_path / "traced"
    traced.mkdir()
    samples = run(traced, True)
    first, sample = read_lines(traced / "host-compiler-process-memory.jsonl")
    assert first["monotonic_ns"] == samples[0]["monotonic_ns"]
    assert sample["monotonic_ns"] == samples[1]["monotonic_ns"] < samples[2]["monotonic_ns"]
    assert samples[-1]["available_bytes"] == 10 * launch.GIB - 1
    worker, = [row for row in sample["processes"] if row["pid"] == sample["session"]]
    child, = [row for row in sample["processes"] if row["parent_pid"] == worker["pid"]]
    assert child["process_group"] == worker["process_group"] == sample["session"]
    assert worker["rss_bytes"] >= worker["anonymous_rss_bytes"] >= 0
    terminal = json.loads((traced / "supervision.json").read_text())
    assert "HOST RESOURCE LIMIT" in terminal["safety_event"] and terminal["returncode"] < 0
