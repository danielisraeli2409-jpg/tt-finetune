"""Runtime discovery and actionable installation diagnostics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import platform
import json
import subprocess
import sys
from tempfile import mkdtemp
from types import SimpleNamespace
from typing import Any

from ._runtime_bootstrap import activate_bundled_runtime


def _probe_bundled_runtime(plugin: Path) -> dict[str, Any]:
    from native_engine.launch import sdk_library_directories

    marker = "TT_FINETUNE_RUNTIME_PROBE="
    script = f"""
import ctypes, json, sys
from pathlib import Path

root = Path(sys.argv[1])
report = dict(native=False, plugin=None, problems=[])
try:
    ctypes.CDLL(str(root / "lib64" / "libTTMLIRRuntime.so"))
    ctypes.CDLL(str(root / "lib64" / "libTTMLIRCompiler.so"))
    report["native"] = True
except OSError as error:
    report["problems"].append(f"bundled native library load failed: {{error}}")
try:
    import tt_finetune._runtime_bootstrap
    import torch_xla, torch_plugin_tt, ttnn
    from pjrt_plugin_tt import get_library_path

    report["plugin"] = str(Path(get_library_path()).resolve())
except (ImportError, OSError, RuntimeError) as error:
    report["problems"].append(f"TTNN/PJRT import probe failed: {{type(error).__name__}}: {{error}}")
print({marker!r} + json.dumps(report))
"""
    environment = dict(os.environ, LD_LIBRARY_PATH=os.pathsep.join(sdk_library_directories()))
    probe = subprocess.run(
        [sys.executable, "-P", "-c", script, str(plugin)], env=environment,
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if probe.returncode == 0:
        for line in reversed(probe.stdout.splitlines()):
            if line.startswith(marker):
                return json.loads(line.removeprefix(marker))
    diagnostic = (probe.stderr or probe.stdout).strip().splitlines()
    return dict(native=False, plugin=None, problems=[
        "TTNN/PJRT runtime probe failed: " + (diagnostic[-1] if diagnostic else str(probe.returncode))
    ])


@dataclass(frozen=True)
class RuntimeEnvironment:
    python_compatible: bool
    os_compatible: bool
    architecture_compatible: bool
    device_present: bool
    device_accessible: bool
    hugepages_present: bool
    bundled_runtime_present: bool
    native_libraries_load: bool
    ttnn_importable: bool
    pjrt_plugin_registered: bool
    compiler_available: bool
    runtime_python: str | None
    runtime_mode: str | None
    runtime_versions: dict[str, str]
    resource_paths: dict[str, str]
    ready: bool
    problems: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def discover(cls, workspace: str | Path | None = None) -> "RuntimeEnvironment":
        del workspace  # retained for compatibility with early preview scripts
        runtime = activate_bundled_runtime()
        plugin = runtime / "pjrt_plugin_tt"
        device_path = Path("/dev/tenstorrent")
        hugepage_candidates = (Path("/dev/hugepages-1G"), Path("/dev/hugepages"))
        python_ok = sys.version_info[:2] == (3, 12)
        os_ok = sys.platform.startswith("linux")
        arch_ok = platform.machine() in {"x86_64", "AMD64"}
        runtime_present = all(path.exists() for path in (
            runtime,
            plugin / "pjrt_plugin_tt.so",
            plugin / "lib64" / "libTTMLIRCompiler.so",
            plugin / "lib64" / "libTTMLIRRuntime.so",
            plugin / "tt-metal",
        ))
        device_present = device_path.exists()
        device_nodes = tuple(
            path for path in device_path.glob("[0-9]*") if path.is_char_device()
        ) if device_present else ()
        device_accessible = bool(
            device_nodes
            and all(os.access(path, os.R_OK | os.W_OK) for path in device_nodes)
        )
        hugepages = any(path.exists() for path in hugepage_candidates)
        versions: dict[str, str] = {}
        for distribution in (
            "tt-finetune", "torch", "torch-xla", "pjrt-plugin-tt",
            "transformers", "peft", "datasets", "tokenizers", "safetensors",
        ):
            try:
                versions[distribution] = importlib.metadata.version(distribution)
            except importlib.metadata.PackageNotFoundError:
                versions[distribution] = "not installed"

        native_ok = False
        ttnn_ok = False
        pjrt_ok = False
        import_errors: list[str] = []
        if runtime_present:
            probe = _probe_bundled_runtime(plugin)
            native_ok = probe["native"]
            ttnn_ok = probe["plugin"] is not None
            pjrt_ok = ttnn_ok and Path(probe["plugin"]) == (plugin / "pjrt_plugin_tt.so").resolve()
            import_errors.extend(probe["problems"])
            if ttnn_ok and not pjrt_ok:
                import_errors.append("TTNN/PJRT import probe resolved a different plugin than the bundled runtime")

        problems: list[str] = []
        if not python_ok:
            problems.append(
                f"Python {platform.python_version()} is unsupported; install CPython 3.12"
            )
        if not os_ok or not arch_ok:
            problems.append(
                f"unsupported host {platform.system()} {platform.machine()}; use Linux x86_64"
            )
        if not runtime_present:
            problems.append("the bundled Tenstorrent user-space runtime is incomplete")
        if not device_present:
            problems.append(
                "/dev/tenstorrent is missing; install/load the Tenstorrent kernel driver"
            )
        elif not device_accessible:
            problems.append(
                "/dev/tenstorrent is not readable/writable by this user; fix device permissions"
            )
        if not hugepages:
            problems.append(
                "no hugepage mount was found; configure /dev/hugepages-1G or /dev/hugepages"
            )
        problems.extend(import_errors)
        return cls(
            python_compatible=python_ok,
            os_compatible=os_ok,
            architecture_compatible=arch_ok,
            device_present=device_present,
            device_accessible=device_accessible,
            hugepages_present=hugepages,
            bundled_runtime_present=runtime_present,
            native_libraries_load=native_ok,
            ttnn_importable=ttnn_ok,
            pjrt_plugin_registered=pjrt_ok,
            compiler_available=native_ok,
            runtime_python=sys.executable if runtime_present else None,
            runtime_mode="bundled-local" if runtime_present else None,
            runtime_versions=versions,
            resource_paths={
                "bundled_site_packages": str(runtime),
                "pjrt_plugin": str(plugin / "pjrt_plugin_tt.so"),
                "tt_metal_runtime": str(plugin / "tt-metal"),
                "compiler": str(plugin / "lib64" / "libTTMLIRCompiler.so"),
            },
            ready=not problems,
            problems=tuple(problems),
        )


def run_device_smoke() -> dict[str, Any]:
    """Compile and execute one tiny tensor expression on the TT device."""

    from native_engine import launch

    # TT-Metal writes informational messages directly to stdout. Keep the
    # public doctor output machine-readable by containing the device probe in
    # a child process and returning only its explicit result marker.
    package_root = Path(__file__).resolve().parents[1]
    marker = "TT_FINETUNE_SMOKE_RESULT="
    script = f"""
import json, sys, time
sys.path.insert(0, {str(package_root)!r})
import tt_finetune._runtime_bootstrap
import torch
import torch_xla.core.xla_model as xm
import torch_plugin_tt
started = time.perf_counter()
device = xm.xla_device()
value = torch.arange(32, dtype=torch.bfloat16, device=device)
result = value + torch.ones_like(value)
xm.mark_step()
xm.wait_device_ops()
host = result.cpu().to(torch.float32)
expected = torch.arange(1, 33, dtype=torch.float32)
exact = bool(torch.equal(host, expected))
print({marker!r} + json.dumps({{
    'status': 'passed' if exact else 'failed',
    'device': str(device),
    'exact': exact,
    'elapsed_seconds': time.perf_counter() - started,
}}))
"""
    job = None
    try:
        profile = launch.launch_profile(SimpleNamespace(compile_cache_dir=None))
        if profile is None:
            raise RuntimeError("No installed Blackhole runtime profile")
        with launch.card_lease(profile, retire_persistent=False) as (lane, descriptors, _):
            job = Path(mkdtemp(prefix="tt-finetune-device-smoke-"))
            environment = launch.guarded_worker_environment(lane, profile, job=job)
            returncode = launch.supervise(
                [sys.executable, "-c", script],
                environment=environment, descriptors=descriptors,
                job=job, lane=lane, profile=profile,
            )
        log = job / "runtime.log"
        output = log.read_text(errors="replace").splitlines()
        if returncode == 0:
            for line in reversed(output):
                if line.startswith(marker):
                    return json.loads(line.removeprefix(marker))
        diagnostic = output[-1] if output else f"device smoke exited with status {returncode}"
    except (OSError, RuntimeError, ValueError) as error:
        diagnostic = str(error)
    return {
        "status": "failed",
        "exact": False,
        "error": diagnostic,
        **({"log_path": str(job / "runtime.log")} if job is not None else {}),
    }


def host_data_dependencies() -> dict[str, bool]:
    return {
        name: importlib.util.find_spec(name) is not None
        for name in ("transformers", "datasets", "peft", "safetensors")
    }


__all__ = ["RuntimeEnvironment", "host_data_dependencies", "run_device_smoke"]
