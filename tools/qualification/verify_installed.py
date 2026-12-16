#!/usr/bin/env python3
"""Verify production package and runtime provenance inside the clean HOST namespace."""

import argparse
from hashlib import file_digest
from importlib import metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import unquote, urlsplit


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def attest_installation(args, inventory, venv):
    expected = inventory.get("wheels", inventory.get("packages"))
    observed = {}
    for name, wheel in expected.items():
        dist = metadata.distribution(name)
        assert dist.version == wheel["version"], name
        assert Path(dist.locate_file("")).resolve().is_relative_to(venv), name
        observed[name] = dist.version

    if args.install_report is not None:
        report = json.loads(args.install_report.read_bytes())
        installed = {item["metadata"]["name"].lower().replace("_", "-"): item
                     for item in report["install"]}
        for name, wheel in expected.items():
            item = installed[name]
            archive = item["download_info"]
            location = urlsplit(archive["url"])
            assert location.scheme == "file", name
            assert Path(unquote(location.path)).name == wheel["filename"], name
            assert archive["archive_info"]["hashes"]["sha256"] == wheel["sha256"], name
    return observed


def fail_on_host_build(*args, **kwargs):
    raise AssertionError("The wheel tried to build a required packaged HOST component")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel_manifest", type=Path)
    parser.add_argument("--install-report", type=Path)
    parser.add_argument("--forbid", type=Path, action="append", required=True)
    args = parser.parse_args()
    venv = Path(sys.prefix).resolve()
    assert venv != Path(sys.base_prefix).resolve() and sys.version_info[:2] == (3, 12)
    assert "PYTHONPATH" not in os.environ and "LD_LIBRARY_PATH" not in os.environ
    assert not Path("/dev/tenstorrent").exists()
    assert all(not path.exists() for path in args.forbid)
    home = Path.home().resolve()
    scratch = Path(os.environ["TMPDIR"]).resolve()
    xdg_cache = Path(os.environ["XDG_CACHE_HOME"]).resolve()
    assert all(path.is_relative_to(home.parent) for path in (scratch, xdg_cache))
    inventory = json.loads(args.wheel_manifest.read_bytes())
    distributions = attest_installation(args, inventory, venv)

    import native_engine
    import tt_finetune
    import tt_finetune_runtime
    from native_engine.bindings import prepare_compiler_runtime
    from native_engine.launch import sdk_library_directories
    from native_engine.optimization import pin
    from native_engine.original_optimizer_resources import bind_for_fit, checked_binding
    from tt_finetune import FastTTModel, LoRAConfig, SFTTrainer, TrainingArguments
    from tt_finetune.environment import RuntimeEnvironment

    packages = (native_engine, tt_finetune, tt_finetune_runtime)
    origins = {module.__name__: str(Path(module.__file__).resolve()) for module in packages}
    assert all(Path(origin).is_relative_to(venv) for origin in origins.values())
    compile_cache = scratch / "compile"
    assert not compile_cache.exists()
    with patch("tt_finetune.runtime.native_compiler_tools.prepare_tools", fail_on_host_build), \
            patch("tt_finetune.runtime.native_runtime_build.prepare_runtime", fail_on_host_build):
        tools, sdk, build, runtime, receipt, _ = prepare_compiler_runtime(
            SimpleNamespace(compile_cache_dir=str(compile_cache)), capture=False)
    assert build["packaged_host_build"] is True
    build_receipt = Path(receipt["path"]).resolve(strict=True)
    assert build_receipt.is_relative_to(venv) and digest(build_receipt) == receipt["sha256"]
    host_manifest = json.loads(build_receipt.read_bytes())["files"]
    helper_pins = {
        "metadata.so": tools["helpers"]["metadata"],
        "source-creator-ports": tools["helpers"]["source_creators"],
        "decoder_retained_ports": tools["retention_tools"]["decoder_retained_ports"][0],
        "literal_numeric_attributes": tools["retention_tools"]["literal_numeric_attributes"][0],
    }
    for name, reference in helper_pins.items():
        helper = build_receipt.parent / name
        expected = host_manifest[name]
        assert reference == pin(helper), (name, "packaged and canonical helper references differ")
        assert reference["sha256"] == expected["sha256"] and helper.stat().st_size == expected["bytes"], name
    runtime_path = Path(runtime["path"]).resolve(strict=True)
    assert runtime_path.is_relative_to(venv) and digest(runtime_path) == runtime["sha256"]
    sdk_root = sdk.runtime_root.resolve(strict=True)
    assert sdk_root.is_relative_to(xdg_cache)
    qualified = tt_finetune_runtime.qualified_runtime()
    if inventory.get("sdk_bundle_id") is not None:
        assert qualified["bundle_id"] == inventory["sdk_bundle_id"]
    binding = bind_for_fit(compile_cache / "native",
                           sdk_runtime=sdk_root / "lib64/libTTMLIRRuntime.so")
    materialized, origin = checked_binding(binding)
    assert materialized.is_relative_to(compile_cache)
    authority = Path(origin["artifact_authority"]).resolve(strict=True)
    assert authority.is_relative_to(venv)
    optimizer_inventory = json.loads(authority.read_bytes())
    assert len(optimizer_inventory["assets"]) == origin["assets"] > 0

    env = {**os.environ, "LD_LIBRARY_PATH": os.pathsep.join(sdk_library_directories())}
    linked = subprocess.run(["ldd", str(runtime_path)], env=env, capture_output=True,
                            text=True, check=True).stdout
    assert "not found" not in linked, linked
    subprocess.run([sys.executable, "-BP", "-c",
                    "import ctypes,sys; ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_GLOBAL)",
                    str(runtime_path)], check=True, env=env)
    environment = None
    if args.install_report is not None:
        environment = RuntimeEnvironment.discover().to_dict()
        assert environment["native_libraries_load"], environment["problems"]
        assert environment["ttnn_importable"] and environment["pjrt_plugin_registered"], environment["problems"]
        assert not environment["device_present"]
    from native_engine import installed_sdk, deferred_sdk, pjrt_placement
    roles = installed_sdk.profile_fields(qualified)
    group = deferred_sdk.verify_group(roles[deferred_sdk.FIELD])
    options = roles[pjrt_placement.CONFIG]
    workers = pjrt_placement.worker_pair(options["workers"], group, training=True)
    assert digest(Path(options["packer"]["path"])) == options["packer"]["sha256"]
    assert installed_sdk.contract()["deferred"] == inventory["deferred_runtime"]["deferred"]
    assert set(workers)=={"mock", "component", "training"} and set(group)==set(deferred_sdk.ROLES)
    public_exports = (FastTTModel, LoRAConfig, SFTTrainer, TrainingArguments)
    print(json.dumps(dict(status="INSTALLED_HOST_RESOURCE_CLOSURE_PASS",
        release_candidate_commit=inventory["canonical_commit"], distributions=distributions,
        installed_origins=origins, wheel_report_verified=args.install_report is not None,
        forbidden_paths=[str(path) for path in args.forbid], runtime=runtime,
        sdk_bundle_id=qualified["bundle_id"], sdk_root=str(sdk_root),
        deferred_runtime=installed_sdk.contract(), validated_roles=roles,
        original_optimizer_assets=origin["assets"], original_optimizer_receipts=origin["receipts"],
        public_exports=[item.__name__ for item in public_exports],
        sdk_tools=list(tools), packaged_helper_pins=helper_pins,
        packaged_helper_manifest_bytes={name: host_manifest[name]["bytes"] for name in helper_pins},
        linked_libraries=linked.splitlines(),
        no_device_doctor=environment, host_components_rebuilt=False, hardware_training=False), indent=2))


if __name__ == "__main__":
    main()
