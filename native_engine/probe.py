"""The original stock-runtime allocator preflight, extracted as a callable.

Origin: family_cpp_family_allocator_680.py, with the accepted
private_L1_training_allocator_6100.py exclusion of Native candidate preload.
TTNN allocation observation, runtime qualification and exact FD checks are
unchanged. Only parsing and the bootstrap frontend become explicit arguments.
"""
import ctypes
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from .development_launch import worker_arguments
from .leased_ttnn_device_mapping_002 import open_selected_device
from .structural import pin, read


WORKER_TOPOLOGY = "stock_leased_blackhole_worker_topology"
_ORIGINAL_WORKER_GRID = (11, 10)


def _worker_topology(device, core_coord):
    """Read the original transport grid from the existing SDK device handle."""
    lookup = getattr(device, "worker_core_from_logical_core", None)
    grid_size = getattr(device, "compute_with_storage_grid_size", None)
    if lookup is None or grid_size is None or core_coord is None:
        return None
    width, height = _ORIGINAL_WORKER_GRID
    grid = grid_size()
    if grid.x < width or grid.y < height:
        return None
    workers = []
    for y in range(height):
        for x in range(width):
            virtual = lookup(core_coord(x, y))
            # The Blackhole SDK uses the same translated target for NoC0 and NoC1.
            noc = [int(virtual.x), int(virtual.y)]
            workers.append(dict(worker=len(workers), logical=[x, y], NoC0=noc, NoC1=noc))
    return workers


def _observe(ttnn, *, index, physical_card, close_device=None, observe_worker_topology=False):
    device, mapping = open_selected_device(ttnn, index, close_device=close_device)
    try:
        if not ttnn.device.is_blackhole(device):
            raise RuntimeError("Original allocator preflight requires Blackhole")
        view = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
        banks = int(view.num_banks)
        fds = []
        for entry in Path("/proc/self/fd").iterdir():
            try:
                target = os.readlink(entry)
            except FileNotFoundError:
                continue
            if target.startswith("/dev/tenstorrent/"):
                fds.append(target)
        if set(fds) != {f"/dev/tenstorrent/{index}"}:
            raise RuntimeError("Allocator observation escaped its admitted card")
        workers = (_worker_topology(device, getattr(ttnn, "CoreCoord", None))
                   if observe_worker_topology else None)
        return dict(total_bytes=banks * int(view.total_bytes_per_bank),
                    available_bytes=banks * int(view.total_bytes_free_per_bank),
                    bank_count=banks,
                    largest_free_block_bytes=int(view.largest_contiguous_bytes_free_per_bank),
                    largest_free_block_scope="per_bank", device_identity=physical_card,
                    measurement="actual selected-card TTNN allocator immediately before model, same inherited lease"), mapping, fds, workers
    finally:
        (close_device or ttnn.close_device)(device)


def run_allocator_probe(context, *, mode, stage, card):
    selected = context.original_controller
    binding=selected.base
    base,dep=binding.dep.base,binding.dep
    a=SimpleNamespace(mode=mode,stage=Path(stage),card=card)
    binding.configure(a.card);parent=a.stage.parent
    contract=base.read(parent/'CONTRACT.json');assert contract['inputs']['source_sha256']==binding.verify_source()
    _,env=binding.environment(parent,a.card,contract['inputs']['runtime_source_binding'])
    env.pop('LD_PRELOAD',None)
    plugin=binding.PLUGIN
    if a.mode=='bootstrap':
     source=contract['inputs']['runtime_source_binding'];env.update(TT_FINETUNE_RUNTIME_SOURCE_SHA256=source['runtime_source_sha256'],TT_FINETUNE_RUNTIME_SOURCE_HASH=source['runtime_source_hash'])
     exe=str(dep.OLD/'venv/bin/python');os.execve(exe,[exe,'-B','-u','-m','blackhole_training.run_with_pjrt_candidate','--plugin',str(plugin),'--evidence',str(a.stage/'worker_pjrt_runtime.json'),'native_training',*worker_arguments(context,'probe','child',a.stage,a.card)],env)
    os.environ.update(env)
    import tt_finetune
    dep.apply_private_root_environment();ctypes.CDLL(str(plugin),mode=os.RTLD_NOW|os.RTLD_LOCAL)
    import ttnn
    index=int(binding.topology.lane(a.card)['card'][1])
    observation,logical_mapping,fds,_=_observe(ttnn,index=index,physical_card=contract['physical_card'])
    assert set(fds)=={str(contract['device'])}
    runtime=dep.loaded_runtime();assert runtime['qualified'] and all(runtime['checks'].values())
    base.save(a.stage/'ACTUAL_LOADED_RUNTIME.json',runtime)
    base.save(a.stage/'RESULT.json',dict(status='FRESH_SELECTED_DEVICE_ALLOCATOR_OBSERVATION',source_sha256=binding.verify_source(),
     actual_allocator_observation=observation,physical_card=contract['physical_card'],actual_device_fds=fds,
     logical_device_mapping=logical_mapping,no_model_tensor_allocation_training_or_PJRT_client=True,device_closed=True))


def observe_for_fit(*, profile, lane, descriptors, paths, runtime, directory,
                    compiler_descriptor=False):
    """Supply the original pre-model observation under Fit's existing leases."""
    from tt_finetune.runtime.native_runtime_artifact import NativeRuntimeSource
    from .launch import device_idle, supervise, worker_environment

    directory.mkdir()
    request_path = directory / "REQUEST.json"
    sdk = NativeRuntimeSource.packaged()
    libraries = {name: pin(sdk.runtime_root / name) for name in (
        "pjrt_plugin_tt.so", "lib64/_ttnn.so", "lib64/_ttnncpp.so",
        "lib64/libTTMLIRRuntime.so", "lib64/libTTMLIRCompiler.so", "lib64/libtt_metal.so")}
    request = dict(profile=dict(path=profile["profile_path"], sha256=profile["profile_sha256"]),
                   lane=lane, descriptors=descriptors, lease_paths=paths, libraries=libraries)
    if compiler_descriptor:
        request["compiler_descriptor"] = True
    request_path.write_text(json.dumps(request, indent=2) + "\n")
    request_pin = pin(request_path)
    binding = SimpleNamespace(manifest=dict(runtime=runtime, status="INTEGRATION_CANDIDATE"))
    env = worker_environment(binding, lane, profile, job=directory)
    env.pop("LD_PRELOAD", None)  # The original probe uses the stock SDK.
    env.pop("TT_COMPILE_ONLY_SYSTEM_DESC", None)
    env["XLA_REGISTER_INSTALLED_PLUGINS"] = "0"
    device_idle(lane["device"])
    code = supervise([sys.executable, "-B", "-m", "native_engine.probe", str(request_path)],
                     environment=env, descriptors=descriptors, job=directory, lane=lane, profile=profile)
    if code:
        raise RuntimeError("Original Native allocator preflight failed; inspect " + str(directory / "runtime.log"))
    device_idle(lane["device"])
    result = directory / "RESULT.json"
    receipt = read(result)
    if (receipt["request"] != request_pin or pin(request_path) != request_pin
            or receipt["actual_device_fds"] != [str(Path(lane["device"]).resolve(strict=True))]
            or receipt["runtime_libraries"] != libraries):
        raise ValueError("Original allocator observation differs from its leased Fit request")
    return pin(result)


def _selected_compiler_descriptor(plugin, directory, device):
    """Export the SDK's actual leased-card compiler description."""
    from jaxlib import xla_client

    xla_client.load_pjrt_plugin_dynamically("tt", plugin)
    xla_client.initialize_pjrt_plugin("tt")
    client = xla_client.make_c_api_client("tt")
    fds = set()
    for entry in Path("/proc/self/fd").iterdir():
        try:
            target = os.readlink(entry)
        except FileNotFoundError:
            continue
        if target.startswith("/dev/tenstorrent/"):
            fds.add(target)
    if len(client.devices()) != 1 or fds != {device}:
        raise ValueError("Compiler system descriptor did not use the exact leased card")
    path = directory / "tt_pjrt_system_descriptor"
    if not path.is_file() or not path.stat().st_size:
        raise ValueError("The SDK did not emit a compiler system descriptor")
    # The SDK owns its temporary file. Keep independently pinned bytes.
    copy = directory.parent / "COMPILER_SYSTEM_DESCRIPTOR"
    with copy.open("xb") as stream:
        stream.write(path.read_bytes())
    return pin(copy)


def read_allocator_observation(identity):
    """Validate the pre-model stock allocator domain without granting fit."""
    if pin(identity["path"]) != identity:
        raise ValueError("Native allocator preflight changed before execution planning")
    receipt = read(identity["path"])
    memory = receipt["actual_allocator_observation"]
    banks, free = memory["bank_count"], memory["available_bytes"]
    if (receipt["status"] != "FRESH_SELECTED_DEVICE_ALLOCATOR_OBSERVATION"
            or receipt["device_closed"] is not True
            or receipt["no_model_tensor_allocation_training_or_PJRT_client"] is not True
            or receipt["physical_card"] != memory["device_identity"]
            or memory["largest_free_block_scope"] != "per_bank"
            or type(banks) is not int or banks <= 0
            or type(free) is not int or not 0 < free <= memory["total_bytes"]
            or not 0 < banks * memory["largest_free_block_bytes"] <= free):
        raise ValueError("Native allocator preflight does not describe its measured domain")
    return memory


def read_allocator_worker_topology(identity, *, compiler_descriptor):
    """Bind only the path-independent worker rows from the checked Fit receipt."""
    if identity is None:
        return None
    memory = read_allocator_observation(identity)
    receipt = read(identity["path"])
    workers = receipt.get(WORKER_TOPOLOGY)
    if workers is None:
        return None
    if receipt.get("compiler_system_descriptor_after_stock_observation") != compiler_descriptor:
        raise ValueError("Original worker coordinates accompany a different compiler system descriptor")
    bdf, index, _ = memory["device_identity"]
    mapping = receipt["logical_device_mapping"]
    if (receipt["actual_device_fds"] != [f"/dev/tenstorrent/{index}"]
            or mapping["requested_PCI_BDF"] != bdf or str(mapping["selected_physical_index"]) != index):
        raise ValueError("Original worker coordinate observation escaped its admitted card")
    return workers


def _run_fit_probe(request_path):
    from tt_finetune._runtime_bootstrap import activate_bundled_runtime
    from tt_finetune.runtime.native_runtime_artifact import require_inherited_native_lease
    from tt_finetune.text_data.core import write_json
    from .launch import device_health
    from .worker import loaded_file_paths

    request_pin = pin(request_path)
    request = read(request_path)
    lane = request["lane"]
    profile_pin = request["profile"]
    if pin(profile_pin["path"]) != profile_pin:
        raise ValueError("Original allocator probe profile changed")
    profile = read(profile_pin["path"])
    expected = [str(profile["global_lock"]),
                str(Path(profile["lock_state"]) / f"card-{lane['index']}.lock")]
    if lane not in profile["devices"] or request["lease_paths"] != expected:
        raise ValueError("Original allocator probe needs the exact admitted physical lane")
    lease = require_inherited_native_lease(request["descriptors"], request["lease_paths"])
    if (os.environ.get("LD_PRELOAD") or os.environ.get("TT_VISIBLE_DEVICES") != lane["bdf"]
            or any(os.environ.get(name) != lane["metal_root"]
                   for name in ("TT_METAL_HOME", "TT_METAL_RUNTIME_ROOT"))):
        raise ValueError("Original allocator probe needs the stock SDK and exact admitted runtime lane")
    device_health(lane)
    root = activate_bundled_runtime().resolve(strict=True)
    libraries = request["libraries"]
    for name, identity in libraries.items():
        if (root / "pjrt_plugin_tt" / name).resolve(strict=True) != Path(identity["path"]).resolve(strict=True) or pin(identity["path"]) != identity:
            raise ValueError("Original allocator probe SDK dependency changed: " + name)
    plugin = libraries["pjrt_plugin_tt.so"]["path"]
    ctypes.CDLL(plugin, mode=os.RTLD_NOW | os.RTLD_LOCAL)
    import ttnn

    if not Path(ttnn.__file__).resolve(strict=True).is_relative_to(root / "ttnn"):
        raise ValueError("Original allocator probe loaded a different TTNN package")
    basenames = {Path(name).name for name in libraries}
    mapped = {Path(path).resolve(strict=True) for path in loaded_file_paths()
              if Path(path).name in basenames}
    if mapped != {Path(identity["path"]).resolve(strict=True) for identity in libraries.values()}:
        raise ValueError("Original allocator probe loaded a different SDK library set")
    index = int(Path(lane["device"]).resolve(strict=True).name)
    physical = [lane["bdf"], str(index), lane.get("stable_id")]

    def close_device(device):
        try:
            ttnn.close_device(device)
        except BaseException as error:
            raise RuntimeError("ORIGINAL_ALLOCATOR_PROBE_OWNERS_QUARANTINED;NO_FURTHER_HARDWARE") from error

    observation, mapping, fds, workers = _observe(ttnn, index=index, physical_card=physical,
        close_device=close_device, observe_worker_topology=bool(request.get("compiler_descriptor")))
    mapping = dict(mapping, visible_cluster_PCIe_chip_mapping={
        str(logical_id): chip_id
        for logical_id, chip_id in mapping["visible_cluster_PCIe_chip_mapping"].items()
    })
    descriptor = (_selected_compiler_descriptor(plugin, Path(os.environ["TMPDIR"]), lane["device"])
                  if request.get("compiler_descriptor") else None)
    write_json(Path(request_path).with_name("RESULT.json"), dict(
        status="FRESH_SELECTED_DEVICE_ALLOCATOR_OBSERVATION", request=request_pin,
        actual_allocator_observation=observation, physical_card=physical,
        actual_device_fds=sorted(set(fds)), logical_device_mapping=mapping,
        inherited_lease=lease, runtime_libraries=libraries,
        no_model_tensor_allocation_training_or_PJRT_client=True, device_closed=True,
        **({WORKER_TOPOLOGY: workers} if workers is not None else {}),
        **({"compiler_system_descriptor_after_stock_observation": descriptor,
            "compiler_descriptor_scope": "STOCK_PJRT_AFTER_ALLOCATOR_CLOSE_UNDER_THE_SAME_LEASE"}
           if descriptor else {})),
        overwrite=False)


if __name__ == "__main__":
    _run_fit_probe(Path(sys.argv[1]))
