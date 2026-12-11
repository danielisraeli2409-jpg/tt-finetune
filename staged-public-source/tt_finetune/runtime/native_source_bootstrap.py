"""Register the selected SDK plugin in an isolated cold Source worker.

Automatic plugin discovery stays disabled so qualified compiler repairs can
retain their separate loader order. Plain workers register the same SDK's TT
plugin explicitly, before any device/client initialization.
"""
import importlib
import os
from pathlib import Path

from .native_input_tape import digest


def register_qualified_source_plugin(request):
    from .._runtime_bootstrap import activate_bundled_runtime

    selected = request["runtime_libraries"]["pjrt_plugin_tt.so"]
    library = Path(selected["path"]).resolve(strict=True)
    if digest(library) != selected["sha256"]:
        raise ValueError("Selected Source PJRT plugin changed before registration")
    configured = os.environ.get("TT_PJRT_PLUGIN_DIR")
    if configured is None or Path(configured).resolve(strict=True) != library.parent:
        raise ValueError("Source plugin environment differs from its qualified runtime")
    root = activate_bundled_runtime().resolve(strict=True)
    if root != library.parent.parent:
        raise ValueError("Source plugin Python SDK differs from its qualified runtime")
    # This is an isolated Source process. Register only its selected TT plugin;
    # avoid import-time discovery of another installed SDK or duplicate hooks.
    os.environ["XLA_REGISTER_INSTALLED_PLUGINS"] = "0"
    torch_xla = importlib.import_module("torch_xla")
    if torch_xla._XLAC._xla_runtime_is_initialized():
        raise ValueError("Source plugin registration requires an uninitialized XLA client")
    plugins = importlib.import_module("torch_xla.experimental.plugins")
    module = importlib.import_module("torch_plugin_tt")
    module_path = Path(module.__file__).resolve(strict=True)
    if module_path != (root / "torch_plugin_tt/__init__.py").resolve(strict=True):
        raise ValueError("Source TT plugin class came from a different Python SDK")
    plugin = module.TTPlugin()
    if Path(plugin.library_path()).resolve(strict=True) != library:
        raise ValueError("Source TT plugin class selected a different PJRT library")
    plugins.use_dynamic_plugins()
    plugins.register_plugin("TT", plugin)
    if torch_xla._XLAC._xla_runtime_is_initialized():
        raise ValueError("Source plugin registration unexpectedly initialized a device client")
    return dict(contract="QUALIFIED_COLD_SOURCE_TT_PLUGIN_REGISTRATION_V1",
                library=dict(path=str(library), sha256=selected["sha256"]),
                Python_plugin=dict(path=str(module_path), sha256=digest(module_path)),
                explicit_plugin="TT", automatic_plugin_discovery_required=False,
                device_client_initialized=False,
                source_arithmetic_or_compiler_options_changed=False)
