"""Relocate only the original paged Reader component and its exact authorities."""

import builtins
from pathlib import Path
import shutil
from types import ModuleType

from .structural import pin, read
from . import liveness, original_streamed_owner_lifetimes


_ROOT = Path(__file__).with_name("resources") / "original-paged-readers"
_AUTHORITY = _ROOT / "AUTHORITY.json"


def resources():
    authority = read(_AUTHORITY)
    if authority["schema"] != "ORIGINAL_PAGED_LITERAL_READER_RESOURCES_V1":
        raise ValueError("Unknown original paged Reader authority")
    return authority, pin(_AUTHORITY)


def checked(item):
    import tt_finetune

    if "package_path" in item:
        root, name = Path(tt_finetune.__file__).resolve().parent, item["package_path"]
    else:
        root, name = _ROOT.resolve(), item["path"]
    source = (root / name).resolve()
    if not source.is_relative_to(root):
        raise ValueError("Original paged Reader resource escaped its package")
    identity = pin(source)
    if identity["sha256"] != item["sha256"]:
        raise ValueError("Original paged Reader resource changed: " + name)
    return identity


def source_module(name):
    """Use the unchanged original sources with their declared internal imports."""
    authority, _ = resources()
    loaded = {}

    def resolve(name):
        if name in loaded:
            return loaded[name]
        identity = checked(authority["sources"][name])
        module = ModuleType(name)
        module.__file__ = identity["path"]
        module.__dict__["__builtins__"] = dict(vars(builtins), __import__=component_import)
        loaded[name] = module
        exec(compile(Path(module.__file__).read_bytes(), module.__file__, "exec"), module.__dict__)
        return module

    def component_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0:
            if name in authority["sources"]:
                return resolve(name)
            if name == "plan_streamed_owner_retirement_1678":
                return original_streamed_owner_lifetimes
            if name == "compile_variant_completion_liveness_685":
                return liveness
            if name == "qualify_reporting_followup":
                from .optimization import save

                component = ModuleType(name)
                component.save = save
                component.sha = lambda path: pin(path)["sha256"]
                return component
        return builtins.__import__(name, globals, locals, fromlist, level)

    return resolve(name)


def tool_authority(directory):
    """Validate and place the existing executable in private preparation storage."""
    from .optimization import save

    authority, identity = resources()
    original = authority["reader_tool"]
    keys = ("source", "helper", "raw_clone", "qualified_parent_raw_clone", "qualified_schema", "schema")
    tool = {key: checked(original[key]) for key in keys}
    if original["exit_code"] != 0 or original["only_exact_source_string_replaced_no_descriptor_mutation"] is not True:
        raise ValueError("Original paged Reader tool is missing its literal build proof")
    directory.mkdir()
    helper = directory / "rewrite_literal_reader"
    shutil.copyfile(tool["helper"]["path"], helper)
    helper.chmod(0o700)
    packaged = tool["helper"]
    tool["helper"] = pin(helper)
    if tool["helper"]["sha256"] != packaged["sha256"]:
        raise ValueError("Original paged Reader tool changed during relocation")
    result = directory / "BUILD.json"
    save(result, dict(original, **tool, packaged=packaged, qualification=identity))
    return pin(result)
