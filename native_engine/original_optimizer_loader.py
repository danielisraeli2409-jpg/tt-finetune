"""Load an admitted original module without publishing its bare name."""
from __future__ import annotations

import builtins
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from hashlib import sha256
import importlib
import importlib.util
import runpy
import json
from pathlib import Path
import sys
from threading import RLock

LOCK = RLock()
ACTIVE = ContextVar("original_optimizer_loader", default=None)


class OriginalHelpers:
    """Use one closed module roster for local callers and the child entry point."""

    def __init__(self, root, reference=None):
        from .original_optimizer_resources import checked_binding, digest

        self.root = Path(root).resolve(strict=True)
        binding_path = self.root / "PACKAGE_BINDING.json"
        self.reference = reference or {"path": str(binding_path), "sha256": digest(binding_path)}
        bound, binding = checked_binding(self.reference)
        if self.root != bound:
            raise ValueError("Original optimizer package root does not match its pin")
        authority = json.loads(Path(binding["artifact_authority"]).read_bytes())
        self.assets = authority["assets"]
        self.receipts = authority["receipts"]
        prefix_hash = sha256(str(self.root).encode()).hexdigest()
        self.prefix = "native_engine._original_optimizer_" + prefix_hash + "."
        with (self.root / "MODULES.json").open() as stream:
            self.modules = json.load(stream)

    @contextmanager
    def scope(self):
        token = ACTIVE.set(self)
        try:
            yield
        finally:
            ACTIVE.reset(token)

    def asset(self, relative):
        from .original_optimizer_resources import digest

        expected = self.assets[relative]
        path = (self.root / relative).resolve(strict=True)
        if not path.is_relative_to(self.root) or digest(path) != expected:
            raise ValueError(f"Original optimizer packaged artifact changed: {relative}")
        return {"path": str(path), "sha256": expected}

    def original_receipt(self, relative):
        from .original_optimizer_resources import BUNDLE, _owned, _verify

        # Provenance may pin the original bytes while the executing tool
        # reads the relocated copy in the private resource directory.
        root = (BUNDLE / "receipts").resolve(strict=True)
        path = _owned(root, relative)
        expected = self.receipts[relative]["sha256"]
        _verify(path, expected)
        return {"path": str(path), "sha256": expected}

    def _source(self, name):
        if not name.isidentifier() or name not in self.modules:
            raise ModuleNotFoundError(name, name=name)
        relative = self.modules[name]["file"]
        source = (self.root / relative).resolve(strict=True)
        if source.parent != self.root or source.name != name + ".py":
            raise ValueError(f"Invalid package source path for {name}")
        content = source.read_bytes()
        if sha256(content).hexdigest() != self.modules[name]["sha256"]:
            raise ValueError(f"Package source changed for {name}")
        return source, content

    def _import(self, name, globals=None, locals=None, fromlist=(), level=0):
        if level == 0 and name in self.modules:
            return self.load(name)
        return builtins.__import__(name, globals, locals, fromlist, level)

    def _namespace(self):
        return dict(vars(builtins), __import__=self._import)

    def load(self, name):
        with LOCK:
            source, content = self._source(name)
            qualified = self.prefix + name
            if qualified in sys.modules:
                module = sys.modules[qualified]
                if Path(module.__file__) != source:
                    raise ImportError(f"Unowned private module {qualified}")
                return module
            spec = importlib.util.spec_from_file_location(qualified, source)
            module = importlib.util.module_from_spec(spec)
            module.__dict__["__builtins__"] = self._namespace()
            sys.modules[qualified] = module
            try:
                exec(compile(content, str(source), "exec"), module.__dict__)
            except BaseException:
                del sys.modules[qualified]
                raise
            return module

    def namespace(self, source):
        path, data = self._source(Path(source).stem)
        if path != Path(source).resolve(strict=True):
            raise ValueError("The original optimizer helper escaped its resource binding")
        module = {"__name__": self.prefix + path.stem, "__file__": str(path), "__package__": None,
                  "__builtins__": self._namespace()}
        exec(compile(data, str(path), "exec"), module)
        return module

    def globals_for(self, source):
        path, _ = self._source(Path(source).stem)
        if path != Path(source).resolve(strict=True):
            raise ValueError("The original optimizer wrapper has a different source authority")
        return {"__builtins__": self._namespace()}

    def child_command(self, source, arguments, *, wrapper=None, wrapper_arguments=()):
        related = [str(source), *map(str, arguments)]
        if wrapper is not None:
            related = ["--wrapper", str(wrapper), *wrapper_arguments, *related]
        elif Path(source).resolve().parent == Path(__file__).resolve().parent:
            related.insert(0, "--engine-source")
        return [sys.executable, "-B", "-m", "native_engine.original_optimizer_loader",
                str(self.root), self.reference["sha256"], *related]

    def bound_command(self, adapter, *, original, wrapper=None, arguments=()):
        return [sys.executable, "-B", "-m", "native_engine.original_optimizer_loader",
                str(self.root), self.reference["sha256"], "--bound-source",
                str(adapter), str(original), str(wrapper) if wrapper is not None else "", *map(str, arguments)]


def original_module(name):
    loader = ACTIVE.get()
    return importlib.import_module(name) if loader is None else loader.load(name)


def original_scope(reference):
    if reference is None:
        return nullcontext()
    loader = ACTIVE.get()
    if loader is None or loader.reference != reference:
        loader = OriginalHelpers(Path(reference["path"]).parent, reference)
    return loader.scope()


def original_reference(identity):
    """Resolve a declared original artifact while keeping its recorded digest."""
    loader = ACTIVE.get()
    if loader is None:
        return identity
    original = Path(identity["path"])
    suffix = original.as_posix()
    matches = [(loader.asset, name) for name, checksum in loader.assets.items()
               if checksum == identity["sha256"] and suffix.endswith("/" + name)]
    matches.extend((loader.original_receipt, name) for name, receipt in loader.receipts.items()
                   if receipt["sha256"] == identity["sha256"] and suffix.endswith("/" + name))
    if len(matches) != 1:
        raise ValueError(f"Original optimizer artifact has no exact packaged match: {original.name}")
    resolve, name = matches[0]
    return resolve(name)


def original_source(name):
    loader = ACTIVE.get()
    if loader is not None:
        return loader._source(name)[0]
    spec = importlib.util.find_spec(name)
    return None if spec is None else Path(spec.origin)


def original_namespace(path):
    loader = ACTIVE.get()
    return runpy.run_path(str(path)) if loader is None else loader.namespace(path)


def original_globals(path):
    loader = ACTIVE.get()
    return {} if loader is None else loader.globals_for(path)


def run_original_main(source):
    loader = ACTIVE.get()
    if loader is None:
        runpy.run_path(str(source), run_name="__main__")
        return
    path, content = loader._source(Path(source).stem)
    if path != Path(source).resolve(strict=True):
        raise ValueError("The original optimizer child was given a different source authority")
    namespace = dict(loader.globals_for(path), __name__="__main__", __file__=str(path), __package__=None)
    exec(compile(content, str(path), "exec"), namespace)


def _main():
    root = Path(sys.argv[1])
    reference = {"path": str(root / "PACKAGE_BINDING.json"), "sha256": sys.argv[2]}
    loader = OriginalHelpers(root, reference)
    arguments = sys.argv[3:]
    with loader.scope():
        if arguments[0] == "--wrapper":
            _, path, *rest = arguments
            path = str(Path(path).resolve(strict=True))
            sys.argv = [path, *rest]
            runpy.run_path(path, run_name="__main__")
        elif arguments[0] == "--engine-source":
            _, path, *rest = arguments
            source = Path(path).resolve(strict=True)
            if source.parent != Path(__file__).resolve().parent:
                raise ValueError("Original optimizer command is outside its installed engine")
            sys.argv = [str(source), *rest]
            runpy.run_path(str(source), run_name="__main__")
        elif arguments[0] == "--bound-source":
            _, adapter, original, wrapper, *rest = arguments
            source = Path(adapter).resolve(strict=True)
            authority = Path(original).resolve(strict=True)
            names = (source.name, authority.name)
            if names == ("bound-original-static-tile.py", "prepare_static_tile_multiprogram_1475.py"):
                if wrapper or len(rest) != 6 or rest[::2] != ['--run', '--cell', '--output']:
                    raise ValueError("Unrecognized original static-tile adapter arguments")
            elif names == ("bound-original-tiled-concat.py", "prepare_tiled_concat_variant_1264.py"):
                if wrapper or len(rest) != 8 or rest[::2] != ["--image", "--metadata", "--descriptor", "--output"]:
                    raise ValueError("Unrecognized tiled-concat adapter arguments")
            elif names != ("bound-outer-layout-census.py", "inspect_repeated_outer_layout10667.py") or rest:
                raise ValueError("Unrecognized original optimizer I/O adapter")
            sys.argv = [str(source), *rest]
            namespace = dict(loader.globals_for(authority), __name__="__main__",
                             __file__=str(source), __package__=None)
            if wrapper:
                from . import cached_destination_census

                if Path(wrapper).resolve() != Path(cached_destination_census.__file__).resolve():
                    raise ValueError("Unrecognized original optimizer I/O adapter proof wrapper")
                original_module("pure_tiled_writer_contract10630").activate()
                proof = cached_destination_census.opaque_cached_destinations()
            else:
                proof = nullcontext()
            with proof:
                exec(compile(source.read_bytes(), str(source), "exec"), namespace)
        else:
            source, *rest = arguments
            sys.argv = [source, *rest]
            run_original_main(source)


if __name__ == "__main__":
    from native_engine.original_optimizer_loader import _main

    _main()
