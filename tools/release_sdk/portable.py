"""Bind the reconstructed SDK to the pinned portable upstream runtime.

Use the original file names for explicit dlopen and the portable provider's
SONAME for all links, including the replacement TTNN/Metal providers. This
prevents a plugin loading a second allocator under its portable name.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
from zipfile import ZipFile

from build import HERE, check, sha, runtime_resolver

LOCK = HERE / "portable-primary.json"
SYSTEM = frozenset(("libc.so.6", "libm.so.6", "libstdc++.so.6", "libgcc_s.so.1",
                    "libpthread.so.0", "librt.so.1", "libdl.so.2", "ld-linux-x86-64.so.2"))


def unpack(inputs, work):
    data = json.loads(LOCK.read_bytes())
    tool = inputs / data["patchelf"]["filename"]
    check(tool, data["patchelf"]["sha256"])
    wheels = {}
    for name, row in data["packages"].items():
        file = inputs / "portable-primary" / row["filename"]
        check(file, row["sha256"])
        wheels[name.replace("-", "_")] = file
    with ZipFile(wheels["tt_finetune_runtime"]) as z:
        manifest = json.loads(z.read("tt_finetune_runtime/_manifest.json"))
    if (manifest["portable_derivation"] != data["derivation"]
            or manifest["sfpi_substitution"] != data["sfpi"]):
        raise ValueError("Unknown portable SDK derivation")
    def opener(part):
        with ZipFile(wheels[part["package"]]) as z:
            return z.open(f"{part['package']}/{part['resource']}")
    root = runtime_resolver.ensure_bundle(manifest, data["bundle_id"], cache_base=work, opener=opener)
    return Providers(root, tool)


def dynamic(path):
    return subprocess.check_output(["readelf", "-Wd", path], text=True)


def elf(path):
    headers = subprocess.check_output(["readelf", "-WS", path], text=True)
    sections, instructions = {}, {}
    with path.open("rb") as stream:
        for line in headers.splitlines():
            info = re.match(r"\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+(\w+)\s+(\w+)\s+(\w+)\s+\w+\s+(\S+)", line)
            if not info:
                continue
            name, address, offset, length, flags = info.groups()
            begin, count = int(address,16), int(length,16)
            sections[name] = begin, count
            if "X" in flags:
                stream.seek(int(offset,16))
                instructions[name] = hashlib.sha256(stream.read(count)).hexdigest()
    if ".text" not in instructions:
        raise ValueError(f"Missing code in {path}")
    tags = dynamic(path)
    targets = {}
    for tag, value in re.findall(r"\((INIT|FINI|INIT_ARRAY|FINI_ARRAY|PREINIT_ARRAY)\)\s+(0x\w+)", tags):
        addr, size = sections["." + tag.lower()]
        delta = int(value,16) - addr
        if not 0 <= delta < size:
            raise ValueError(f"Invalid {tag} pointer in {path}")
        targets[tag] = delta
    def table(name):
        return re.findall(r"\(" + name + r"\)[^\n]*?\[(.*?)\]", tags)
    return dict(code=instructions, init=targets, needed=table("NEEDED"),
                soname=table("SONAME"), rpath=table("RUNPATH")+table("RPATH"))


class Providers:
    def __init__(self, root, tool):
        self.root = root
        self.tool = tool
        self.vendor = root/"site-packages/pjrt_plugin_tt"
        self.search = [self.vendor/"lib64", self.vendor.parent/"pjrt_plugin_tt.libs",
                       root/"compat", root/"compat/host"]

    @lru_cache(maxsize=128)
    def resolve(self, name):
        if name in SYSTEM:
            return name
        if Path(name).name != name:
            raise ValueError(f"Non-relocatable provider {name}")
        file = next((d/name for d in self.search if (d/name).is_file()), None)
        if file is None or not file.resolve(strict=True).is_relative_to(self.root):
            raise ValueError(f"Unknown SDK provider {name}")
        soname, = re.findall(r"\(SONAME\)[^\n]*?\[(.*?)\]", dynamic(file))
        if ("-ttf-" not in soname or Path(soname).name != soname
                or not (file.resolve().parent/soname).samefile(file)):
            raise ValueError(f"Missing provider alias for {name}")
        return soname

    def bind(self, source, target, runpath, *, provider=False):
        """Recheck all loader edges, code and init/fini offsets after patchelf."""
        original = elf(source)
        options = []
        expected = dict(original, rpath=[runpath], needed=[])
        if provider:
            name, = original["soname"]
            alias = self.resolve(name)
            options += ["--set-soname", alias]
            expected["soname"] = [alias]
        for key in original["needed"]:
            if key == "libpython3.12.so.1.0":
                # Loaded exclusively into the owning CPython process.
                options += ["--remove-needed",key]
                continue
            name = self.resolve(key)
            expected["needed"].append(name)
            if name != key:
                options += ["--replace-needed",key,name]
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        shutil.copyfile(source, target)
        subprocess.run([self.tool, *options, "--set-rpath",runpath,target],check=True)
        actual = elf(target)
        for k,v in expected.items():
            if actual[k] != v:
                raise ValueError(f"Changed {k} during portable binding of {target.name}")
        if provider:
            (target.parent/alias).symlink_to(target.name)
        return sha(target)
