"""Produce the installed host bindings from verified upstream build inputs."""
import json
from pathlib import Path
import subprocess

from portable import HERE, LOCK, check, sha, unpack


def embedding(package, vendor, work):
    """The predecessor used a TLS dialect newer than the minimum host ABI."""
    recipe = HERE/"embedding-gnu.json"
    rules = json.loads(recipe.read_bytes())
    target = work/"embedding_bw_repair.so"
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    sources, = (package/"_resources/sdk_repairs/embedding_backward_descriptor").glob("*/build-source")
    if set(p.name for p in sources.iterdir()) != rules["sources"].keys():
        raise ValueError("Unrecognized embedding implementation")
    for name, expected in rules["sources"].items():
        check(sources/name, expected)
    command = [part.format(package=package, sdk=vendor, build=work) for part in rules["argv"]]
    subprocess.run(command, check=True, cwd=work)
    if "GLIBC_ABI_GNU2_TLS" in subprocess.check_output(["readelf","-V",target], text=True):
        raise ValueError("Unexpected host TLS dependency")
    return target, dict(recipe=sha(recipe), compiler=sha(command[0]), rebuilt=sha(target))


def deploy(source, inputs, cache, work, native):
    lock = json.loads(LOCK.read_bytes())
    package = source/"tt_finetune"
    build = work/"portable"
    build.mkdir()
    provider = unpack(inputs, cache)
    base = cache / lock["derivation"]["original_bundle_id"]
    vendor = base/"site-packages/pjrt_plugin_tt"
    if native["sdk_bundle_id"] != base.name:
        raise ValueError("Wrong host build SDK")
    for name, row in lock["sdk_elfs"].items():
        check(vendor/name, row["before"])
        check(provider.vendor/name, row["after"])
        if (provider.vendor/name).stat().st_size != row["bytes"]:
            raise ValueError("Wrong portable SDK ELF extent")
    sfpi = HERE/"sfpi-substitution.json"
    check(sfpi, lock["sfpi"]["receipt_sha256"])
    evidence = json.loads(sfpi.read_bytes())
    before = evidence["compiler_checks"]["old"]
    after = evidence["compiler_checks"]["debian"]
    if (not evidence["same_four_source_revisions"] or not evidence["target_text_exact_for_two_probes"]
            or before["version"] != after["version"]
            or before["target_text_sha256"] != after["target_text_sha256"]):
        raise ValueError("Unverified SFPI target or version change")
    compiler = "toolchains/sfpi-7.71/compiler/bin/riscv-tt-elf-g++"
    check(base/compiler, before["compiler_sha256"])
    check(provider.root/compiler, after["compiler_sha256"])
    replacement, proof = embedding(package, vendor, build)
    host = package/"_resources/native_prebuilt"
    manifest = host/"manifest.json"
    predecessor = sha(manifest)
    check(package/"_resources/native_runtime/manifest.json", native["source"]["manifest_sha256"])
    doc = dict(schema="TTF_ELF_BINDING_V1", sdk=lock["sdk_elfs"], engine={},
               bundle_id=lock["bundle_id"], precursor=base.name, patchelf=sha(provider.tool),
               runtime_manifest=native["source"]["manifest_sha256"],
               embedding_build=proof, original_host=predecessor, sfpi=evidence["compiler_checks"],
               inherited_release_acceptance=False)
    libraries = {"embedding_bw_repair.so", "libbn_statistics_cow_effects.so",
                 "metadata.so", "unified_native.so", "public_program_metadata_001.so"}
    for name in sorted(libraries):
        path, = source.rglob(name)
        relative = path.relative_to(source).as_posix()
        if path.is_symlink():
            raise ValueError("Unsafe deployment source")
        original = sha(path)
        if name == "unified_native.so" and "GLIBC_ABI_GNU2_TLS" in subprocess.check_output(
                ["readelf", "-V", path], text=True):
            raise ValueError("Rebuild the Native host with the portable TLS recipe")
        target = build/("bound-"+name)
        deployed = provider.bind(replacement if name == replacement.name else path, target, "$ORIGIN")
        target.chmod(path.stat().st_mode & 0o755)
        target.replace(path)
        doc["engine"][relative] = dict(before=original,after=deployed,bytes=path.stat().st_size)
        if path.parent == host:
            if native["files"][name]["sha256"] != original:
                raise ValueError("Wrong prebuilt binary")
            native["files"][name].update(sha256=deployed,bytes=path.stat().st_size)
    record = package/"_resources/elf-bindings.json"
    with record.open("x") as f:
        json.dump(doc,f,sort_keys=True,indent=2)
    module = package/"runtime/native_portable_elf.py"
    key = "RELOCATION_SHA256 = None"
    text = module.read_text()
    if text.count(key) != 1:
        raise ValueError("Invalid or already sealed runtime")
    module.write_text(text.replace(key, "RELOCATION_SHA256 = " + repr(sha(record))))
    native.update(sdk_bundle_id=doc["bundle_id"], elf_bindings_sha256=sha(record))
    manifest.write_text(json.dumps(native, sort_keys=True, indent=2)+"\n")
    return native


def abi(work, source, vendor, primary, deferred):
    """Read only actual x86-64 version requirements, including controller DSOs."""
    import re
    needs = {}
    files = 0
    extra = set()
    for name, root in (("sdk",vendor),("deferred",work/"seal-verification"/deferred),
                       ("engine",source/"native_engine"), ("api",source/"tt_finetune")):
        for p in sorted(root.rglob("*")):
            if p.is_symlink() or not p.is_file():
                continue
            with p.open("rb") as f:
                header = f.read(20)
            if not header.startswith(b'\x7fELF\x02\x01') or header[18:20] != b'>\0':
                continue
            files += 1
            owner = name + "/" + p.relative_to(root).as_posix()
            versions = subprocess.check_output(["readelf","-WV",p],text=True)
            if "Version needs section" not in versions:
                continue
            for required in re.findall(r"Name: (\S+)", versions.split("Version needs section")[1]):
                v = re.fullmatch(r"(GLIBCXX|GLIBC|CXXABI|GCC)_([\d.]+)",required)
                if not v:
                    extra.add(required)
                    continue
                group, text = v.groups()
                needs.setdefault(group,{}).setdefault(tuple(map(int,text.split("."))),set()).add(owner)
    output = work/"HOST_ABI.json"
    floor = {key:dict(required=".".join(map(str,max(table))), consumers=sorted(table[max(table)]))
             for key,table in needs.items()}
    output.write_text(json.dumps(dict(schema="tt-finetune-host-elf-symbol-floors-v1",
        sdk_bundle_id=primary,deferred_bundle_id=deferred,python_abi="cp312",
        architecture="Linux x86_64", compiled_host_symbols_only=True, elf_images_read=files,
        version_needs=floor,additional_versions=sorted(extra)),indent=2)+"\n")
    return output
