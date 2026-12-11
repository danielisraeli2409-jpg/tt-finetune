"""Relink recognized literal dataflow readers and validate their complete SDK descriptors."""

def rewrite_readers(program, directory, *, tool_authority, metadata_helper, transform,
                    report_name, contract, proof_key, metadata_profile=None,
                    compose_distinct_readers=False, require_raw_reader_inverse=False):
    """Use the existing literal reader linker and current SDK metadata parser."""
    import json
    from pathlib import Path
    import subprocess

    from .original_paged_reader_resources import source_module

    signed_json = source_module("prepare_generic_packed_window_701").signed_json
    semantics = source_module("prepare_packed_window_candidate_663").semantics
    from .structural import pin

    def read(path):
        return json.loads(Path(path).read_text())

    pending = []
    for module in program["modules"]:
        descriptor = read(module["metadata"]["path"])
        candidates = []
        sources = []
        for body in descriptor["programs"]:
            for operation in body["operations"]:
                if operation["type_type"] != "GenericOp":
                    continue
                for kernel in operation["type"]["program"].get("kernels", ()):
                    sources.append(kernel.get("source"))
                    if kernel["config_type"] != "ReaderKernelConfig" or kernel["source_type"] != "SOURCE_CODE":
                        continue
                    replacement = transform(kernel["source"], operation["type"], kernel)
                    if replacement is not None:
                        candidates.append((kernel, replacement))
        if not candidates:
            continue
        if len(candidates) > 1:
            if not compose_distinct_readers:
                raise ValueError("The literal reader linker requires one unambiguous reader per module")
            if any(sources.count(kernel["source"]) != 1 or replacement in sources
                   for kernel, (replacement, _) in candidates):
                raise ValueError("Composed reader rewrites require independent unique source strings")
        rewrites = []
        for kernel, (replacement, proof) in candidates:
            rewrites.append((kernel["source"], replacement, proof))
            kernel["source"] = replacement
        pending.append((module, descriptor, rewrites))
    if not pending:
        return program, None

    tool = read(tool_authority)
    if tool["exit_code"] != 0 or any(pin(tool[key]["path"]) != tool[key] for key in ("helper", "schema")):
        raise ValueError("The original literal reader linker or schema changed")
    directory.mkdir(exist_ok=False)
    emitted = []
    for module, descriptor, rewrites in pending:
        if pin(module["metadata"]["path"]) != module["metadata"]:
            raise ValueError("Literal reader metadata changed before rewrite")
        source_image = module["image"]
        if pin(source_image["path"]) != {k: v for k, v in source_image.items() if k != "binary_id"}:
            raise ValueError("Literal reader source image changed before rewrite")
        folder = directory / str(source_image["binary_id"])
        folder.mkdir()
        image = source_image["path"]
        proofs = []
        raw_inverse = {}
        if require_raw_reader_inverse and len(rewrites) != 1:
            raise ValueError("Original Reader inverse requires one literal source replacement")
        for index, (original, replacement, proof) in enumerate(rewrites):
            stage = folder
            if len(rewrites) > 1:
                stage = folder / str(index)
                stage.mkdir()
            before, after, updated = (stage / name for name in ("before.cpp", "after.cpp", "reader.ttnn"))
            before.write_text(original)
            after.write_text(replacement)
            def rewrite(source, destination, old_source, new_source):
                subprocess.run([tool["helper"]["path"], str(source), str(destination),
                                tool["schema"]["path"], str(old_source), str(new_source)],
                               check=True, capture_output=True, timeout=20)

            rewrite(image, updated, before, after)
            if require_raw_reader_inverse:
                inverse = stage / "undo.ttnn"
                comment = stage / "comment.cpp"
                temporary = stage / "canonical-comment.ttnn"
                canonical = stage / "canonical-original.ttnn"
                comment.write_text(original + "\n// Canonical raw-clone identity roundtrip only.\n")
                rewrite(updated, inverse, after, before)
                rewrite(image, temporary, before, comment)
                rewrite(temporary, canonical, comment, before)
                if inverse.read_bytes() != canonical.read_bytes() or replacement.encode() not in updated.read_bytes():
                    raise ValueError("Original Reader rewrite changed non-Reader bytes")
                raw_inverse = dict(reader_before=pin(before), reader_after=pin(after), inverse_image=pin(inverse),
                                   canonical_original_image=pin(canonical), all_non_reader_fields_raw_bit_exact=True)
            image = updated
            proofs.append(proof)
        evidence = proofs[0] if len(proofs) == 1 else {"independent_rewrites": proofs}
        emitted.append((module, descriptor, pin(image), evidence, raw_inverse))

    request = directory / "METADATA_REQUEST.json"
    metadata = directory / "metadata"
    request.write_text(json.dumps(dict(helper=metadata_helper, images=[row[2] for row in emitted],
                                       output=str(metadata))) + "\n")
    _extract_metadata(request, directory, metadata_profile)
    index = read(metadata / "index.json")
    replacements = {}
    changes = []
    for module, expected, image, proof, raw_inverse in emitted:
        metadata_pin = index[image["sha256"]]
        if signed_json(semantics(read(metadata_pin["path"]))) != signed_json(semantics(expected)):
            raise ValueError("A numerical kernel, descriptor, or ABI changed outside the reader")
        binary_id = module["image"]["binary_id"]
        updated = dict(module, image=dict(image, binary_id=binary_id), metadata=metadata_pin)
        replacements[binary_id] = updated
        changes.append({"original": module, "selected": updated, proof_key: proof, **raw_inverse})
    selected = dict(program, modules=[replacements.get(module["image"]["binary_id"], module)
                                      for module in program["modules"]], numerical_images_modified=True)
    report = directory / report_name
    report.write_text(json.dumps(dict(
        contract=contract,
        tool=pin(tool_authority), metadata_helper=metadata_helper,
        changes=changes, no_math_or_FIFO_change=True, device_acceptance=False,
    ), indent=2) + "\n")
    return selected, report


def _extract_metadata(request, directory, profile):
    if profile is None:
        from tt_finetune.native_compiler_metadata import extract

        extract(request)
        return

    import os
    import sys
    from .launch import sdk_library_directories, supervise

    environment = dict(os.environ, PYTHONSAFEPATH="1", PJRT_DEVICE="CPU", TORCH_DEVICE_BACKEND_AUTOLOAD="0",
                       USE_TORCH_XLA="0", LD_LIBRARY_PATH=os.pathsep.join(sdk_library_directories(profile)))
    environment.pop("LD_PRELOAD", None)
    if supervise([sys.executable, "-B", "-m", "tt_finetune.native_compiler_metadata", str(request)],
                 environment=environment, descriptors=(), job=directory, lane=None, profile=profile):
        raise RuntimeError("Original Reader metadata extraction failed. See " + str(directory / "runtime.log"))
