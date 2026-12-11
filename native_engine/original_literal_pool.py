"""Fit handoff for the original 2793 file-backed initializer writer."""

import hashlib
import os
from pathlib import Path
from shutil import disk_usage

from .structural import pin


PROOF = "original_prelaunch_literal_pool"
SOURCE = "CPU_initializer_source"
ORIGIN = "ORIGINAL_HOST_CREATOR_ARGUMENTS;NEVER_DEVICE_READBACK_WORDS"


def _segments(program):
    return {name: row for name, row in program["initializers"].items()
            if row["kind"] == "CPU_creator_segment"}


def _copy_literal(fd, offset, size, row, output):
    # The dense branch of compact_cpp_literal_initializers_2793.py.
    digest = hashlib.sha256()
    for done in range(0, size, 4 << 20):
        count = min(4 << 20, size - done)
        raw = os.pread(fd, count, offset + done)
        if len(raw) != count:
            raise ValueError("TRUNCATED_CPU_LITERAL")
        digest.update(raw)
        output.write(raw)
    if digest.hexdigest() != row["sha256"]:
        raise ValueError("ORIGINAL_CPU_LITERAL_WORDS_CHANGED")


def prepare(program, *, directory):
    """Compact the still-file-backed creators after the verified zero-tail pass."""
    from compact_cpp_literal_initializers_2793 import identity

    if not program.get("HOST_literal_storage_recipe", {}).get("exact_current_source_proof"):
        return program
    owners = [
        program.get("source_initial_optimizer_owner_proof", {}),
        *program.get("source_initial_optimizer_owner_proofs_by_lane", ()),
    ]
    # The original in-place audit pins the file and literal offsets to Source.
    if any("source_CPU_initializers" in owner for owner in owners):
        return program
    segments = _segments(program)
    if not segments:
        return program
    if (program["trace_replay"] or not program["all_submit_inputs_MAY_READ_WRITE"]
            or not program["no_physical_alias_or_readonly_credit"]):
        raise ValueError("Original literal storage requires independently owned inputs")

    directory = Path(directory)
    source = Path(program[SOURCE]["path"])
    retained = {}
    pool = directory / "CPU_LITERAL_WORDS.bin"
    with source.open("rb") as original:
        fd = original.fileno()
        before = identity(os.fstat(fd))
        for row in segments.values():
            offset, size = row["offset"], row["bytes"]
            if (row["origin"] != ORIGIN or type(offset) is not int or type(size) is not int
                    or not 0 <= offset <= before[2] or not 0 < size <= min(16 << 30, before[2] - offset)):
                raise ValueError("Invalid original CPU literal source range")
        required = sum(row["bytes"] for row in segments.values())
        if disk_usage(directory.parent).free < required + (1 << 30):
            raise OSError("HOST RESOURCE LIMIT: original compact initializer pool needs its data plus 1 GiB free disk reserve")
        directory.mkdir()
        try:
            cursor = 0
            with pool.open("xb") as output:
                for name, row in segments.items():
                    _copy_literal(fd, row["offset"], row["bytes"], row, output)
                    retained[name] = dict(row, offset=cursor)
                    cursor += row["bytes"]
            if before != identity(os.fstat(fd)) or before != identity(source.stat()):
                raise ValueError("CPU_LITERAL_SOURCE_MUTATED_DURING_PROOF")
            if pool.stat().st_size != cursor:
                raise ValueError("Invalid original compact initializer pool size")
            compact = pin(pool)
        except Exception:
            pool.unlink(missing_ok=True)
            directory.rmdir()
            raise
    return dict(program, **{
        SOURCE: compact,
        "initializers": dict(program["initializers"], **retained),
        PROOF: dict(writer=pin(__file__), original=pin(identity.__code__.co_filename),
                    source=program[SOURCE],
                    offsets=[[name, row["offset"]] for name, row in segments.items()]),
    })


def verify(program):
    """Check the generated pool and restore the old backing for Source ancestry."""
    from compact_cpp_literal_initializers_2793 import identity

    import ast

    proof = program[PROOF]
    writer = proof["writer"]
    current = pin(__file__)
    if proof["original"] != pin(identity.__code__.co_filename):
        raise ValueError("Original compact initializer producer changed")
    if writer != current:
        if pin(writer["path"]) != writer:
            raise ValueError("Archived compact initializer writer changed")

        def writer_code(path):
            module = ast.parse(Path(path).read_text())
            return [ast.dump(node) for node in module.body if not (
                isinstance(node, ast.FunctionDef) and node.name == "verify"
            )]

        # A relocated verifier may check old pools. Verify the complete
        # writer implementation independently of the verifier's own code.
        if writer_code(writer["path"]) != writer_code(current["path"]):
            raise ValueError("Original compact initializer writer changed")
    segments = _segments(program)
    offsets = dict(proof["offsets"])
    if not segments or len(offsets) != len(proof["offsets"]) or segments.keys() != offsets.keys():
        raise ValueError("Original compact initializer ownership changed")
    pool = Path(program[SOURCE]["path"])
    with pool.open("rb") as stream:
        before = identity(os.fstat(stream.fileno()))
        full = hashlib.sha256()
        cursor = 0
        for name in offsets:
            row = segments[name]
            size = row["bytes"]
            if (row["origin"] != ORIGIN or type(size) is not int or type(row["offset"]) is not int
                    or row["offset"] != cursor or not 0 < size <= min(16 << 30, before[2] - cursor)):
                raise ValueError("Original compact initializer storage ranges changed")
            digest = hashlib.sha256()
            for done in range(0, size, 4 << 20):
                count = min(4 << 20, size - done)
                raw = stream.read(count)
                if len(raw) != count:
                    raise ValueError("TRUNCATED_CPU_LITERAL")
                digest.update(raw)
                full.update(raw)
            if digest.hexdigest() != row["sha256"]:
                raise ValueError("ORIGINAL_CPU_LITERAL_WORDS_CHANGED")
            cursor += size
        if (cursor != before[2] or full.hexdigest() != program[SOURCE]["sha256"]
                or before != identity(os.fstat(stream.fileno())) or before != identity(pool.stat())):
            raise ValueError("Original compact initializer backing changed")
    previous = dict(program, **{
        SOURCE: proof["source"],
        "initializers": dict(program["initializers"], **{
            name: dict(row, offset=offsets[name]) for name, row in segments.items()
        }),
    })
    del previous[PROOF]
    return previous
