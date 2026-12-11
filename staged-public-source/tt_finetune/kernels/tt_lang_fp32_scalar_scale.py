"""Exact resident FP32 scalar scale for arbitrary positive attention scales."""

from __future__ import annotations

from functools import lru_cache
import hashlib
from pathlib import Path
import struct
from typing import Callable

import torch

from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_frozen_linear_lora import BLACKHOLE_P150A_GRID


ttl = None
tt_lang_operation = None


def _load_runtime() -> None:
    global ttl, tt_lang_operation
    if ttl is not None and tt_lang_operation is not None:
        return
    try:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("FP32 scalar scale requires TT-XLA") from exc
    ttl = ttl_module
    tt_lang_operation = decorator


def _replace_sources(program, *, jobs: int, scalar_bits: int) -> None:
    closure = program.__closure__ or ()
    for name, cell in zip(program.__code__.co_freevars, closure):
        if name != "cache" or not isinstance(cell.cell_contents, dict):
            continue
        for compiled in cell.cell_contents.values():
            if len(compiled.cb_configs) != 2:
                raise RuntimeError(
                    "FP32 scalar scale expected two CBs, got "
                    f"{len(compiled.cb_configs)}"
                )
            compiled.num_pipe_sync_semaphores = 0
            jobs_per_core = -(-jobs // 110)
            cpp = Path(__file__).with_name("cpp")
            replacements = {
                "@JOBS@": str(jobs),
                "@JOBS_PER_CORE@": str(jobs_per_core),
                "@SCALAR_BITS@": f"0x{scalar_bits:08x}u",
            }
            for path, thread in compiled.kernel_paths:
                target = Path(path)
                if thread == "compute":
                    target.write_text("void kernel_main() {}\n", encoding="utf-8")
                    continue
                kind = "reader" if "read" in target.name else "writer"
                source = (cpp / f"fp32_scalar_scale_{kind}.cpp").read_text()
                for marker, value in replacements.items():
                    source = source.replace(marker, value)
                target.write_text(source, encoding="utf-8")
        break


@lru_cache(maxsize=16)
def build_fp32_scalar_scale(
    *, rows: int, columns: int, scale: float,
) -> Callable:
    """Build the resident equivalent of canonical TTNN FP32 scalar multiply.

    TTNN's accepted Blackhole path rounds the FP32 multiply result one ULP
    toward zero after its arithmetic result.  The data-movement kernel below
    reproduces both IEEE round-to-nearest-even multiplication and that
    observable final packing boundary without materializing a scalar tensor
    or moving the score matrix through DRAM.
    """

    if rows <= 0 or columns <= 0 or rows % 32 or columns % 32:
        raise ValueError("FP32 scale dimensions must be positive and tile aligned")
    scalar = float(torch.tensor(scale, dtype=torch.float32).item())
    scalar_bits = struct.unpack("<I", struct.pack("<f", scalar))[0]
    exponent = (scalar_bits >> 23) & 0xFF
    if scalar_bits & 0x80000000 or exponent in {0, 0xFF}:
        raise ValueError("resident FP32 scale requires a positive normal scalar")

    _load_runtime()
    jobs = (rows // 32) * (columns // 32)

    @ttl.operation(grid=BLACKHOLE_P150A_GRID)
    def _program(source, output):
        incoming = ttl.make_dataflow_buffer_like(
            source, shape=(1, 1), block_count=1
        )
        scaled = ttl.make_dataflow_buffer_like(
            output, shape=(1, 1), block_count=1
        )

        @ttl.datamovement()
        def read():
            with incoming.reserve() as tile:
                tx = ttl.copy(source[0, 0, 0:1, 0:1], tile); tx.wait()

        @ttl.compute()
        def compute():
            with incoming.wait() as value:
                with scaled.reserve() as result:
                    result.store(ttl.math.typecast(value, torch.float32))

        @ttl.datamovement()
        def write():
            with scaled.wait() as tile:
                tx = ttl.copy(tile, output[0, 0, 0:1, 0:1]); tx.wait()

    variant = hashlib.sha256(
        f"fp32-scalar:{rows}:{columns}:{scalar_bits:08x}:v1".encode()
    ).hexdigest()[:16]

    @tt_lang_operation(
        operation_id=f"tt_finetune.fp32_scalar_scale.{variant}",
        arg_roles=("in", "out"),
        version_tag=f"fp32-scalar-scale-{variant}-v1",
    )
    def operation(source, output):
        _clear_ttl_compile_wrapper_cache(_program)
        result = _program(source, output)
        _replace_sources(_program, jobs=jobs, scalar_bits=scalar_bits)
        return result

    operation.output_shape = (rows, columns)
    operation.raw_tiles = jobs
    operation.scale = scalar
    operation.scalar_bits = scalar_bits
    operation._ttl_program = _program
    return operation


__all__ = ["build_fp32_scalar_scale"]
