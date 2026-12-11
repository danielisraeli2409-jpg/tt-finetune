"""Exact per-logical-tensor L2 norm over packed gradient pages."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
import re
from typing import Callable

from .tt_lang_adamw import _clear_ttl_compile_wrapper_cache
from .tt_lang_adamw_exact import _install_native_compute


ttl = None
tt_lang_operation = None


def _validated_scalar_order(order: tuple[int, ...] | None, count: int) -> tuple[int, ...] | None:
    """Canonicalize a complete bit-transport permutation, never a reduction."""
    if order is None:
        return None
    if (not isinstance(order, tuple) or len(order) != count
            or any(type(index) is not int for index in order)
            or set(order) != set(range(count))):
        raise ValueError("compact scalar order must permute every scalar exactly once")
    return None if order == tuple(range(count)) else order



def _validated_active_scalar_order(order,source_count,count):
    """A separate sparse gather contract; never relax full permutations."""
    if (type(source_count)is not int or source_count<1 or not isinstance(order,tuple)
            or len(order)!=count or not 0<count<=source_count
            or any(type(index)is not int or not 0<=index<source_count for index in order)
            or len(set(order))!=len(order)):
        raise ValueError("active norm gather requires unique declared physical scalar pages")
    return order

def _compact_scalar_reader_source(source: str, *, count: int, page_offset: int,
                                  scalar_order: tuple[int, ...] | None = None,
                                  source_count: int = 0) -> str:
    """Keep generated tensor bindings; replace the input loop or unrolled tail.

    This variant has no arena carry, so CB5 is private reader scratch. The
    generated scaler/exponent loads are retained, including their runtime
    argument positions (which need not equal public argument positions).
    """
    scalar_order = (_validated_active_scalar_order(scalar_order,source_count,count) if source_count
                    else _validated_scalar_order(scalar_order,count))
    loops = list(re.finditer(r"  for \(size_t \w+ = [^\n]+\) \{", source))
    if "get_compile_time_arg_val(5)" in source or len(loops) > 1:
        raise RuntimeError("compact norm reader requires one input loop and unused CB5")
    if loops:
        start = loops[0].start()
        indent = "    "
    else:
        # One compact tile (<=32 scalars) is unrolled by TT-Lang. Accept only
        # the observed single CB0 reserve/read/barrier/push tail; preserve
        # scaler/exponent loads and their generated runtime argument bindings.
        buffers = re.findall(r"  CircularBuffer (\w+)\(get_compile_time_arg_val\(0\)\);",source)
        if count > 32 or len(buffers) != 1 or re.search(r"\bfor\s*\(",source):
            raise RuntimeError("compact norm reader single-tile contract changed")
        buffer = re.escape(buffers[0])
        tail = re.search(
            rf"  {buffer}\.reserve_back\(\w+\);\n"
            r"  int32_t \w+ = get_common_arg_val<uint32_t>\([^\n]+\);\n"
            r"  auto \w+ = TensorAccessorArgs<tensor_accessor::detail::"
            r"get_tensor_accessor_args_cta_offset<0, 7>\(\), 0>\(\);\n"
            r"  TensorAccessor \w+ = TensorAccessor\([^\n]+\);\n"
            rf"  noc0\.async_read\([^\n]*{buffer}\.get_write_ptr\(\)[^\n]*\);\n"
            r"  noc0\.async_read_barrier\(\);\n"
            rf"  {buffer}\.push_back\(\w+\);\n"
            r"  return;\n\}\s*\Z",source)
        if tail is None:
            raise RuntimeError("compact norm reader single-tile input contract changed")
        start = tail.start()
        indent = "  "
    loop = source[start:]
    binding = re.search(
        rf"{indent}int32_t (\w+) = get_common_arg_val<uint32_t>\([^\n]+\);\n"
        rf"{indent}auto (\w+) = TensorAccessorArgs<tensor_accessor::detail::"
        r"get_tensor_accessor_args_cta_offset<0, 7>\(\), 0>\(\);\n"
        rf"{indent}TensorAccessor (\w+) = TensorAccessor\([^\n]+\);", loop)
    if binding is None:
        raise RuntimeError("compact norm reader input accessor contract changed")
    body = Path(__file__).with_name("cpp").joinpath("compact_norm_reader_body.cpp").read_text()
    for marker, value in {
        "@COUNT@": str(count), "@PAGE_OFFSET@": str(page_offset),
        "@SOURCE_BINDING@": binding.group(0), "@SOURCE_ACCESSOR@": binding.group(3),
        "@SCALAR_ORDER_DECLARATION@": ("" if scalar_order is None else
            "  constexpr uint32_t scalar_order[scalar_count] = {" +
            ",".join(map(str, scalar_order)) + "};\n"),
        "@SCALAR_PAGE@": "scalar" if scalar_order is None else "scalar_order[scalar]",
    }.items():
        body = body.replace(marker, value)
    return source[:start] + body + "\n  return;\n}\n"


def _load_tt_lang() -> None:
    global ttl, tt_lang_operation
    if ttl is not None and tt_lang_operation is not None:
        return
    try:
        import ttl as ttl_module
        from tt_torch.tt_lang import tt_lang_operation as decorator
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("gradient L2 norm requires TT-XLA") from exc
    ttl, tt_lang_operation = ttl_module, decorator


@lru_cache(maxsize=64)
def build_tt_lang_gradient_l2_norm(
    *, page_offset: int, height_tiles: int, width_tiles: int,
    apply_sqrt: bool = True,
    output_page_offset: int = 0,
    norm_arena_pages: int = 2,
    multiply_sqrt_contract: bool = False,
    scalar_power_contract: bool = False,
    bf16_rounding_contract: bool = False,
    row_reduction: bool = False,
    compact_scalar_count: int = 0,
    compact_scalar_order: tuple[int, ...] | None = None,
    compact_active_scalar_order: tuple[int, ...] | None = None,
    compact_scalar_source_count: int = 0,
) -> Callable:
    if row_reduction and height_tiles != 1:
        raise ValueError("row reduction requires one tile row")
    if compact_scalar_count < 0:
        raise ValueError("compact scalar count must be non-negative")
    if compact_scalar_order is not None and not compact_scalar_count:
        raise ValueError("compact scalar order requires compact scalars")
    if compact_active_scalar_order is not None:
        if compact_scalar_order is not None:raise ValueError("choose full permutation or active gather, not both")
        compact_scalar_order=_validated_active_scalar_order(compact_active_scalar_order,compact_scalar_source_count,compact_scalar_count)
    else:
        if compact_scalar_source_count:raise ValueError("physical source count requires its explicit active gather")
        compact_scalar_order = _validated_scalar_order(compact_scalar_order, compact_scalar_count)
    if compact_scalar_count and (
        not row_reduction or norm_arena_pages != 1 or output_page_offset != 0
        or width_tiles != (compact_scalar_count + 31) // 32
    ):
        raise ValueError("compact scalars require a single-output, width-only vector reduction")
    if bf16_rounding_contract and not multiply_sqrt_contract:
        raise ValueError("BF16 rounding requires the multiply/sqrt contract")
    if multiply_sqrt_contract and scalar_power_contract:
        raise ValueError("norm arithmetic contracts are mutually exclusive")
    if page_offset < 0:
        raise ValueError("page_offset must be non-negative")
    if height_tiles <= 0 or width_tiles <= 0:
        raise ValueError("tile dimensions must be positive")
    if output_page_offset < 0:
        raise ValueError("output_page_offset must be non-negative")
    if norm_arena_pages <= output_page_offset:
        raise ValueError("norm_arena_pages must contain the output page")
    _load_tt_lang()
    pages = height_tiles * width_tiles

    # Match the TTNN generic HW-reduce contract.  The public reduction keeps
    # its BF16 input/output boundary, but the GMPOOL destination accumulator is
    # FP32.  Leaving this at TT-Lang's default changes the reduction rounding
    # even though the tile traversal is otherwise identical.
    @ttl.operation(grid=(1, 1), fp32_dest_acc_en=True)
    def norm_program(gradient_in, scaler_in, norm_arena_in, norm_out):
        gradient = ttl.make_dataflow_buffer_like(
            gradient_in, shape=(1, 1), block_count=2
        )
        scaler = ttl.make_dataflow_buffer_like(
            scaler_in, shape=(1, 1), block_count=1
        )
        square = ttl.make_dataflow_buffer_like(
            # TT-Lang's source-level validator caps block_count at 32.  The
            # native exact reduction intentionally materializes the complete
            # BF16 square tensor in L1 (matching the public multiply -> reduce
            # boundary), so the descriptor is expanded to ``pages`` below.
            gradient_in, shape=(1, 1), block_count=min(pages, 32)
        )
        reduced = ttl.make_dataflow_buffer_like(
            norm_out, shape=(1, 1), block_count=1
        )
        norm = ttl.make_dataflow_buffer_like(
            norm_out, shape=(1, 1), block_count=1
        )
        carry = ttl.make_dataflow_buffer_like(
            norm_arena_in, shape=(1, 1), block_count=2
        )
        exponent = ttl.make_dataflow_buffer_like(
            scaler_in, shape=(1, 1), block_count=1
        )

        @ttl.compute()
        def compute():
            for _ in range(pages):
                with gradient.wait() as value:
                    with square.reserve() as output:
                        output.store(value * value)
            with reduced.reserve() as output:
                with scaler.wait() as value:
                    output.store(value)
            with reduced.wait() as value:
                exponent.wait().pop()
                with norm.reserve() as output:
                    output.store(ttl.sqrt(value))

        @ttl.datamovement()
        def read():
            for page in range(norm_arena_pages):
                if page != output_page_offset:
                    with carry.reserve() as value:
                        tx = ttl.copy(
                            norm_arena_in[page : page + 1, 0:1], value
                        )
                        tx.wait()
            with scaler.reserve() as value:
                tx = ttl.copy(scaler_in[0:1, 0:1], value)
                tx.wait()
            with exponent.reserve() as value:
                tx = ttl.copy(scaler_in[1:2, 0:1], value)
                tx.wait()
            for page in range(pages):
                with gradient.reserve() as value:
                    tx = ttl.copy(
                        gradient_in[
                            page_offset + page : page_offset + page + 1,
                            0:1,
                        ],
                        value,
                    )
                    tx.wait()

        @ttl.datamovement()
        def write():
            # Preserve every previously written norm page in the new output
            # allocation, then replace exactly this operation's scalar page.
            for page in range(norm_arena_pages):
                if page != output_page_offset:
                    with carry.wait() as value:
                        tx = ttl.copy(
                            value, norm_out[page : page + 1, 0:1]
                        )
                        tx.wait()
            with norm.wait() as value:
                tx = ttl.copy(
                    value,
                    norm_out[
                        output_page_offset : output_page_offset + 1,
                        0:1,
                    ],
                )
                tx.wait()

    identity = (
        f"{page_offset}:{height_tiles}:{width_tiles}:{int(apply_sqrt)}:"
        f"out{output_page_offset}:arena{norm_arena_pages}:"
        f"multiplysqrt{int(multiply_sqrt_contract)}:scalarpower{int(scalar_power_contract)}:"
        f"bf16round{int(bf16_rounding_contract)}:row{int(row_reduction)}:"
        f"compact{compact_scalar_count}:v12"
    )
    if compact_scalar_source_count:identity += ":active-source"+str(compact_scalar_source_count)
    if compact_scalar_order is not None:
        identity += ":order" + ",".join(map(str, compact_scalar_order))
    if 0 < compact_scalar_count <= 32:
        identity += ":single-tile-reader-v1"
    digest = hashlib.sha256(identity.encode()).hexdigest()[:16]

    @tt_lang_operation(
        operation_id=f"tt_finetune.gradient_l2_norm.{digest}",
        # The previous norm arena is an explicit input and the same tensor may
        # be supplied as the output template.  This is TT-Lang's two-operand
        # spelling of an in-place state edge (the decorator has no ``inout``).
        arg_roles=("in", "in", "in", "out"),
        version_tag=f"gradient-l2-norm-{digest}",
    )
    def operation(gradient_in, scaler_in, norm_arena_in, norm_out):
        _clear_ttl_compile_wrapper_cache(norm_program)
        result = norm_program(
            gradient_in, scaler_in, norm_arena_in, norm_out
        )
        _install_native_compute(
            norm_program,
            source_name="gradient_l2_norm_compute.cpp",
            expected_cbs=7,
            replacements={
                "@HEIGHT_TILES@": str(height_tiles),
                "@WIDTH_TILES@": str(width_tiles),
                "@APPLY_SQRT@": str(int(apply_sqrt)),
                "@BF16_ROUNDING_CONTRACT@": str(int(bf16_rounding_contract)),
                "@MULTIPLY_SQRT_CONTRACT@": str(int(multiply_sqrt_contract)),
                "@SCALAR_POWER_CONTRACT@": str(int(scalar_power_contract)),
                "@REDUCE_DIM@": "REDUCE_ROW" if row_reduction else "REDUCE_SCALAR",
            },
        )
        closure = norm_program.__closure__ or ()
        for name, cell in zip(norm_program.__code__.co_freevars, closure):
            if name != "cache" or not isinstance(cell.cell_contents, dict):
                continue
            for compiled in cell.cell_contents.values():
                if len(compiled.cb_configs) != 7:
                    raise RuntimeError(
                        "gradient L2 norm CB descriptor contract changed"
                    )
                compiled.cb_configs[2].block_count = pages
                if compact_scalar_count:
                    readers = [Path(path) for path, thread in compiled.kernel_paths
                               if thread == "noc" and "read" in Path(path).name]
                    if len(readers) != 1:
                        raise RuntimeError("compact norm expected exactly one reader")
                    reader = readers[0]
                    reader.write_text(_compact_scalar_reader_source(
                        reader.read_text(), count=compact_scalar_count,
                        page_offset=page_offset, scalar_order=compact_scalar_order,source_count=compact_scalar_source_count), encoding="utf-8")
            break
        return result

    operation.page_offset = page_offset
    operation.height_tiles = height_tiles
    operation.width_tiles = width_tiles
    operation.pages = pages
    operation.apply_sqrt = apply_sqrt
    operation.output_page_offset = output_page_offset
    operation.norm_arena_pages = norm_arena_pages
    operation.row_reduction = row_reduction
    operation.compact_scalar_count = compact_scalar_count
    operation.compact_scalar_order = compact_scalar_order
    operation.safe_default = False
    operation.experimental_backend = "packed_exact_gradient_l2_norm_v1"
    operation._ttl_program = norm_program
    return operation
