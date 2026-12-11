"""Opt-in numerical replay for the captured resident MLP program.

The transport, output banks, matmul reductions and phase order are retained.
Only the activation/product arithmetic is replaced by the silicon-qualified
compiled-backward contract. Unknown source dialects fail closed.
"""
from __future__ import annotations

import copy
from pathlib import Path
import re

from .tt_lang_program_composition import _function_extent, _rebase_tensor_accessor_cta_offsets
from .tt_lang_swiglu import _exact_bf16_multiply_source, _full_fp32_binary_source


def _function(source: str, name: str) -> str:
    start, stop = _function_extent(source, name + "(")
    return source[start:stop]


def _slots(source: str) -> dict[str, int]:
    return {name: int(index) for name, index in re.findall(
        r"constexpr uint32_t (\w+)\s*=\s*get_compile_time_arg_val\((\d+)\);", source)}


def apply_compiled_backward_mlp_contract(program: dict) -> dict:
    result = copy.deepcopy(program)
    computes = [k for k in result["kernels"] if k["thread_type"] == "compute"]
    matmul = [k for k in computes if "void full_mlp_exact_product_one(" in k["cpp_source"]]
    activation = [k for k in computes if "void full_activation_backward_compute_phase()" in k["cpp_source"]]
    if len(matmul) != 1 or len(activation) != 1:
        raise ValueError("compiled MLP replay requires the captured product/activation phases")
    matmul, activation = matmul[0], activation[0]
    old = activation["cpp_source"]
    slots = _slots(old)
    required = ("cb_dproduct", "cb_gate", "cb_up", "cb_pregradient", "cb_sigmoid",
                "cb_one_minus_sigmoid", "cb_gate_times_one_minus", "cb_derivative_inner",
                "cb_derivative", "cb_silu", "cb_one")
    if not all(name in slots for name in required):
        raise ValueError("captured activation scratch dialect is unsupported")
    gate_banks = sorted((int(n[8:]), s) for n, s in slots.items() if re.fullmatch(r"cb_dgate\d+", n))
    up_banks = sorted((int(n[6:]), s) for n, s in slots.items() if re.fullmatch(r"cb_dup\d+", n))
    if (not gate_banks or [n for n, _ in gate_banks] != list(range(len(gate_banks)))
            or [n for n, _ in gate_banks] != [n for n, _ in up_banks]):
        raise ValueError("captured activation output banks are not paired and contiguous")

    old_count = len(result["cb_configs"])
    scratch_slots = [slots[n] for n in required[4:]]
    if len(set(scratch_slots)) != 7 or old_count + 4 > 64:
        raise ValueError("captured activation cannot admit the bounded FP32 scratch plan")
    core = activation["core_range"]
    used = {int(c["buffer_index"]) for c in result["cb_configs"] if c["core_range"] == core}
    free = [i for i in range(32) if i not in used]
    if len(free) < 4:
        raise ValueError("captured activation has fewer than four free local CB IDs")
    template = result["cb_configs"][scratch_slots[0]]
    for physical in free[:4]:
        scratch_slots.append(len(result["cb_configs"]))
        config = copy.deepcopy(template)
        config["buffer_index"] = physical
        result["cb_configs"].append(config)
    for slot in scratch_slots:
        config = result["cb_configs"][slot]
        if config["core_range"] != core:
            raise ValueError("FP32 activation scratch crosses core ownership")
        config.update(data_format="Float32", page_size=4096, num_tiles=1,
                      block_count=2, total_size=8192)

    cpp = Path(__file__).with_name("cpp")
    source = (cpp / "swiglu_backward_exact_compute.cpp").read_text()
    source = _full_fp32_binary_source(_exact_bf16_multiply_source(source))
    fp32_names = ("cb_gate_f32", "cb_sigmoid_f32", "cb_silu_f32", "cb_pre_f32",
                  "cb_one_f32", "cb_one_minus_f32", "cb_term1_f32", "cb_term2a_f32",
                  "cb_term2b_f32", "cb_term2c_f32", "cb_sum_f32")
    mapping = dict(zip(fp32_names, scratch_slots, strict=True))
    mapping.update({n: slots[n] for n in ("cb_dproduct", "cb_gate", "cb_up")})
    # SiLU is consumed before pregradient is produced, so the same private
    # compute-produced BF16 FIFO can serve both with normal push/pop epochs.
    mapping.update(cb_pre_bf16=slots["cb_pregradient"], cb_silu_bf16=slots["cb_pregradient"],
                   cb_dgate=gate_banks[0][1], cb_dup=up_banks[0][1])
    source = re.sub(r"constexpr uint32_t (cb_\w+) = \d+;",
                    lambda m: f"constexpr uint32_t {m[1]} = get_compile_time_arg_val({mapping[m[1]]});", source)
    source = source.replace("output_id == cb_dup || output_id == cb_pre_bf16",
        "output_id == cb_pre_bf16 || " + " || ".join(
            f"output_id == get_compile_time_arg_val({slot})" for _, slot in up_banks), 1)
    old_phase = _function(old, "full_activation_backward_compute_phase")
    old_prelude = old_phase[:old_phase.index("    CircularBuffer dproduct")]
    main_start = source.index("void kernel_main() {")
    body_start = source.index("    CircularBuffer dproduct", main_start)
    source = source[:main_start] + "FORCE_INLINE void " + old_prelude + source[body_start:]
    declarations = "\n".join(
        f"    const uint32_t {name}[] = {{" + ", ".join(
            f"get_compile_time_arg_val({s})" for _, s in banks) + "};"
        for name, banks in (("gate_banks", gate_banks), ("up_banks", up_banks)))
    loop = "    for (uint32_t job = 0; job < local_jobs; ++job) {"
    source = source.replace(loop, declarations + "\n" + loop +
        "\n        const uint32_t cb_dgate = gate_banks[job / 32];"
        "\n        const uint32_t cb_dup = up_banks[job / 32];", 1)

    # Preserve the indexed raw-gradient -> scaled-gradient handoff, including
    # its scalar bits and output bank selection from the captured contract.
    scaled_at = old_phase.index("const uint32_t scaled_gate_cb")
    handoff_start = old_phase.rfind("{", 0, scaled_at)
    handoff_stop = old_phase.index("\n        }", scaled_at) + len("\n        }")
    handoff = old_phase[handoff_start:handoff_stop]
    marker = "        fp32_to_bf16_one(cb_sum_f32, cb_dgate, false);"
    source = source.replace(marker, marker + "\n        " + handoff, 1)
    scale_helper = "ALWI void " + _function(old, "full_scale_resident_gradient_one")
    source = source.replace("FORCE_INLINE void full_activation_backward_compute_phase(",
                            scale_helper + "\nFORCE_INLINE void full_activation_backward_compute_phase(", 1)
    register_helper = (cpp / "compiled_backward_silu_helpers.cpp").read_text()
    source = ('#include "api/compute/copy_dest_values.h"\n'
              '#include "api/compute/eltwise_unary/binop_with_scalar.h"\n' + source)
    product_phase = _function(old, "full_activation_product_compute_phase")
    product_prelude = product_phase[:product_phase.index(loop)]
    product_constants = "\n".join(f"constexpr uint32_t {name} = get_compile_time_arg_val({slot});"
                                   for name, slot in slots.items() if name.startswith("full_product_cb_"))
    product_code = product_constants + "\n" + register_helper + "\nFORCE_INLINE void " + product_prelude + loop + """
        recompute_silu_register_one(full_product_cb_gate, full_product_cb_silu);
        CircularBuffer(full_product_cb_gate_saved).wait_front(1);
        CircularBuffer(full_product_cb_gate_saved).pop_front(1);
        swiglu_bf16_multiply_one(full_product_cb_silu, full_product_cb_up, full_product_cb_output);
        CircularBuffer(full_product_cb_silu).pop_front(1);
        CircularBuffer(full_product_cb_up).pop_front(1);
    }
}
void kernel_main() {
    full_activation_product_compute_phase();
    full_activation_backward_compute_phase();
}
"""
    activation["cpp_source"] = source + "\n" + product_code
    config = activation["kernel_config"]
    config.update(fp32_dest_acc_en=True, math_approx_mode=False)
    modes = list(config.get("unpack_to_dest_modes", []))
    modes.extend(["Default"] * max(0, 64 - len(modes)))
    for slot in scratch_slots:
        modes[int(result["cb_configs"][slot]["buffer_index"])] = "Fp32"
    config["unpack_to_dest_modes"] = modes

    # Down-H and down-dA retain the same two-gate-copy transport contract.
    # The second gate copy is drained explicitly after the register replay.
    old_product = _function(matmul["cpp_source"], "full_mlp_exact_product_one")
    new_product = old_product[:old_product.index("{") + 1] + """
    recompute_silu_register_one(gate_id, silu_id);
    CircularBuffer(gate_id).wait_front(1);
    CircularBuffer(gate_id).pop_front(1);
    full_mlp_exact_multiply_one(silu_id, up_id, output_id);
    CircularBuffer(silu_id).pop_front(1);
    CircularBuffer(up_id).pop_front(1);
}
"""
    matmul_source = matmul["cpp_source"].replace(old_product, new_product, 1)
    # Helper must precede its first caller, inside the existing namespace.
    declaration = "static __attribute__((noinline, noclone)) void full_mlp_exact_product_one("
    if matmul_source.count(declaration) != 1:
        raise ValueError("captured product helper declaration changed")
    matmul_source = matmul_source.replace(declaration, register_helper + "\n" + declaration, 1)
    matmul["cpp_source"] = ('#include "api/compute/copy_dest_values.h"\n'
                            '#include "api/compute/eltwise_unary/typecast.h"\n' + matmul_source)
    _rebase_tensor_accessor_cta_offsets(result["kernels"], old_offset=old_count,
                                      new_offset=len(result["cb_configs"]))
    return result
