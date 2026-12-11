"""Check the emitted compact Blackhole mask against the original word selector."""

import ctypes
import shutil
import subprocess

import pytest

from tt_finetune.kernels.tt_lang_physical_state_merge import PhysicalStateMergePlan


def test_compact_state_mask_preserves_gaps_and_odd_logical_edges(tmp_path):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("The generated device helper needs a C++ compiler")
    regions = tuple((8 * index + 1, 96, 64, 73, 63) for index in range(672))
    plan = PhysicalStateMergePlan(8 * len(regions) * 32, regions)
    device_source = plan.kernel_source()
    helper = device_source[device_source.index("struct StateRegion"):device_source.index("void kernel_main")]
    wrapper = r"""
extern "C" uint32_t mask(uint32_t page, uint32_t word) {
    return updated_word_mask(region_for_page(page), word);
}
"""
    source = tmp_path / "mask.cpp"
    source.write_text("#include <cstdint>\n" + helper + wrapper)
    library = tmp_path / "mask.so"
    subprocess.run([compiler, "-std=c++17", "-O2", "-shared", "-fPIC", source, "-o", library],
                   check=True, capture_output=True)
    mask = ctypes.CDLL(str(library)).mask
    mask.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
    mask.restype = ctypes.c_uint32
    for index in (0, 1, 335, 336, 670, 671):
        for page in range(index * 8, index * 8 + 8):
            assert [mask(page, word) for word in range(512)] == [
                plan.mask(page, word) for word in range(512)
            ]
