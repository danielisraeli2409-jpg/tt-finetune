"""The fast occupancy lookup must never change the chosen allocation."""
from pathlib import Path
import subprocess
import sys

from native_engine.segmented_workspace import INTERVAL_PACKERS


def test_offsets_identical_to_original_for_nested_and_adjacent_lifetimes(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    builder = repo / "tools/sdk_deferred_resources/build_indexed_packer.py"
    source = repo / "native_engine/resources/original-optimization/originals/pack_interval_offsets10064.cpp"
    indexed = tmp_path / "indexed"
    original = tmp_path / "original"
    subprocess.run([sys.executable, builder, repo, indexed], check=True)
    subprocess.run(["g++", "-std=c++17", "-O3", source, "-o", original], check=True)
    # Exact pins are toolchain-dependent. Never register a new one during a test.
    assert len(INTERVAL_PACKERS) >= 2
    intervals = [(0, 23, 8, 8), (0, 4, 32, 16), (0, 4, 8, 8), (4, 12, 40, 8),
                 (4, 6, 16, 8), (10, 12, 32, 16), (8, 9, 1, 1), (10, 14, 8, 32),
                 (3, 7, 16, 8), (6, 7, 8, 8), (18, 23, 16, 16), (13, 17, 64, 64)]
    src = tmp_path / "intervals"

    def run(exe, order, side):
        out = tmp_path / (exe.name + ".txt")
        out.unlink(missing_ok=True)
        proc = subprocess.run([exe, src, out, order, side], capture_output=True)
        assert proc.returncode in (0, 1) and (proc.returncode == 0) == out.exists()
        return proc.returncode, out.read_bytes() if out.exists() else None

    for capacity in (72, 128, 256):
        src.write_text(f"{capacity} {len(intervals)}\n" +
                       "".join(" ".join(map(str, i)) + "\n" for i in intervals))
        for order, side in (("size", "low"), ("size", "high"), ("area", "low"), ("duration", "low")):
            assert run(indexed, order, side) == run(original, order, side)
