"""Exercise the release reassembler without any SDK or original release wheel."""
import base64
import csv
import hashlib
import io
from pathlib import Path
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED, ZIP_STORED

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/wheel_release"))
from rebuild_frozen_release import assemble_wheel
from runtime_resolver import sha256


class Inputs:
    def __init__(self, root):
        self.root = root

    def find(self, name, expected):
        p = self.root / name
        if p.is_file() and (sha256(p), p.stat().st_size) == expected:
            return p
        return None

    def candidates(self, name):
        return (name,)


def test_reassemble_exact_and_reject_missing(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    (source / "example").mkdir()
    data = b"# rebuilt source\n" * 50
    (source / "example/__init__.py").write_bytes(data)
    ref = tmp_path / "example-0.3-py3-none-any.whl"
    di = "example-0.3.dist-info"
    records = []
    with ZipFile(ref, "w", compresslevel=6) as z:
        for name, value, compression in (
            ("example/__init__.py", data, ZIP_DEFLATED),
            (di + "/METADATA", b"Metadata-Version: 2.4\nName: example\nVersion: 0.3\n", ZIP_STORED),
            (di + "/WHEEL", b"Wheel-Version: 1.0\nTag: py3-none-any\n", ZIP_DEFLATED),
        ):
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = compression
            z.writestr(info, value)
            digest = base64.urlsafe_b64encode(hashlib.sha256(value).digest()).decode().rstrip("=")
            records.append([name, "sha256=" + digest, str(len(value))])
        record = di + "/RECORD"
        stream = io.StringIO()
        csv.writer(stream, lineterminator="\n").writerows(records + [[record, "", ""]])
        info = ZipInfo(record)
        info.create_system = 3
        info.external_attr = 0o100644 << 16
        info.compress_type = ZIP_DEFLATED
        z.writestr(info, stream.getvalue().encode())
    expected = {"sha256": sha256(ref), "bytes": ref.stat().st_size}
    out = tmp_path / "out"
    out.mkdir()
    result = assemble_wheel(ref, expected, out, Inputs(source), {})
    assert result["status"] == "EXACT"
    assert sha256(out / ref.name) == expected["sha256"]
    (source / "example/__init__.py").write_bytes(b"changed")
    failed = tmp_path / "failed"
    failed.mkdir()
    result = assemble_wheel(ref, expected, failed, Inputs(source), {})
    assert result["status"] == "MISSING_INPUTS"
    assert not list(failed.iterdir())
