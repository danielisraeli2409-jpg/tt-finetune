"""Check the same metadata and files consumed by wheel installers."""
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

import pytest

from tools.wheel_release import build_local_wheels as builder


@pytest.mark.parametrize("suffix", ["", "-data", "-engine", "-core", "-kernels",
                                    "-runtime", "-runtime-payload-007"])
def test_license_payload_and_compatibility_tag(tmp_path, suffix):
    name = "tt-finetune" + suffix
    native = suffix.startswith(("-engine", "-runtime"))
    result = builder.wheel(name, "0.3.1", [], tmp_path, platform=native, portable=True)
    expected = "cp312-cp312-manylinux_2_39_x86_64" if native else "py3-none-any"
    assert Path(result["path"]).name.endswith("-"+expected+".whl")
    with ZipFile(result["path"]) as z:
        info = name.replace("-", "_")+"-0.3.1.dist-info/"
        message = BytesParser().parsebytes(z.read(info+"METADATA"))
        assert message["Metadata-Version"] == "2.4"
        assert message.get_payload().strip()
        assert BytesParser().parsebytes(z.read(info+"WHEEL"))["Tag"] == expected
        declared = message.get_all("License-File")
        assert len(declared) == len(set(declared))
        assert sorted(declared) == sorted(p.removeprefix(info+"licenses/") for p in
                                         z.namelist() if p.startswith(info+"licenses/"))
        for path, content in builder.license_members(name):
            assert path in declared and z.read(info+"licenses/"+path) == content
        if suffix.startswith("-runtime"):
            assert any("sfpi" in path for path in declared)
            assert any("tt-metal" in path for path in declared)
        assert z.testzip() is None


def test_modified_notice_fails_before_emitting_wheel(tmp_path, monkeypatch):
    import shutil
    shutil.copytree(builder.HERE/"notices", tmp_path/"notices")
    monkeypatch.setattr(builder, "HERE", tmp_path)
    (tmp_path/"notices/NOTICE-tt-finetune.txt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed notice"):
        builder.wheel("tt-finetune", "0.3.1", [], tmp_path)
    assert not list(tmp_path.glob("*.whl*"))
