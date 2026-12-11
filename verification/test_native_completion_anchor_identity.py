import json
from pathlib import Path
import shutil
import struct

import pytest

from native_engine.direct_counter import prepare_optimizer_completion_anchor
from native_engine.numerical_preparation import _program_identity
from native_engine.structural import pin, read
from tt_finetune.runtime import native_counter_resource


def test_packaged_completion_layout_has_portable_numerical_identity(tmp_path):
    first = prepare_optimizer_completion_anchor(tmp_path / "first")
    second = prepare_optimizer_completion_anchor(tmp_path / "second")
    original = read(native_counter_resource.compiler_resources() / "counter/definition.json")
    definition = first["definition"]
    assert struct.pack("<32f", *definition["HOST_counter_vector"]) == struct.pack(
        "<32f", *original["HOST_counter_vector"])
    assert definition["reusable_counter_slot"] == original["reusable_counter_slot"]
    assert definition["original_toLayout_retain_option"] == original["original_toLayout_retain_option"]
    assert definition["reusable_variant"]["program"] == original["reusable_variant"]["program"]
    for field in ("binary", "metadata"):
        selected = definition["reusable_variant"][field]
        assert selected["sha256"] == original["reusable_variant"][field]["sha256"]
        assert pin(selected["path"])["sha256"] == selected["sha256"]
    assert _program_identity({"scalar_module": first}) == _program_identity({"scalar_module": second})


@pytest.mark.parametrize("filename", ("module.ttnn", "metadata.json", "signed_words.bin", "manifest.json"))
def test_completion_anchor_rejects_changed_package_artifact(tmp_path, monkeypatch, filename):
    source = native_counter_resource.compiler_resources() / "counter"
    counter = tmp_path / "counter"
    shutil.copytree(source, counter)
    monkeypatch.setattr(native_counter_resource, "compiler_resources", lambda: tmp_path)
    program = {"scalar_module": prepare_optimizer_completion_anchor(tmp_path / "first")}
    original_identity = _program_identity(program)
    changed = counter / filename
    with changed.open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="Native .* changed"):
        prepare_optimizer_completion_anchor(tmp_path / "second")
    with pytest.raises(ValueError, match="Relocated numerical artifact changed"):
        _program_identity(program)
    assert original_identity


def test_completion_anchor_rejects_changed_projected_definition(tmp_path):
    anchor = prepare_optimizer_completion_anchor(tmp_path / "counter")
    definition_path = Path(read(anchor["qualified_component"]["path"])["module"]["path"])
    definition = read(definition_path)
    definition["HOST_counter_vector"][0] = -0.0
    definition_path.write_text(json.dumps(definition))
    with pytest.raises(ValueError, match="Relocated numerical artifact changed"):
        _program_identity({"scalar_module": anchor})
