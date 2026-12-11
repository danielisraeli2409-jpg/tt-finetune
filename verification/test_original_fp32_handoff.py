from native_engine import fp32_layout_flow
from native_engine.optimization import OriginalOptimizationPipeline, save
from native_engine.structural import pin, read


def test_fp32_link_refreshes_direct_handoff_before_return(tmp_path, monkeypatch):
    pipeline = OriginalOptimizationPipeline(source_root=tmp_path, directory=tmp_path / "link")
    original = {"direct_placement_scope": {"ordered_blocks_sha256": "before"}}
    linked = dict(original, blocks={"first": [{"kind": "toLayout", "layout": "FLOAT32"}]})
    rebound = dict(linked, direct_placement_scope={"ordered_blocks_sha256": "after"})
    parent = tmp_path / "RUN.json"
    selections = []
    monkeypatch.setattr(fp32_layout_flow, "module_documents", lambda program: {})
    monkeypatch.setattr(fp32_layout_flow, "eligible_programs", lambda program, docs: {})
    monkeypatch.setattr(fp32_layout_flow, "plan", lambda *args: ([1], [2], []))

    def emit(command, parent_flag, actual_parent, output_flag, output):
        assert str(command) == fp32_layout_flow.__file__
        assert (parent_flag, actual_parent, output_flag) == ("--parent", parent, "--output")
        output.mkdir()
        save(output / "PROGRAM.json", linked)
        save(output / "RUN.json", {"program": pin(output / "PROGRAM.json")})
        save(output / "FP32_LAYOUT_FLOW_REVIEW.json", {})

    def rebind(previous, current, binding, *, stage):
        assert previous is original and current == linked
        assert read(binding)["program"] == pin(binding.parent / "PROGRAM.json")
        return rebound, tmp_path / stage

    monkeypatch.setattr(pipeline, "command", emit)
    monkeypatch.setattr(pipeline, "bind_direct_schedule_after_link", rebind)
    result, binding = pipeline.restore_FP32_handoffs(original, parent, selections)
    assert result is rebound
    assert binding == tmp_path / "after-original-direct-FP32-bindings"
    assert [row["pass_name"] for row in selections] == ["original_FP32_layout_flow"]
