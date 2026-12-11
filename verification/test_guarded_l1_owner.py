import pytest

from native_engine import private_l1_preparation as workspace
from native_engine.source_prefix_initialization import SOURCE_PREFIX_PROOF


@pytest.mark.parametrize("matched", [True, False])
def test_guarded_frontier_replaces_adaptive_owner(monkeypatch, tmp_path, matched):
    adaptive = {"contract": "ACTUAL_PREPARATION_REQUESTS_AND_ALLOCATOR_L1_GEOMETRY_V1"}
    program = {SOURCE_PREFIX_PROOF: {}, "experimental_adaptive_L1_workspace": adaptive,
               "model": "fixture", "geometry": {"B": 1, "S": 32}}
    policy = {"source_unreserved_CB_base": 128, "largest_known_CB_bytes_per_core": 64,
              "source_program": {"path": "program"}, "source_resource_report": {"path": "resources"}}

    def prepare(candidate, *, directory):
        assert "experimental_adaptive_L1_workspace" not in candidate
        directory.mkdir()
        return policy

    def bind_guards(candidate, authorities, **kwargs):
        assert "experimental_adaptive_L1_workspace" not in candidate
        assert candidate["experimental_private_L1_workspace"] is policy
        return candidate

    monkeypatch.setattr(workspace, "prepare", prepare)
    monkeypatch.setattr(workspace, "pin", lambda path: {"path": str(path)})
    monkeypatch.setattr(workspace.subprocess, "run", lambda *args, **kwargs: None)
    monkeypatch.setattr(workspace, "bind_original_small_guards", bind_guards)
    monkeypatch.setattr(workspace, "read", lambda path: {
        "observations": [{"name": "source_CB",
                          "specification": {"address": 128, "bytes": 64 if matched else 32}}]
    })

    candidate = workspace.prepare_original_guarded_frontier(program, directory=tmp_path)

    assert program["experimental_adaptive_L1_workspace"] is adaptive
    if matched:
        assert candidate["experimental_private_L1_workspace"] is policy
        assert workspace.PHYSICAL_FRONTIER_PROOF in candidate
    else:
        assert candidate is None
