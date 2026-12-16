"""Wire-format and admission regressions. Device equivalence is a separate gate."""
import json

import pytest
import torch

from native_engine.pjrt_rotary import Initializer, request_contract
from native_engine.structural import pin
from tt_finetune.runtime.worker_fences import Collected


def contract(root):
    (root / "config.json").write_text("{}")
    selection = dict(source_sha256="worker", data_plan="inputs", runtime_libraries={"plugin":"ABI"},
                     compiler_options={"enable_const_eval_on_cpu":False})
    return request_contract(selection, root, torch.nn.Module(), torch.ones(4, dtype=torch.bfloat16),
                            8, 64, (96, 352))


def table(width):
    a = torch.arange(width * 8, dtype=torch.float32).reshape(1, width, 8).bfloat16()
    return a, -a


def test_rotary_collection_cannot_supply_numerical_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    request = contract(tmp_path)
    init = Initializer(dict(role="discovery"))
    init.begin(request)
    assert init.readback(96, table(96)) is None
    with pytest.raises(ValueError):
        init.finish()
    with pytest.raises(ValueError):
        init.check_stage("prepared")
    assert init.readback(352, table(352)) is None
    with pytest.raises(Collected):
        init.finish()
    assert not list(tmp_path.glob("*.bf16"))
    assert json.loads((tmp_path/"ROTARY_REQUEST.json").read_text()) == request
    for role in ("component", "rotary-bound"):
        child = Initializer(dict(role=role, producer=pin(tmp_path/"ROTARY_REQUEST.json")))
        with pytest.raises(ValueError):
            child.begin(dict(request, widths=[96]))
        with pytest.raises(ValueError):
            child.check_stage("forward-0")


def test_rotary_rejects_changed_producer_and_table(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    request = contract(tmp_path)
    def save(name, obj):
        path = tmp_path/name
        path.write_text(json.dumps(obj))
        return pin(path)
    physical = Initializer(dict(role="component", producer=save("request", request)))
    physical.begin(request)
    with pytest.raises(ValueError):
        physical.readback(352, table(352))
    for width in request["widths"]:
        assert physical.readback(width, table(width)) is None
    with pytest.raises(Collected):
        physical.finish()
    # Test the controller's validation logic only. No mock hardware training.
    receipt = dict(allocated=2, retired=1, live_until_close=1, hardware_run=True, unexpected=0)
    tables = json.loads((tmp_path/"ROTARY_WORDS.json").read_text())
    def scope(role, **changes):
        verified = save("receipt",dict(receipt, **changes))
        proof = save("scope",dict(verified=verified, tables=tables, request=request))
        return Initializer(dict(role=role, rotary=proof))
    for changes in [dict(unexpected=1),dict(hardware_run=False),dict(allocated=3)]:
        with pytest.raises(ValueError):
            scope("bound", **changes).begin(request)
    for field in request:
        with pytest.raises(ValueError):
            scope("bound").begin(dict(request, **{field:None}))
    for role in ("discovery", "bound", "training"):
        init = scope(role)
        init.begin(request)
        for width in request["widths"]:
            values = table(width)
            if role == "training":
                with pytest.raises(ValueError):
                    init.readback(width, (values[1],values[0]))
            actual = init.readback(width, values if role == "training" else tuple(v*0 for v in values))
            assert all(torch.equal(a.view(torch.uint8), b.view(torch.uint8)) for a,b in zip(values, actual))
        init.finish()
        init.check_stage("prepared")
    (tmp_path/"cos-96.bf16").write_bytes(b"truncated")
    init = scope("bound")
    init.begin(request)
    with pytest.raises(ValueError):
        init.readback(96, table(96))


@pytest.mark.parametrize("device_tables", [True, False])
def test_kv_probe_uses_only_checked_component_or_verified_table(tmp_path, monkeypatch, device_tables):
    from native_engine.pjrt_rotary import digest
    from tt_finetune.kernels.original_ordered_attention.causal_owners import MAP, topology_status
    from tt_finetune.kernels.original_ordered_attention.selection import (
        bound_ordered_attention, needs_kv_probe, bind_kv_probe, causal_packet_route,
    )
    monkeypatch.chdir(tmp_path)
    request = dict(contract(tmp_path), kv_topology=digest(MAP))
    if not device_tables:
        from native_engine.pjrt_placement import _Events

        class Prefix:
            selection = dict(source_sha256="worker", data_plan="frames", runtime_libraries={"plugin": "ABI"},
                             compiler_options={}, ordered_attention={"causal_packets": True})
            model_path = tmp_path
            rotary = Initializer(dict(role="discovery"))
            events = []

            def __call__(self, event):
                self.events.append(event)

            def finish_rotary(self, device, ready):
                self.events.append("probe")

        prefix = Prefix()
        _Events.prepare_kv_topology(prefix, None, None)
        assert prefix.rotary.request is None and not prefix.events
        with bound_ordered_attention(prefix.selection["ordered_attention"]):
            _Events.prepare_kv_topology(prefix, None, None)
        assert prefix.events == ["rotary", "probe"]
        request = prefix.rotary.request
        assert request["widths"] == [] and request["kv_topology"] == digest(MAP)
        assert request["schema"] == "TT_KV_TOPOLOGY_INITIALIZATION_V1"
        tmp_path = tmp_path / "walk"
        tmp_path.mkdir()
        monkeypatch.chdir(tmp_path)
    def save(name, value):
        path = tmp_path/name
        path.write_text(json.dumps(value))
        return pin(path)
    def start(**kwargs):
        s = Initializer(kwargs)
        s.begin(request)
        for width in request["widths"]:
            s.readback(width, table(width))
        return s
    rows = [[3341000,i,i%11,i//11,*w["NoC0"],*w["NoC1"],1,1,42]
            for i,w in enumerate(json.loads(MAP.read_text())["workers"])]
    fake = [[0]*11]*len(rows)
    dry = start(role="discovery")
    with pytest.raises(ValueError,match="Missing KV"):
        dry.finish()
    assert dry.topology(fake) is None
    with pytest.raises(Collected):
        dry.finish()
    producer = pin(tmp_path/"ROTARY_REQUEST.json")
    tmp_path = tmp_path / "component"
    tmp_path.mkdir()
    monkeypatch.chdir(tmp_path)
    component = start(role="component",producer=producer)
    assert component.topology(rows) is None
    with pytest.raises(Collected):
        component.finish()
    evidence = dict(verified=save("receipt",dict(allocated=2, retired=1, live_until_close=1,
                                                   hardware_run=True, unexpected=0)),
                    tables=json.loads((tmp_path/"ROTARY_WORDS.json").read_text()),request=request,
                    kv_receipt=pin(tmp_path/"KV_RECEIPT.json"))
    proof = save("evidence",evidence)
    for role in ("bound","training","discovery"):
        instance = start(role=role, rotary=proof)
        actual = instance.topology(rows if role=="training" else fake)
        assert actual == rows
        with bound_ordered_attention(dict(causal_packets=True)) as usage:
            assert needs_kv_probe()
            bind_kv_probe(actual)
            assert causal_packet_route(None,None)
            assert usage["guarded_kv_calls"]==1
        instance.finish()
    with bound_ordered_attention(dict(by_width={"96":dict(causal_packets=True,causal_dq_only=True)})):
        assert not needs_kv_probe()
    with pytest.raises(ValueError, match="differs"):
        start(role="training", rotary=proof).topology(fake)
    with pytest.raises(ValueError):
        topology_status(fake)
    (tmp_path/"KV_RECEIPT.json").write_text("[]")
    with pytest.raises(ValueError):
        start(role="bound", rotary=proof).topology(fake)
