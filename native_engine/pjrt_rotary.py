"""Invocation-local BF16 rotary initialization on the admitted accelerator.

A discovery walk that meets this producer ends at its readback boundary.
Only after a second, address-bound walk verifies that prefix may the
component worker materialize its words. No component worker can train.
"""
from pathlib import Path
import hashlib
import json

from tt_finetune.runtime.native_input_tape import digest
from .structural import pin, read


def resolve(identity):
    path = Path(identity["path"]).resolve(strict=True)
    if digest(path) != identity["sha256"]:
        raise ValueError("Rotary evidence changed")
    return path


def write(path, data):
    with Path(path).open("x") as stream:
        json.dump(data, stream, sort_keys=True, separators=(",", ":"))


def request_contract(selection, model_path, rotary, inv, width, hidden, sequences):
    import torch

    if (type(width) is not int or width < 2 or width % 2 or type(hidden) is not int or hidden < 1
            or inv.dtype != torch.bfloat16 or inv.device.type != "cpu" or inv.shape != (width // 2,)
            or not bool(torch.isfinite(inv).all()) or not sequences
            or any(type(s) is not int or s < 32 or s % 32 for s in sequences)
            or list(sequences) != sorted(set(sequences))):
        raise ValueError("Invalid rotary producer identity")
    return dict(schema="TT_BF16_ROTARY_INITIALIZATION_V1",
                source=selection["source_sha256"], data=selection["data_plan"],
                config=digest(Path(model_path) / "config.json"),
                compiler=selection["compiler_options"],
                runtime=selection["runtime_libraries"],
                producer=type(rotary).__module__ + "." + type(rotary).__qualname__,
                positions="zero_based_arange", widths=list(sequences), hidden=hidden, width=width,
                inv_sha256=hashlib.sha256(inv.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest())


class Initializer:
    def __init__(self, context):
        self.role = context["role"]
        self.proof = context.get("rotary")
        self.expected = context.get("producer")
        self.component = self.role in ("rotary-bound", "component")
        self.prefix = self.component or (self.role == "discovery" and self.proof is None)
        self.request = None
        self.words = {}
        self.kv_read = False
        self.finished = False

    def begin(self, request):
        if self.request is not None or self.finished:
            raise ValueError("Repeated rotary initializer outside the selected scope")
        self.request = request
        if self.expected and request != read(resolve(self.expected)):
            raise ValueError("Different rotary producer between resource walks")
        if self.prefix:
            if self.component and not self.expected:
                raise ValueError("No discovery contract for the rotary component")
            write("ROTARY_REQUEST.json", request)
            return
        if self.proof is None:
            raise ValueError("No verified rotary initialization")
        proof = read(resolve(self.proof))
        verified = read(resolve(proof["verified"]))
        if (verified["hardware_run"] is not True or verified["unexpected"] != 0
                or not verified["allocated"] or verified["allocated"] != verified["retired"] + verified["live_until_close"]
                or request != proof["request"] or set(proof["tables"]) != set(map(str, request["widths"]))):
            raise ValueError("Unverified or incompatible accelerator rotary tables")
        self.tables = proof["tables"]
        if ("kv_topology" in request) != ("kv_receipt" in proof):
            raise ValueError("Inconsistent physical KV probe requirement")
        self.kv_receipt = proof.get("kv_receipt")

    def topology(self, rows):
        from tt_finetune.kernels.original_ordered_attention.causal_owners import MAP, topology_status
        if (not self.request or self.request.get("kv_topology") != digest(MAP)
                or self.finished or self.kv_read or len(self.words) != len(self.request["widths"])):
            raise ValueError("KV topology outside the admitted initializer")
        self.kv_read = True
        if self.prefix:
            if self.role == "component":
                topology_status(rows)
                write("KV_RECEIPT.json", rows)
            return None
        expected = read(resolve(self.kv_receipt))
        if self.role == "training" and rows != expected:
            raise ValueError("Actual worker topology differs from the physical initialization proof")
        return expected

    def readback(self, sequence, values):
        import torch

        if (not self.request or self.finished or len(values) != 2
                or len(self.words) >= len(self.request["widths"])
                or sequence != self.request["widths"][len(self.words)]):
            raise ValueError("Unexpected rotary readback")
        row = {}
        output = []
        for name, value in zip(("cos", "sin"), values, strict=True):
            if (value.dtype != torch.bfloat16 or value.device.type != "cpu"
                    or tuple(value.shape) != (1, sequence, self.request["width"])):
                raise ValueError("Unexpected BF16 rotary layout")
            if self.prefix:
                if self.role == "component":
                    if not bool(torch.isfinite(value).all()):
                        raise ValueError("Nonfinite rotary constants")
                    path = Path.cwd() / f"{name}-{sequence}.bf16"
                    with path.open("xb") as stream:
                        stream.write(value.contiguous().view(torch.uint8).numpy().tobytes())
                    row[name] = pin(path)
            else:
                identity = self.tables[str(sequence)][name]
                if self.role == "training":
                    actual = value.contiguous().view(torch.uint8).numpy().tobytes()
                    if hashlib.sha256(actual).hexdigest() != identity["sha256"]:
                        raise ValueError("Accelerator rotary producer differs from preparation")
                else:
                    data = bytearray(resolve(identity).read_bytes())
                    if len(data) != value.numel() * value.element_size() or hashlib.sha256(data).hexdigest() != identity["sha256"]:
                        raise ValueError("Rotary table length or content changed")
                    value = torch.frombuffer(data, dtype=torch.bfloat16).reshape(value.shape)
                output.append(value)
        self.words[str(sequence)] = row
        # No value from a mock readback can be consumed by the model.
        return None if self.prefix else tuple(output)

    def finish(self):
        if not self.request or self.finished or len(self.words) != len(self.request["widths"]):
            raise ValueError("Incomplete rotary constants")
        if ("kv_topology" in self.request) != self.kv_read:
            raise ValueError("Missing KV topology receipt")
        self.finished = True
        if self.prefix:
            from tt_finetune.runtime.worker_fences import Collected
            if self.role == "component":
                write("ROTARY_WORDS.json", self.words)
            raise Collected

    def check_stage(self, stage):
        if (stage == "prepared" or stage.startswith(("forward-", "backward-", "adamw-"))) and (
                self.component or self.prefix and self.request is not None
                or self.proof is not None and not self.finished):
            raise ValueError("Training cannot use an incomplete or component-only rotary scope")


def prepare_prefix(job, discovery, packer, completions, launch):
    from .pjrt_resources import propose, verify_bound

    request = pin(discovery / "ROTARY_REQUEST.json")
    root = job / "rotary"
    root.mkdir()
    bound = root / "bound"
    physical = root / "physical"
    bound.mkdir()
    physical.mkdir()
    proposal = propose(discovery, packer, completions)
    stages = [name for name in proposal["stages"] if name != "local-partition-return"]
    expected = ["start", "rotary", *[f"tables-{s}" for s in read(resolve(request))["widths"]], "drained", "finish"]
    if stages != expected or proposal["admission"] is not False:
        raise ValueError("Non-initialization events in rotary component")
    write(bound / "PROPOSED.json", proposal)
    if launch("rotary-bound", bound, producer=request):
        raise RuntimeError("Rotary address-bound walk failed")
    proof = verify_bound(bound, proposal, completions)
    component = dict(proposal, contract="PJRT_BOUND_COMPONENT_CHECK_V1", bound=proof)
    approval = physical / "COMPONENT.json"
    write(approval, component)
    if launch("component", physical, pin(approval), producer=request):
        raise RuntimeError("Rotary initialization failed")
    observed = verify_bound(physical, proposal, completions, physical=True)
    if observed != dict(proof, hardware_run=True):
        raise ValueError("Rotary resource usage differs from the approved walk")
    verified = physical / "VERIFIED.json"
    write(verified, observed)
    evidence = root / "TABLES.json"
    receipt = dict(request=read(resolve(request)), verified=pin(verified),
                   tables=read(physical / "ROTARY_WORDS.json"))
    if "kv_topology" in receipt["request"]:
        receipt["kv_receipt"] = pin(physical / "KV_RECEIPT.json")
    write(evidence, receipt)
    return pin(evidence)
