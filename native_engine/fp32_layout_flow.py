"""Compose the original FP32 port proofs with the closed layout linker."""

from collections import defaultdict
import json
from pathlib import Path

from native_engine.original_optimizer_loader import original_globals, original_module
from native_engine.structural import module_documents


def plan(program, documents, selected):
    original = original_module("prepare_native_FP32_layout_flow10567")
    if "direct_physical_boundaries" in program:
        # The direct compiler carries the same parallel bindings in the
        # variant schedule. Include its startup exit explicitly in the
        # original planner's view of final readback owners.
        program = dict(program)
        for name in ("first_bindings", "steady_bindings", "first_step_final_bindings"):
            program.setdefault(name, [])
        program["final_bindings"] = [
            *program.get("final_bindings", ()),
            *program["variant_schedule"]["startup_final_bindings"],
        ]
    return original.plan(program, documents, selected)


def rewrite_key(module, candidate):
    """Reuse exact replacement bytes while keeping independent runtime IDs."""
    image = module["image"]
    return image["path"], image["sha256"], module["metadata"]["sha256"], json.dumps(candidate, sort_keys=True)


def proof(root):
    original = original_module("prepare_native_FP32_layout_flow10567")
    layout_only_proof = original_module("prepare_layout_only_FP32_ports_3189").proof
    if root.get("private", False):
        return None
    return original.proof(root) or layout_only_proof(root)


def eligible_programs(program, documents):
    """Restore the original numerical entry inside a multi-entry image."""
    read_consumer_proof = original_module("native_FP32_read_consumers13184").proof
    submitted = defaultdict(set)
    for sequence in program["blocks"].values():
        for instruction in sequence:
            if instruction["kind"] == "submit":
                submitted[instruction["binary_id"]].add(instruction["program"])
    selected = {}
    for binary, document in documents.items():
        programs = document["programs"]
        if len(programs) == 1:
            candidate = proof(programs[0])
        elif programs and submitted[binary] == {0}:
            # The original linker changes entry zero and checks the complete
            # signed metadata, including every unmodified sibling entry.
            candidate = read_consumer_proof(programs[0])
        else:
            continue
        if candidate is not None:
            selected[binary] = candidate
    return selected


def main():
    # The original driver owns code generation and the signed metadata check.
    # Bind the same combined selector in discovery and in the linker process.
    driver = Path(original_module("prepare_native_FP32_layout_flow10567").__file__)
    source = driver.read_text()
    for before, after in (
        ("from prepare_native_FP32_handoffs10564 import proof,read,pin,R,M",
         "from prepare_native_FP32_handoffs10564 import read,pin,R,M\n"
         "from native_engine.fp32_layout_flow import eligible_programs,module_documents,rewrite_key,plan as select_plan"),
        ("    docs={x['image']['binary_id']:read(x['metadata']['path'])for x in old['modules']};selected={}\n"
         "    for bid,d in docs.items():\n"
         "        if len(d['programs'])==1:\n"
         "            x=proof(d['programs'][0])\n"
         "            if x:selected[bid]=x\n",
         "    docs=module_documents(old);selected=eligible_programs(old,docs)\n"),
        ("selected,conversions,rejected=plan(old,docs,selected)",
         "selected,conversions,rejected=select_plan(old,docs,selected)"),
        ("    changes=[]\n    for row in new['modules']:",
         "    changes=[];rewritten={}\n    for row in new['modules']:"),
        ("        if bid not in selected:continue\n",
         "        if bid not in selected:continue\n"
         "        key=rewrite_key(row,selected[bid])\n"
         "        if key in rewritten:\n"
         "            prior=rewritten[key];before=copy.deepcopy(row)\n"
         "            row.update(image=dict(prior['after']['image'],binary_id=bid),metadata=prior['after']['metadata'])\n"
         "            changes.append(dict(prior,before=before,after=copy.deepcopy(row)))\n"
         "            continue\n"
         "        assert pin(row['image']['path'])=={k:row['image'][k]for k in ('path','sha256')}\n"),
        ("    # A descriptor-only binary retains old layout labels",
         "        rewritten[key]=changes[-1]\n"
         "    # A descriptor-only binary retains old layout labels"),
        ("selector=pin(R/'prepare_native_FP32_handoffs10564.py')",
         "selector=pin(__file__),original_read_selector=pin(R/'prepare_native_FP32_handoffs10564.py'),"
         "original_view_selector=pin(R/'prepare_layout_only_FP32_ports_3189.py'),"
         "original_multi_entry_selector=pin(R/'native_FP32_read_consumers13184.py'),"
         "driver=pin(R/'prepare_native_FP32_layout_flow10567.py')"),
    ):
        if source.count(before) != 1:
            raise ValueError("Original FP32 layout linker interface changed")
        source = source.replace(before, after)
    exec(compile(source, str(driver), "exec"),
         dict(original_globals(driver), __name__="__main__", __file__=__file__))


if __name__ == "__main__":
    main()
