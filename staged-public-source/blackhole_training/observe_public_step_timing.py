"""Observe existing public-loop timing without changing device execution.

Compile counters are read after the loop's own timer has stopped. No tensor
comparison, tensor read, extra device fence or per-step file write is added.
The outer interval additionally includes epoch/dataloader setup between steps;
the original progress/checkpoint/evaluation callback is excluded from both.
This records evidence only; a separate verifier must accept a timing window.
"""
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter


def compile_count():
    from torch_xla.debug import metrics
    data = metrics.metric_data("CompileTime")
    return None if data is None else int(data[0])


def observed_callback(callback, rows, *, counter=compile_count, clock=perf_counter):
    previous = counter()
    started = clock()

    def observe(record, state):
        nonlocal previous, started
        ended = clock()
        current = counter()
        rows.append(dict(**asdict(record), host_interval_seconds=ended-started,
            compile_samples_before=previous,compile_samples_after=current,
            compile_samples_delta=(None if previous is None or current is None else current-previous)))
        try:
            if callback is not None:
                callback(record,state)
        finally:
            # Callback compilation (e.g. validation) must not be attributed to
            # the following training step. The records still expose it below.
            after_callback = counter()
            rows[-1]["compile_samples_after_callback"] = after_callback
            previous = after_callback
            started = clock()
    return observe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("module")
    parser.add_argument("arguments",nargs=argparse.REMAINDER)
    args = parser.parse_args()
    active_debug = [key for key,value in os.environ.items()
                    if key.startswith("TT_FINETUNE_DEBUG_") and value not in ("","0","false","False")]
    if active_debug:
        raise ValueError(f"timing requires diagnostic switches disabled: {active_debug}")
    from tt_finetune.runtime.loop import TrainingLoop
    original = TrainingLoop.__init__
    report = dict(scope="public_loop_timing_observer",completed=False,loops=[],
        adds_device_fences=False,adds_tensor_reads=False,per_step_file_writes=False)

    def initialize(self,config,ops,*,on_step=None):
        if getattr(ops,"audit_gradients",False):
            raise ValueError("timing cannot include correctness tensor auditing")
        loop = dict(config=asdict(config),ops_type=f"{type(ops).__module__}.{type(ops).__name__}",steps=[])
        report["loops"].append(loop)
        original(self,config,ops,on_step=observed_callback(on_step,loop["steps"]))

    TrainingLoop.__init__ = initialize
    sys.argv = [args.module,*args.arguments]
    try:
        runpy.run_module(args.module,run_name="__main__")
        report["completed"] = True
    finally:
        TrainingLoop.__init__ = original
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
