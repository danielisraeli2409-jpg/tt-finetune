"""Associate the device guard and holder check with the exact closed public process."""
from pathlib import Path
import time
from compare_control import lane_idle, pin, read
from run_public_case import write


def observe(trial, bridge):
    plan = read(trial / "RUN_PROTOCOL.json")
    guard = read(bridge)
    sid = plan["stable_card"]
    device = (Path("/dev/tenstorrent/by-id") / sid).resolve(strict=True)
    terminal = trial / "TERMINAL.json"
    training = trial / "run" / ("REFERENCE_RESULT.json" if plan.get("purpose") == "original_reference"
                                else "PUBLIC_FIT_RESULT.json")
    status = read(terminal)
    if time.time_ns() < status["ended_ns"]:
        raise ValueError("Closure precedes public process return")
    idle = lane_idle(guard, guard["devices"][sid], device)
    write(trial / "DEVICE_CLOSE.json", dict(card=sid, device=str(device),
        terminal=pin(terminal), result=pin(training) if training.is_file() else None,
        observed_ns=time.time_ns(), idle_after_exit=idle))
    if not idle:
        raise RuntimeError("Device is still held or quarantined")
