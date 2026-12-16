"""Observe the original bounded update-4 CQ publication entirely from HOST files."""

from contextlib import contextmanager
from types import ModuleType
import json
from pathlib import Path
import threading
import time


import hashlib


def _reader_class(venv):
    # The shipped progress reader uses only the standard library. Load the
    # installed file directly so a HOST-only coordinator never imports PJRT.
    modules = list(venv.glob("lib/python*/site-packages/tt_finetune/runtime/native_progress.py"))
    if len(modules) != 1:
        raise ValueError("The authenticated standalone environment has no unique Native progress reader")
    module = ModuleType("_installed_native_progress_observer")
    module.__file__ = str(modules[0])
    exec(compile(modules[0].read_bytes(), module.__file__, "exec"), module.__dict__)
    return module.NativeProgressReader


def _write(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, indent=2)
        stream.write("\n")


def _record(progress, evidence, stop):
    try:
        protocol = json.loads((evidence/"RUN_PROTOCOL.json").read_bytes())
        provenance = protocol["pip_provenance"]
        raw = Path(provenance["path"]).read_bytes()
        receipt = json.loads(raw)
        venv = Path(receipt["venv"])
        if (hashlib.sha256(raw).hexdigest() != provenance["sha256"]
                or receipt["canonical_commit"] != protocol["source_commit"]
                or venv != evidence.parent / "venv"
                or receipt["status"] != "CLEAN_OFFLINE_PIP_PROVENANCE_PASS"
                or progress != Path(protocol["run_directory"])/"training/NATIVE_PROGRESS.jsonl"):
            raise ValueError("Unexpected installation for the bounded observation")
        reader = _reader_class(venv)(progress, initial=0, total=24, steps=24, logging_steps=1,
                                     emit=lambda *args, **kwargs: None)
        while not stop.is_set():
            if progress.is_file():
                before = progress.stat()
                reader.drain()
                raw = progress.read_bytes()
                after = progress.stat()
                if reader.last_local > 4:
                    raise ValueError("The exact completed fourth-update publication was missed")
                stable = (before.st_ino, before.st_dev, before.st_size, before.st_mtime_ns) == (
                    after.st_ino, after.st_dev, after.st_size, after.st_mtime_ns)
                if stable and reader.last_local == reader.displayed_count == 4 and not reader.pending:
                    rows = raw.splitlines()
                    last = json.loads(rows[-1])
                    if (len(rows) == 4 and last["observation_boundary"] == "COMPLETED_INPUT_WINDOW"
                            and last["completed_window_last_local_step"] == 4
                            and last["completion_proof"] == "EXISTING_CQ_FINISH_AND_EXACT_DEVICE_EPOCH_COUNTER"):
                        _write(evidence / "BOUNDED_UPDATE4_PUBLICATION.json", dict(
                            progress_path=str(progress), progress_inode=after.st_ino, progress_device=after.st_dev,
                            existing_CQ_progress_publication_mtime_realtime_ns=after.st_mtime_ns,
                            genuine_completed_four=True, warmup_updates=4,
                            audit_observed_realtime_ns=time.time_ns(), audit_observed_monotonic_ns=time.monotonic_ns(),
                            no_extra_device_synchronization_or_profiling=True))
                        return
            stop.wait(0.5)
        raise ValueError("Public subprocess exited before the fourth publication was observed")
    except Exception as failure:
        _write(evidence / "BOUNDED_TIMING_OBSERVATION_OPEN.json",
               dict(status="OPEN", reason=f"{type(failure).__name__}: {failure}"))


@contextmanager
def observe_publication(enabled, progress, evidence):
    """Place around the existing public launch. No hardware operations or training hooks."""
    if not enabled:
        yield
        return
    stop = threading.Event()
    thread = threading.Thread(target=_record, args=(Path(progress), Path(evidence), stop),
                              name="bounded-cq-file-observer", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()
