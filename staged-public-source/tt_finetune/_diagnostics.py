"""Format public failures without replacing the exception or its evidence."""
from __future__ import annotations

import errno
import json
import re
import textwrap
from collections.abc import Mapping

from . import errors
from ._terminal import clean


def _short(value):
    text = " ".join(clean(value).split())
    text = re.sub(r"(?i)\b(authorization:\s*bearer|token|password|api[_-]?key)([\s:=]+)\S+",
                  r"\1\2[redacted]", text)
    text = re.sub(r"\bhf_[A-Za-z0-9]{12,}", "[redacted]", text)
    return text[:536] + " ..." if len(text) > 540 else text


def _reason(error):
    if isinstance(error, json.JSONDecodeError):
        return f"Invalid JSON at line {error.lineno}, column {error.colno}. {error.msg}"
    mark = getattr(error, "problem_mark", None)
    if mark is not None and hasattr(mark, "line") and hasattr(mark, "column"):
        return f"Invalid YAML at line {mark.line+1}, column {mark.column+1}. {getattr(error, 'problem', '')}"
    if isinstance(error, FileNotFoundError):
        return f"File or directory not found. {error.filename or error}"
    return str(error).strip() or type(error).__name__


def _advice(error, kinds, allocation):
    text = str(error).lower()
    if isinstance(error, OSError) and error.errno in (errno.ENOSPC, errno.EDQUOT):
        return "Storage exhausted", "Free space on the affected filesystem and check your disk quota."
    if isinstance(error, PermissionError):
        return "Access denied", "Check read and write permissions on the reported path."
    if isinstance(error, FileExistsError):
        return "Output already exists", "Choose a new output directory or explicitly resume from a valid checkpoint."
    if isinstance(error, FileNotFoundError):
        return "Missing file", "Check the path and whether the file is accessible in this environment."
    if isinstance(error, (errors.TTDependencyError, ImportError)):
        return "Missing runtime dependency", "Run 'tt-finetune doctor' in the same Python environment."
    if isinstance(error, MemoryError) or "host resource limit" in text or "host out of memory" in text:
        return "Host memory limit", "Free system RAM or wait for other jobs to finish. Keep the host reserve intact."
    if isinstance(error, errors.TTDeviceError) or "no idle healthy blackhole" in text or "temperature guard" in text:
        return "Device unavailable", "Check device health, permissions and active jobs with 'tt-finetune doctor'."
    if allocation.get("genuine_allocation_failure_NOT_estimated_exclusion"):
        return "Device allocation failed", "Check the reported allocation and contiguous space per bank. Review the workload's memory requirements."
    if "fragmentation" in kinds:
        return "No compatible placement", "Check contiguous space per bank and the reported live allocations."
    if isinstance(error, errors.TTOutOfMemoryError) and not kinds:
        return "Memory allocation problem", "Check the allocator log for the memory pool and failed request size."
    if "capacity" in kinds:
        return "Device memory constraint", "Review the reported plan and available memory. A planning decline alone does not prove physical exhaustion."
    if isinstance(error, errors.TTInvalidLoRATargetError):
        return "Invalid adapter target", "Check target_modules against the loaded model's projection names."
    if kinds or isinstance(error, (errors.TTUnsupportedGeometryError, errors.TTUnsupportedModelError)):
        return "No compatible training plan", "Check the listed model, input and adapter requirements. Use 'tt-finetune supports' for a static compatibility check."
    if isinstance(error, errors.TTCompileError):
        return "Compilation failed", "Inspect the compiler diagnostic and verify the installed runtime with 'tt-finetune doctor'."
    if isinstance(error, TimeoutError):
        return "Operation timed out", "Inspect the last completed stage and the worker log before retrying."
    if getattr(error, "problem_mark", None) is not None or isinstance(error, json.JSONDecodeError):
        return "Invalid configuration or data", "Check the syntax at the reported line and column."
    if isinstance(error, (ValueError, TypeError)):
        return "Validation failed", "Check the reported field or data against the expected format."
    return "Operation failed", "Inspect the full traceback and any worker log before retrying."


def describe(error, display=None, *, command=None):
    declines = [d for d in getattr(error, "candidate_declines", ()) or () if isinstance(d, Mapping)]
    allocation = getattr(error, "allocation_details", None)
    if not isinstance(allocation, Mapping):
        allocation = {}
    title, advice = _advice(error, {d.get("kind") for d in declines}, allocation)
    lines = [f"TT-Finetune  |  {title}  ({type(error).__name__})"]

    def detail(key, value):
        if value is not None:
            lines.append(textwrap.fill(_short(value), width=94, initial_indent=f"  {key:<14}",
                                       subsequent_indent=" "*16, break_on_hyphens=False))

    if display is not None:
        detail("Stage", display.phase)
        detail("Model", display.fields["Model"])
        detail("Config", display.fields["Config"])
        detail("Execution", display.mode)
        if display.last_step:
            detail("Last reported", f"Step {display.last_step} (checkpoint status is separate)")
    elif command:
        detail("Command", command)

    def sizes(data):
        for field, label in (("required_bytes", "Required"), ("available_bytes", "Available"),
                             ("requested_bytes_as_reported", "Requested"), ("available_bytes_per_bank", "Free / bank"),
                             ("largest_free_block_bytes_per_bank", "Block / bank")):
            amount = data.get(field)
            if type(amount) is int:
                detail(label, f"{amount:,} bytes" + (f" ({amount / 2**30:.2f} GiB)" if amount >= 2**20 else ""))

    if declines:
        for item in declines:
            detail("Declined", f"{item.get('strategy')} / {item.get('stage')} / {item.get('kind')}")
            detail("Reason", item.get("reason"))
            if isinstance(item.get("evidence"), Mapping):
                sizes(item["evidence"])
    else:
        detail("Reason", _reason(error))
    if allocation.get("execution_phase") not in (None, "UNKNOWN"):
        detail("Allocation", allocation["execution_phase"])
    sizes(allocation)
    detail("Next", advice)
    log = getattr(error, "preparation_worker_log", None)
    path = log.get("path") if isinstance(log, Mapping) else None
    if display is not None and not path and display.log and display.log.is_file():
        path = display.log
    detail("Worker log", path)
    return "\n".join(lines)
