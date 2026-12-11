"""Owned-source and payload integrity for compiled AdamW descriptions.

This is not PJRT executable deserialization or silicon qualification. Runtime
compatibility and numerical acceptance remain separate execution gates.
"""
import hashlib
import json
from pathlib import Path


PHASES = ("moments", "denominator", "epsilon", "parameter")


def adamw_owned_source_fingerprint() -> str:
    package = Path(__file__).resolve().parents[1]
    sources = [package / "kernels" / name for name in (
        "tt_lang_adamw.py", "tt_lang_adamw_exact.py",
        "tt_lang_program_composition.py",
    )]
    sources.extend(sorted((package / "kernels" / "cpp").glob("adamw_exact_*_compute.cpp")))
    if len(sources) <= 3:
        raise FileNotFoundError("exact AdamW native source resources are missing")
    sources.extend(package / "runtime" / name for name in (
        "descriptor_builder.py", "descriptor_provenance.py",
    ))
    digest = hashlib.sha256(b"tt-finetune-adamw-owned-source-v1\0")
    for path in sources:
        digest.update(path.relative_to(package).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def descriptor_payloads_match(path: Path, manifest: dict) -> bool:
    if manifest.get("phase_order") != list(PHASES):
        return False
    hashes = manifest.get("phase_sha256")
    if not isinstance(hashes, dict) or set(hashes) != set(PHASES):
        return False
    try:
        for phase in PHASES:
            payload = json.loads((path / f"{phase}.json").read_text())
            canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            if hashlib.sha256(canonical.encode()).hexdigest() != hashes[phase]:
                return False
    except (OSError, ValueError, TypeError):
        return False
    return True
