"""Shape-derived exact AdamW descriptor selection and caching."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

from .geometry_planner import GeometryPlan
from .descriptor_provenance import adamw_owned_source_fingerprint, descriptor_payloads_match


def _matches(
    path: Path, *, rows: int, prefix_pages: int, gradient_pages: int,
) -> bool:
    try:
        manifest = json.loads((path / "manifest.json").read_text())
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(manifest, dict):
        return False
    return (
        manifest.get("backend")
        == "blackhole_exact_adamw_descriptor_bundle_v1"
        and manifest.get("rows") == rows
        and manifest.get("gradient_prefix_pages") == prefix_pages
        and manifest.get("gradient_pages") == gradient_pages
        and manifest.get("execution_performed") is False
        and manifest.get("owned_source_sha256") == adamw_owned_source_fingerprint()
        and descriptor_payloads_match(path, manifest)
    )


def descriptor_cache_path(root: str | Path, plan: GeometryPlan) -> Path:
    root = Path(root)
    contract = dict(rows=plan.optimizer_state_rows,
                    prefix_pages=plan.optimizer_gradient_prefix_pages,
                    gradient_pages=plan.optimizer_gradient_pages,
                    owned_source_sha256=adamw_owned_source_fingerprint())
    key = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    return root / "generated" / "descriptor_cache" / key


def resolve_descriptor_bundle(
    root: str | Path,
    plan: GeometryPlan,
    *,
    generate: bool = False,
) -> Path:
    """Resolve by physical contract, optionally compiling a cached bundle.

    Logical ranks sharing the same physical tile rank intentionally share one
    descriptor. Batch changes only the scratch-prefix offset and therefore
    receives a distinct cached physical contract without becoming a runtime
    implementation branch.
    """

    if not plan.admitted:
        raise ValueError(f"geometry is not admitted: {plan.admission_reason}")
    root = Path(root).resolve()
    expected = {
        "rows": plan.optimizer_state_rows,
        "prefix_pages": plan.optimizer_gradient_prefix_pages,
        "gradient_pages": plan.optimizer_gradient_pages,
    }
    cache = descriptor_cache_path(root, plan)
    candidates = [cache]
    generated = root / "generated"
    candidates.extend(
        path.parent for path in generated.glob("adamw_descriptors_*/manifest.json")
    )
    candidates.extend(
        path.parent for path in generated.glob(
            "descriptor_cache/*/manifest.json"
        )
    )
    for candidate in candidates:
        if _matches(candidate, **expected):
            return candidate
    if not generate:
        raise FileNotFoundError(
            "no intact exact AdamW descriptor matches current owned source and derived geometry: "
            f"rows={expected['rows']}, prefix_pages={expected['prefix_pages']}, "
            f"gradient_pages={expected['gradient_pages']}"
        )

    from .descriptor_builder import build_adamw_descriptor_bundle
    build_adamw_descriptor_bundle(cache,rows=expected["rows"],
                                 prefix_pages=expected["prefix_pages"])
    if not _matches(cache, **expected):
        raise RuntimeError("generated AdamW descriptor contract does not match")
    return cache
