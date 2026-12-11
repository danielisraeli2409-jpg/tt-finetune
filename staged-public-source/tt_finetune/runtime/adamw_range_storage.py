"""Select bounded private update geometry, never alter parameter/moment state.

The default bound is a small fraction of the actual device DRAM guard. Public
admission tries this ONLY after existing fitting schedules fail. An explicit
byte bound is available for qualification of the same owner on smaller packs.
"""
from pathlib import Path
import tempfile

import torch

from .dense_frozen_score_memory import tiled_interleaved_dram_bytes

BOUNDED = 'bounded_private_v3'


def bounded_private_budget(policy):
    if policy == BOUNDED:
        from .execution_planner import HardwareCapabilities
        return HardwareCapabilities().dram_bytes // 32
    if policy.startswith(BOUNDED + ':'):
        value = policy[len(BOUNDED)+1:]
        if value.isascii() and value.isdecimal() and str(int(value)) == value and 0 < int(value) < 2**63:
            return int(value)
        raise ValueError('unknown AdamW bounded private byte budget')
    if policy in ('', 'legacy', 'compact_metadata_v2'):
        return None
    raise ValueError('unknown AdamW template storage policy: ' + policy)


def private_specs(rows):
    return [dict(source_operand=5,memory='clone',shape=[4*rows,32],data_format='BFloat16',layout='tile'),
        dict(source_operand=6,memory='clone',shape=[rows,32],data_format='Float32',layout='tile'),
        dict(source_operand=6,memory='clone',shape=[rows,32],data_format='Float32',layout='tile')]


def private_bytes(rows):
    return sum(tiled_interleaved_dram_bytes(tuple(spec['shape']),
        torch.bfloat16 if spec['data_format']=='BFloat16' else torch.float32,
        bank_count=8,alignment_bytes=64) for spec in private_specs(rows))


def selected_range_rows(rows, *, granularity=1):
    """Largest complete tile range within the selected actual private bound."""
    if (type(rows) is not int or type(granularity) is not int or rows<=0 or granularity<=0
            or rows % (32*granularity)):
        raise ValueError('bounded AdamW requires complete actual parameter/granularity pages')
    from .public_training_memory_policy import selected_training_storage,ADAMW
    budget = bounded_private_budget(selected_training_storage(ADAMW,'').strip())
    if budget is None or private_bytes(rows) <= budget:
        return None  # Preserve the original compact four-phase owner exactly.
    quantum = 32*granularity
    if private_bytes(quantum)>budget:
        raise ValueError('bounded AdamW private budget cannot hold one physical tile range')
    low,high = 1,rows//quantum
    while low<high:
        middle=(low+high+1)//2
        if private_bytes(middle*quantum)<=budget: low=middle
        else: high=middle-1
    return low*quantum


def build_range_descriptor_owner(descriptor_bundle, chunk_rows, *, execution_plan=None):
    """Use current phase producers in a private per-owner metadata cache.

    Never write into an accepted descriptor bundle or another worker's cache.
    Descriptor generation allocates no optimizer tensors and uses no new math.
    """
    from ..kernels.adamw_descriptor_bundle import load_exact_adamw_descriptor_bundle
    from ..kernels.tt_lang_adamw_range_descriptor_owner import AdamWRangePlan,build_range_adamw
    from .descriptor_builder import build_adamw_descriptor_bundle
    from .descriptor_provenance import adamw_owned_source_fingerprint
    bundle = load_exact_adamw_descriptor_bundle(descriptor_bundle)
    plan = (AdamWRangePlan(bundle.rows,bundle.gradient_prefix_pages,chunk_rows,bundle.granularity)
        if execution_plan is None else execution_plan)
    if (plan.full_rows!=bundle.rows or plan.gradient_prefix_pages!=bundle.gradient_prefix_pages):
        raise ValueError('Explicit optimizer groups changed the original physical arena')
    if execution_plan is None and chunk_rows>=bundle.rows:
        raise ValueError('bounded AdamW requires a genuinely smaller private range')
    root = Path(tempfile.mkdtemp(prefix='tt-finetune-adamw-ranges-'))
    local, hashes = {}, {}
    for rows in sorted({rows for _,rows in plan.ranges}):
        target = root/('r'+str(rows)+'.g'+str(plan.granularity))
        build_adamw_descriptor_bundle(target,rows=rows,prefix_pages=0,granularity=plan.granularity)
        actual = load_exact_adamw_descriptor_bundle(target,rows=rows,gradient_prefix_pages=0,
            gradient_pages=rows//32,granularity=plan.granularity)
        local[rows],hashes[str(rows)] = str(target),dict(actual.hashes)
    operation = build_range_adamw(plan,tuple(sorted(local.items())))
    operation.rows = bundle.rows
    operation.gradient_page_offset = bundle.gradient_prefix_pages
    operation.gradient_pages = bundle.gradient_pages
    operation.granularity = plan.granularity
    operation.descriptor_bundle = str(Path(descriptor_bundle))
    operation.descriptor_hashes = dict(bundle.hashes)
    operation.range_descriptor_hashes = hashes
    operation.range_descriptor_bundles = local
    operation.range_owned_source_sha256 = adamw_owned_source_fingerprint()
    operation.artifact_format = 4
    operation.compact_template_seeds = True
    operation.compact_private_specs = private_specs(plan.private_rows)
    operation.adamw_range_rows = chunk_rows
    operation.experimental_backend = BOUNDED
    return operation


def build_public_optimizer_group_owner(descriptor_bundle,packed,policy):
    from .native_execution_policy import physical_page_plan
    plan=physical_page_plan(packed,policy)
    owner=build_range_descriptor_owner(descriptor_bundle,plan.private_rows,execution_plan=plan)
    owner.public_optimizer_execution_policy=dict(requested=vars(policy),
        actual_page_groups=plan.page_groups,
        requested_pack_granularity=policy.pack_granularity(packed.trainable_pages.element_size()),
        actual_maximum_group_parameter_payload_bytes=plan.private_rows*32*packed.trainable_pages.element_size(),
        canonical_state_layout_unchanged=True,
        global_gradient_clipping_unchanged=True,elementwise_compute_CPP_unchanged=True)
    return owner
