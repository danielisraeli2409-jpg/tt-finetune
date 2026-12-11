"""Construct typed native blocks from actual packed state and numerical plan.

This factory performs no model forward and reads no reference artifacts. Frozen
matrices are shared across buckets; scratch/checkpoints/RNG owners are private.
"""
from dataclasses import replace
import torch

from .dense_fp32_base_bf16_rank_lora import FP32BaseBF16RankProjection
from .dense_fp32_rank_lora import FP32RankLoRAProjection
from .dense_mixed_sequential_block import MixedBF16Projection, MixedSequentialBlock
from .dense_mixed_sequential_norm import MixedSequentialAffineNorm
from .dense_phased_sequential_chain import PhasedSequentialLayerChain, ROLE, ROLES
from .dense_phased_sequential_plan import PhasedSequentialExecutionPlan
from .dense_projection import DenseDestinations


def _stochastic_owners(sites, contract, controller, *, compact, pattern, device,
                       destinations, boundary):
    """Bind each site to its real physical owner, with no unused full matrix."""
    from .dense_two_axis_phased_attention import PhasedTwoAxisPlan, DensePhasedTwoAxisAttention
    if (type(compact) is not bool or len(sites) != 3
            or {s.identity.split('.', 1)[1] for s in sites}
                != {'probability', 'attention_residual', 'mlp_residual'}
            or any(s not in controller.frame().plan.sites for s in sites)):
        raise ValueError('phased stochastic owners need the actual complete controller consumers')
    stochastic, attention = {}, None
    for site in sites:
        role = site.identity.split('.', 1)[1]
        if compact and role == 'probability':
            attention = DensePhasedTwoAxisAttention(
                PhasedTwoAxisPlan(contract.heads, contract.tokens, contract.dimension,
                    contract.qkv_dtype, site, batch_size=contract.batch_size), pattern=pattern, device=device,
                destinations=destinations.scoped('compact_attention'), boundary=boundary)
            stochastic[role] = attention
        else:
            stochastic[role] = controller.owner(site, device=device,
                destinations=destinations.scoped(site.identity))
    return stochastic, attention


def build_phased_sequential_chain(packed, profile, controller, *, device, boundary,
                                 namespace=0, shared_frozen_from=None):
    device = torch.device(device)
    tokens = packed.shape.sequence_length
    batch = packed.shape.batch_size
    if (device.type != 'xla' or not isinstance(profile, PhasedSequentialExecutionPlan)
            or packed.canonical is not profile.canonical or tokens not in profile.phased_plans
            or not callable(boundary)
            or type(namespace) is not int or not 0 <= namespace < 2**16
            or controller.frame().plan != profile.phased_plans[tokens]
            or any(contract.batch_size != batch for contract in profile.block_contracts[tokens])):
        raise ValueError('phased factory requires its actual XLA packed/plan/controller geometry')
    if shared_frozen_from is not None and (
            not isinstance(shared_frozen_from, PhasedSequentialLayerChain)
            or shared_frozen_from.packed.canonical is not packed.canonical
            or shared_frozen_from.device != device):
        raise ValueError('phased buckets may share only the identical canonical frozen authority')
    from .dense_two_axis_phased_attention import (
        selected_policy, COMPACT, observed_mask_pattern)
    if profile.attention_memory_policy != selected_policy():
        raise ValueError('phased attention policy changed after actual semantic/resource planning')
    compact = profile.attention_memory_policy == COMPACT
    blocks = []
    for index, (layer, contract, host_mask) in enumerate(zip(packed.canonical.layers,
            profile.block_contracts[tokens], profile.attention_masks[tokens], strict=True)):
        destinations = DenseDestinations(device, namespace=266000000 + namespace*2**24 + index)
        prior = None if shared_frozen_from is None else shared_frozen_from.layers[index]
        if compact:
            pattern = observed_mask_pattern(host_mask, tokens=tokens, batch_size=batch)
            mask = floor = None
        else:
            pattern = None
            mask, floor = boundary((host_mask.to(device), torch.tensor(torch.finfo(torch.bfloat16).min,
                dtype=torch.float32, device=device)))
        projections = {}
        qkv = [layer.projection(r) for r in ('q', 'k', 'v')]
        base_width, rank_width = sum(p.weight_out_in.shape[0] for p in qkv), sum(p.logical_rank for p in qkv)
        for role in ROLES:
            p, name = layer.projection(role), ROLE.get(role, role)
            widths = dict(reference_base_width=base_width if role in ('q', 'k', 'v') else p.weight_out_in.shape[0],
                          reference_rank_width=rank_width if role in ('q', 'k', 'v') else p.logical_rank)
            options = dict(tokens=batch*tokens, device=device, destinations=destinations.scoped(role))
            if index == 0 and role != 'o':
                # DenseProjectionOwner already supports readonly same-canonical
                # sharing. Do not copy a second frozen base into each bucket.
                owner = MixedBF16Projection(p, boundary=boundary, **options, **widths,
                    **(dict(shared_frozen_from=prior.projections[name]) if prior is not None else {}))
            else:
                weight, bias = p.weight_out_in, p.bias
                if prior is not None:
                    old = prior.projections[name]
                    weight = old.weight
                    # FP32 affine vector is small; frozen matrices remain BF16
                    # and shared. Recover the original exact BF16 bias words.
                    bias = old.bias.reshape(-1).bfloat16()
                kind = FP32RankLoRAProjection if index == 0 else FP32BaseBF16RankProjection
                owner = kind(weight, bias, rank=p.logical_rank, scale=p.lora_scale, **options,
                    **(widths if index != 0 else {}))
            projections[name] = owner
        norms = {}
        for role, norm in (('input', layer.input_norm), ('post', layer.post_norm)):
            if prior is not None:
                norm = replace(norm, weight=prior.norms[role].weight, bias=prior.norms[role].bias)
            norms[role] = MixedSequentialAffineNorm(norm, tokens=tokens, device=device,
                source_dtype=contract.input_dtype if role == 'input' else torch.float32,
                output_dtype=contract.qkv_dtype if role == 'input' else contract.mlp_dtype,
                centered_dtype=torch.bfloat16 if index == 0 and role == 'input' else torch.float32,
                batch_size=batch)
        sites = [s for s in profile.phased_plans[tokens].sites if s.identity.startswith(f'layer{index}.')]
        stochastic, attention = _stochastic_owners(sites, contract, controller,
            compact=compact, pattern=pattern, device=device, destinations=destinations, boundary=boundary)
        blocks.append(MixedSequentialBlock(projections, norms, stochastic, contract=contract,
            mask=mask, floor=floor, destinations=destinations, boundary=boundary, attention=attention))
    return PhasedSequentialLayerChain(packed, tuple(blocks), boundary=boundary)
