"""Original logical-parameter source-typed clipping with raw physical publication.

The legacy BF16 LoRA packed reduction owners remain unchanged. This policy retains each
original matrix shape and parameter order, as get_total_norm does on TT-XLA.
It contains no HOST gradient reads or independent optimizer mathematics.
"""
import math

import torch


class SourceTypedGradientClip:
    contract = 'SOURCE_FP32_LOGICAL_PARAMETER_ORDER_L2_CLIP_V1'

    def __init__(self, packed, maximum, *, allow_bf16_modules=False):
        if type(allow_bf16_modules)is not bool:
            raise ValueError('BF16 module clipping requires an explicit typed policy choice')
        if packed.trainable_pages.dtype not in ((torch.bfloat16,torch.float32)if allow_bf16_modules else (torch.float32,)):
            raise ValueError('Source-typed clipping requires the actual BF16 or FP32 parameter lane')
        self.state_dtype=packed.trainable_pages.dtype
        if self.state_dtype==torch.bfloat16:
            self.contract='SOURCE_BF16_LOGICAL_PARAMETER_ORDER_L2_CLIP_V1'
        if maximum is not None and (type(maximum) not in (int,float)
                or not math.isfinite(maximum) or maximum <= 0):
            raise ValueError('Gradient maximum must be positive finite or explicit None')
        self.packed = packed
        self.maximum = None if maximum is None else float(maximum)
        packed.global_norm_scalar_order()

    def provenance(self):
        return dict(reduction_contract=self.contract,state_dtype=str(self.state_dtype),
            gradient_layout_sha256=self.packed.gradient_plan.sha256,
            source_parameter_order=list(self.packed.norm_parameter_order),
            logical_gradient_shapes=[list(self.packed.logical_state()[name].shape)
                for name in self.packed.norm_parameter_order],
            exact_logical_parameter_norm_then_stacked_norm=True,
            maximum=self.maximum,disabled_is_raw_passthrough=self.maximum is None,
            raw_word_publication_preserves_physical_padding=True,
            configured_child_programs_NOT_measured=None,numerical_accepted=False,
            selection_NOT_execution_proof=True)

    def __call__(self, gradients):
        logical = self.packed.logical_gradients(gradients)
        if self.maximum is None:
            return gradients, None, None
        order = self.packed.norm_parameter_order
        # Recover the original contiguous logical gradient, rather than let
        # a strided slice of physical tile padding select another reduction.
        norms = [torch.linalg.vector_norm(logical[name].contiguous(), 2.0) for name in order]
        total = torch.linalg.vector_norm(torch.stack(norms), 2.0)
        coefficient = torch.clamp(self.maximum / (total + 1e-6), max=1.0)
        changed = self.packed.pack_logical_gradients({name:logical[name]*coefficient.to(gradients.device)
                                                    for name in order})
        if gradients.device.type == 'xla':
            if not hasattr(self, '_publication'):
                if self.state_dtype==torch.float32:
                    from ..kernels.tt_lang_fp32_physical_state_merge import (
                        FP32PhysicalStateMergePlan as Plan, build_fp32_physical_state_merge as build)
                else:
                    from ..kernels.tt_lang_physical_state_merge import (
                        PhysicalStateMergePlan as Plan, build_physical_state_merge as build)
                from .dense_projection import DenseDestinations
                rows = gradients.shape[0]
                regions = tuple((r.page_offset,*r.physical_shape,*r.logical_shape)
                                for r in self.packed.regions if r.parameter_name is not None)
                self._publication = build(Plan(rows,regions))
                self._destinations = DenseDestinations(gradients.device,namespace=140670)
            output = self._destinations.buffer('source_typed.gradient_clip',tuple(gradients.shape),dtype=self.state_dtype)
            changed = self._publication(gradients,changed,output)
        elif gradients.device.type in ('cpu','meta'):
            # Word-selecting publication, including nonzero/signed padding.
            mask = self.packed.pack_logical_gradients({name:torch.ones_like(value)
                                                      for name,value in logical.items()}).bool()
            changed = torch.where(mask,changed,gradients)
        else:
            raise ValueError('Source-typed clipping requires an explicitly represented device')
        return changed, total, coefficient
