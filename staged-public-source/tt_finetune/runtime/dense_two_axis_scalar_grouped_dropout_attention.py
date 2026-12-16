"""Compact true-batch grouped composition for typed BF16 probability dropout."""
from dataclasses import replace
from functools import partial

import torch

from .dense_attention_semantics import DenseAttentionExecutionContract
from .dense_dropout import DenseDropoutController, DenseDropoutSite
from .dense_eager_attention import DenseEagerAttentionPlan
from .dense_eager_mask import DenseEagerMaskContract
from .dense_score_pipeline import DenseOrderedScorePipeline, DenseScoreScalarPhase
from .dense_compiled_dropout import pack_threefry_state
from .dense_phased_dropout import PhasedDropoutController, PhasedDropoutFrame, PhasedDropoutSite
from .dense_two_axis_canonical_bf16_attention import CanonicalTwoAxisBF16EagerAttention
from .dense_two_axis_canonical_dropout_attention import CanonicalDropoutTwoAxisEagerAttention
from .dense_two_axis_canonical_grouped_attention import CanonicalGroupedTwoAxisEagerAttention
from ..kernels.tt_lang_two_axis_bf16_scalar_dropout import BF16ScalarDropoutAttentionPlan
from ..kernels.tt_lang_two_axis_bf16_threefry_dropout import BF16FunctionalThreeFryAttentionPlan


class _BatchScalarDropoutAttention(CanonicalDropoutTwoAxisEagerAttention):
    def __init__(self, plan, contract, *, mask_contract, device, destinations, dropout_controller, batch_size,
                 functional_site=None):
        if (plan.query_heads != plan.kv_heads or plan.block_tokens != 32
                or type(contract.probability_dropout) is not DenseDropoutSite
                or any(dtype != torch.bfloat16 for dtype in (contract.score_operand_dtype,
                    contract.score_output_dtype, contract.probability_dtype))
                or contract.softmax_input_dtype != torch.float32 or contract.softmax_output_dtype != torch.float32):
            raise ValueError('batched scalar dropout needs its actual BF16 QK, FP32 softmax and BF16 probability site')
        contract.requires_bounded_eager()
        phases = tuple(DenseScoreScalarPhase(*phase) for phase in contract.score_scale_operations)
        if (not phases or not isinstance(mask_contract, DenseEagerMaskContract)
                or mask_contract.score_mask_operation != 'additive'
                or mask_contract.mask_dtype != torch.bfloat16 or mask_contract.clamp_min is not None
                or mask_contract.mask_after_phase != len(phases)
                or not isinstance(mask_contract.producer_sha256, str) or len(mask_contract.producer_sha256) != 64
                or dict(contract.eager_mask_provenance) != mask_contract.provenance()
                or mask_contract.window != plan.window or mask_contract.mask_fill != plan.mask_fill
                or mask_contract.table_tokens != plan.tokens):
            raise ValueError('batched scalar dropout needs the exact additive mask after its BF16 score phases')
        DenseOrderedScorePipeline(mask_contract, score_dtype=torch.bfloat16,
            scalar_phases=phases, mask_after_phase=mask_contract.mask_after_phase)
        CanonicalTwoAxisBF16EagerAttention._bind_bf16_geometry(
            self, plan, contract, mask_contract, device, destinations, batch_size=batch_size)
        self.functional_site=functional_site
        if functional_site is None:
            if type(dropout_controller) is not DenseDropoutController:
                raise ValueError('SplitMix dropout needs its actual controller')
            self._bind_probability_dropout(contract, dropout_controller,
                partial(BF16ScalarDropoutAttentionPlan, score_operations=contract.score_scale_operations))
        else:
            expected=contract.probability_dropout
            if (type(dropout_controller) is not PhasedDropoutController
                    or type(functional_site) is not PhasedDropoutSite
                    or functional_site not in dropout_controller.frame().plan.sites
                    or functional_site.identity!=expected.identity or functional_site.probability!=expected.probability
                    or functional_site.torch_dtype!=expected.dtype or functional_site.api!='functional_dropout'):
                raise ValueError('functional attention needs the actual original ThreeFry site and clock')
            self.public_scope_selected_at_construction=False
            self.dropout_controller=dropout_controller
            self.functional_score_operations=contract.score_scale_operations
            if contract.position_provenance:
                from .dense_bf16_split_position_observation import functional_bf16_score_operations
                self.functional_score_operations=functional_bf16_score_operations(contract)
            self._wrap_probability_plans(partial(BF16FunctionalThreeFryAttentionPlan,
                score_operations=self.functional_score_operations,site=functional_site,parallel_output_rows=True))

    def _valid_checkpoint_frame(self, frame):
        if self.functional_site is None:
            return super()._valid_checkpoint_frame(frame)
        return (type(frame) is PhasedDropoutFrame and frame.training
                and self.functional_site in frame.plan.sites
                and frame.plan is self.dropout_controller.frame().plan)

    def _probability_metadata(self, frame):
        site=self.functional_site
        if site is None:
            return super()._probability_metadata(frame)
        if not self._valid_checkpoint_frame(frame):
            raise ValueError('functional attention needs its original saved training frame')
        from .segmented_resident_engine import symbolic_frame_input
        metadata=symbolic_frame_input('threefry_site:' + site.identity, (32, 32), torch.int32)
        return pack_threefry_state(frame.key(site)).to(self.device) if metadata is None else metadata

    def _evaluate_dropout(self, q, k, v, metadata, *, prefix='', attention_context=None):
        if attention_context is None:
            raise ValueError('batched scalar dropout needs a compact mask for this execution')
        return super()._evaluate_dropout(q, k, v, metadata, prefix=prefix, attention_context=attention_context)

    def provenance(self):
        report = super().provenance()
        report.update(score_mask_profile='BF16_score_scalars_then_finite_additive_mask_then_FP32_softmax',
            public_selection_changed=False, public_admission_UNCHANGED=True)
        if self.functional_site is not None:
            report.update(contract='canonical_functional_threefry_BF16_probability_two_axis_candidate_v1',
                canonical_stochastic_input='original_functional_BF16_low7_threefry',
                original_probability_shape=list(self.functional_site.shape),
                actual_native_score_operations=tuple((op,scalar,str(dtype))
                    for op,scalar,dtype in self.functional_score_operations),
                immutable_metadata_reused_in_all_adjoints_and_rematerialization=True)
        return report


class CanonicalGroupedScalarDropoutTwoAxisEagerAttention(CanonicalGroupedTwoAxisEagerAttention):
    """Component entry requiring its explicit RNG, score, mask and expanded-head contract."""

    def __init__(self, plan, contract, *, mask_contract, device, destinations, dropout_controller, batch_size,
                 functional_site=None):
        if (type(batch_size) is not int or batch_size <= 1
                or not isinstance(plan, DenseEagerAttentionPlan)
                or not isinstance(contract, DenseAttentionExecutionContract)
                or plan.query_heads <= plan.kv_heads or plan.query_heads % plan.kv_heads):
            raise ValueError('batched scalar dropout needs integral grouped geometry')
        self.inner = _BatchScalarDropoutAttention(
            replace(plan, kv_heads=plan.query_heads), contract, mask_contract=mask_contract,
            device=device, destinations=destinations, dropout_controller=dropout_controller, batch_size=batch_size,
            functional_site=functional_site)
        self.plan, self.contract, self.mask_contract = plan, contract, mask_contract
        self.device, self.destinations, self.geometry = self.inner.device, destinations, self.inner.geometry
        self.group = plan.query_heads // plan.kv_heads
        self.group_reduction_calls = 0

    def forward(self, context, q, k, v, *, training=True):
        # Fail before K/V transport if the actual per-example mask is missing.
        if self.inner.batch_attention_context is None:
            raise ValueError('batched grouped dropout needs a compact mask before K/V expansion')
        return super().forward(context, q, k, v, training=training)

    def provenance(self):
        report = super().provenance()
        site=self.inner.functional_site
        shape=self.inner.splitmix_geometry.full_shape if site is None else site.shape
        contract=('grouped_BF16_scalar_additive_splitmix_batch_component' if site is None
                  else 'grouped_BF16_scalar_additive_functional_threefry_batch_component')
        report.update(contract=contract,stochastic_consumer_shape=list(shape),
            public_selection_changed=False, public_admission_UNCHANGED=True, numerical_accepted=False)
        return report
