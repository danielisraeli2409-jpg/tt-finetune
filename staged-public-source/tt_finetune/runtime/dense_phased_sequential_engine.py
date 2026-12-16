"""Typed phased decoder + existing packed clipping/AdamW + local causal head.

No decoder autograd, host masks, captured evolving values or second optimizer.
The input dropout product deliberately stays lazy until its real caller root.
Construction is not whole-model accuracy, public admission or lifecycle proof.
"""
import torch

from .dense_buckets import dense_bucket_view
from .dense_phased_dropout import PhasedDropoutController
from .dense_phased_sequential_factory import build_phased_sequential_chain
from .dense_phased_sequential_plan import PhasedSequentialExecutionPlan
from .dense_projection import DenseDestinations
from .dense_promoted_engine import PromotedTrainingEngine, PromotedCausalDeviceEdges, _InputLifetime
from .resident_engine import PackedUpdateEngine


class PhasedSequentialTrainingEngine(PromotedTrainingEngine):
    def __init__(self, packed, profile, *, descriptor_bundle, device, initial_sequence,
                 max_seq_length, dropout_seed, chain_type=None):
        if (torch.device(device).type != 'xla' or not isinstance(profile, PhasedSequentialExecutionPlan)
                or packed.canonical is not profile.canonical or chain_type is not None
                or type(dropout_seed) is not int):
            raise ValueError('phased engine requires its actual XLA packed typed plan; no CPU fallback')
        self.device, self.packed, self.profile = torch.device(device), packed, profile
        self.sequence_buckets = tuple(sorted(profile.input_plans))
        if (packed.shape.batch_size != profile.batch_size
                or packed.shape.sequence_length != initial_sequence or initial_sequence not in self.sequence_buckets
                or type(max_seq_length) is not int or max(self.sequence_buckets) > max_seq_length):
            raise ValueError('phased physical bucket differs from actual admitted packed/data geometry')
        self.max_seq_length = max_seq_length
        self._active, self._failed, self._materialized = None, False, False
        self._pending_shape = self._pending_gradients = None
        self.compiled_backward_recompute = False
        self._streamed_compiled_replay_owner = None
        # Controller is bucket-private because logical RNG transport geometry
        # differs; the scalar microstep is one shared optimizer generation.
        self._controllers = {s: PhasedDropoutController(profile.phased_plans[s], model_seed=dropout_seed)
            for s in self.sequence_buckets}
        self.dropout_controller = self._controllers[initial_sequence]
        self.update_engine = PackedUpdateEngine(packed, descriptor_bundle=descriptor_bundle, device=device,
            grouped_norms=False, compiled_norm_math=True, bf16_rounding_contract=True,
            gradient_layout=packed.gradient_plan)
        self.materialize_device_state()
        from .segmented_resident_engine import stream_initialized_input

        canonical = packed.canonical
        self.head, self.final_weight, self.final_bias = self._boundary((
            stream_initialized_input('causal.head', canonical.lm_head_weight, device),
            stream_initialized_input('causal.final_norm.weight', canonical.final_norm.weight, device),
            stream_initialized_input('causal.final_norm.bias', canonical.final_norm.bias, device)))
        chain = build_phased_sequential_chain(packed, profile, self.dropout_controller,
            device=device, boundary=self._boundary)
        self.chain = self._initial_chain = chain
        self._chains = {initial_sequence: chain}
        # Phased keys are consumed directly. There are no staged masks.
        self._stagers = {}
        self._input_edges, self._input_dropout = {}, {}
        self.edges = PromotedCausalDeviceEdges(self)
        # Account for the fixed wide loss's live word planes using the
        # selected completed-layer cache policy at both existing joins.
        from .module_cache_storage import COMPLETED, selected_module_cache_storage

        chain.retire_completed_layer_destinations = (
            self.edges._bounded_fp32_loss is not None
            and selected_module_cache_storage() == COMPLETED
            and all(block.attention is not None for block in chain.layers)
        )

    def select_sequence_bucket(self, sequence):
        self.validate_geometry_boundary()
        if type(sequence) is not int or sequence not in self.sequence_buckets:
            raise ValueError('phased bucket was not explicitly admitted at actual physical geometry')
        step = self.dropout_controller.microstep
        controller = self._controllers[sequence]
        if getattr(self, '_gradient_window', None) is not None and controller is not self.dropout_controller:
            raise RuntimeError('Phased accumulation requires one shared dropout clock per window')
        controller.set_microstep(step)
        if sequence not in self._chains:
            self._chains[sequence] = build_phased_sequential_chain(
                dense_bucket_view(self.packed, sequence_length=sequence), self.profile, controller,
                device=self.device, boundary=self._boundary, namespace=self.sequence_buckets.index(sequence)+1,
                shared_frozen_from=self._initial_chain)
        self.chain, self.dropout_controller = self._chains[sequence], controller

    @torch.no_grad()
    def prepare_initial_hidden(self, input_ids, *, training=True):
        if type(training) is not bool or not training:
            raise NotImplementedError('phased evaluation precision is distinct and not admitted by this training contract')
        if (input_ids.device.type != 'cpu' or input_ids.dtype != torch.long
                or input_ids.ndim != 2 or input_ids.shape[0] != self.profile.batch_size):
            raise ValueError('phased input requires CPU int64 token IDs at the observed batch geometry')
        sequence = int(input_ids.shape[1])
        self.select_sequence_bucket(sequence)
        try:
            if sequence not in self._input_edges:
                self._input_edges[sequence] = self.profile.frozen_input_plan(sequence).to(self.device,
                    numerical_contract=self.profile.input_numerical_contract)
                destinations = DenseDestinations(self.device, namespace=266000000000+sequence)
                site = self.profile.phased_plans[sequence].sites[0]
                self._input_dropout[sequence] = self.dropout_controller.owner(site, device=self.device,
                    destinations=destinations)
            frame = self.dropout_controller.frame(training=True)
            source = self._input_edges[sequence].embed(input_ids)
            # Retire the frozen embedding/position expression, NOT the actual
            # functional dropout product that the first norm must consume.
            source, = self._boundary((source,))
            hidden = self._input_dropout[sequence].apply(source, frame)
            if (hidden.shape != self.profile.phased_plans[sequence].sites[0].shape
                    or hidden.dtype != torch.bfloat16 or hidden.requires_grad):
                raise RuntimeError('phased input lost its frozen BF16 caller precision')
            self._active = _InputLifetime(sequence, True, frame, {}, hidden=hidden)
            return hidden
        except Exception:
            self._failed = True
            raise

    def forward_hidden(self, hidden):
        active = self._require_active(hidden, training=True)
        try:
            rows = self.packed.trainable_pages.shape[0]
            output = self.chain.forward_hidden(hidden, self.optimizer_state[:rows], active.frame)
            self._pending_shape = tuple(hidden.shape)
            active.final_hidden = output
            return output
        except Exception:
            self._failed = True
            raise

    def backward_raw(self, initial_hidden, top_gradient):
        active = self._active
        if (self._failed or active is None or initial_hidden is not active.hidden or not active.loss_done
                or not active.training or self.dropout_controller.microstep != active.frame.microstep
                or self._pending_shape != tuple(initial_hidden.shape) or self._pending_gradients is not None
                or top_gradient.shape != initial_hidden.shape or top_gradient.dtype != torch.float32
                or top_gradient.device != self.device):
            raise RuntimeError('phased backward requires its exact saved input/loss/generation once')
        try:
            gradients, dx = self.chain.backward_raw(top_gradient)
            if dx is not None:
                raise RuntimeError('phased frozen initial input must not fabricate an upstream adjoint')
            self._pending_shape, self._pending_gradients = None, gradients
            return gradients, None
        except Exception:
            self._failed = True
            raise

    def forward_inference(self, hidden):
        raise NotImplementedError('phased evaluation requires a separately admitted precision contract')

    def provenance(self):
        result = super().provenance()
        result.update(typed_chain=self.chain.provenance(),
            host_stochastic_work='scalar seed metadata only; native logical ThreeFry masks',
            initial_input_product='lazy_BF16_functional_consumer_no_added_product_fence',
            public_admission_is_explicit_semantic_candidate_NOT_acceptance=True,
            model_accuracy_or_lifecycle_NOT_accepted=True)
        return result
