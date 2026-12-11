"""Actual observed final norm with the unchanged causal head/loss spelling.

Only the norm has a distinct explicit adjoint. Raw affine state is retained for
once-only frozen preparation, or remains actually absent. No CPU gradient replay, dummy
model gamma, vocabulary projection change, or norm-precision acceptance.
"""
from dataclasses import dataclass, field
import math

import torch

from .causal_lm import CausalLMHostEdges, CausalLMDeviceEdges
from .dense_native_layer_norm import build_native_norm, validate_native_norm_state
from .dense_state import DenseNormState
from .dense_projection import DenseDestinations

LINEAR_ONLY_UPLOAD_CONTRACT='typed_norm_public_linear_head_no_unused_transpose_v1'


class _NativeFinalNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, owner, compiled_replay=None):
        shape = tuple(hidden.shape)
        output, saved = owner.forward(hidden.reshape(owner.rows, owner.width))
        # Unlike decoder norms, final norm has no enclosing layer boundary.
        # Retire its output/stats before head autograd; the manual adjoint is
        # the sole consumer of these immutable saved tensors.
        leaves = owner._boundary((output, *saved.tensors))
        ctx.owner, ctx.shape = owner, shape
        ctx.saved = saved.rebind(lambda values: leaves[1:])
        ctx.compiled_replay = compiled_replay
        return leaves[0].reshape(shape)

    @staticmethod
    def backward(ctx, gradient):
        value = gradient.reshape(ctx.owner.rows, ctx.owner.width)
        if ctx.compiled_replay is None:
            result = ctx.owner.backward(ctx.saved, value)
        else:
            result, raw = ctx.owner.backward_edges(ctx.saved, value)
            retire = getattr(ctx.compiled_replay, 'retire_final_norm_adjoint', None)
            if retire is not None:
                result, raw = retire(ctx.owner, result, raw)
            ctx.compiled_replay.accept_final_norm_adjoint(raw)
        ctx.saved = None
        outputs = (result.reshape(ctx.shape), None)
        return outputs if len(ctx.needs_input_grad) == 2 else (*outputs, None)


@dataclass(frozen=True)
class DenseNativeNormHostEdges(CausalLMHostEdges):
    native_caller: object = None

    def to(self, device, *, output_upload_contract=None):
        from .segmented_resident_engine import building_symbolic_streamed_graph, stream_initialized_input

        device = torch.device(device)
        if output_upload_contract not in (None,LINEAR_ONLY_UPLOAD_CONTRACT):
            raise ValueError('unknown typed-norm output upload contract')
        validate_native_norm_state(self._norm_state(), hidden_width=self.native_caller.hidden_width)
        tied = self.embedding_weight.untyped_storage().data_ptr() == self.lm_head_weight.untyped_storage().data_ptr()
        host = [self.embedding_weight]
        roles = ["causal.embedding"]
        if not tied:
            host.append(self.lm_head_weight)
            roles.append("causal.head")
        if output_upload_contract is None:
            host.append(self.lm_head_weight_t)
            roles.append("causal.transposed_head")
        if device.type == 'xla' and not building_symbolic_streamed_graph():
            import torch_xla
            values = torch_xla._XLAC._xla_tensors_from_aten(host, [str(device)] * len(host))
        else:
            values = [stream_initialized_input(role, value, device)
                      for role, value in zip(roles, host, strict=True)]
        return DenseNativeNormDeviceEdges(embedding_weight=values[0], embedding_weight_host=self.embedding_weight,
            final_norm_weight=self.final_norm_weight, lm_head_weight=values[0] if tied else values[1],
            lm_head_weight_t=values[-1] if output_upload_contract is None else None,
            final_norm_epsilon=self.final_norm_epsilon, ignored_index=self.ignored_index,
            final_norm_kind=self.final_norm_kind, final_norm_bias=self.final_norm_bias, native_caller=self.native_caller)

    def _norm_state(self):
        return DenseNormState('final', self.final_norm_kind, self.final_norm_weight,
                              self.final_norm_bias, self.final_norm_epsilon, self.native_caller)


@dataclass(frozen=True)
class DenseNativeNormDeviceEdges(CausalLMDeviceEdges):
    native_caller: object = None
    norm_owners: dict = field(default_factory=dict, compare=False, repr=False)
    compiled_replay_binding: dict = field(default_factory=dict, compare=False, repr=False)
    recorded_module_binding: dict = field(default_factory=dict, compare=False, repr=False)
    raw_affine_binding: dict = field(default_factory=dict, compare=False, repr=False)
    four_norm_binding: dict = field(default_factory=dict, compare=False, repr=False)
    centered_norm_binding: dict = field(default_factory=dict, compare=False, repr=False)
    unscaled_rms_batch_binding: dict = field(default_factory=dict, compare=False, repr=False)

    def bind_original_unscaled_rms_norm(self,norm,*,sequence_buckets):
        """Explicit B1 norm-only OriginalTT contract, with unchanged causal head."""
        from .dense_unscaled_rms_batch import ORIGINAL_PRIMAL_CONTRACT,require_unscaled_rms_caller
        if (self.norm_owners or self.compiled_replay_binding or self.recorded_module_binding
                or self.raw_affine_binding or self.four_norm_binding or self.centered_norm_binding
                or self.unscaled_rms_batch_binding or norm.native_caller is not self.native_caller
                or norm.weight is not self.final_norm_weight or norm.bias is not self.final_norm_bias
                or norm.epsilon!=self.final_norm_epsilon or not isinstance(sequence_buckets,tuple)
                or not sequence_buckets or tuple(sorted(set(sequence_buckets)))!=sequence_buckets
                or any(type(n)is not int or n<=0 or n%32 for n in sequence_buckets)):
            raise ValueError('Original unscaled final norm needs fresh exact source state and B1 buckets')
        require_unscaled_rms_caller(self.native_caller)
        self.unscaled_rms_batch_binding.update(original_norm_contract=ORIGINAL_PRIMAL_CONTRACT,
            sequence_buckets=sequence_buckets)

    def bind_unscaled_rms_batch_profile(self,selection):
        from .dense_unscaled_rms_batch import UnscaledRMSBatchSelection
        if(not isinstance(selection,UnscaledRMSBatchSelection)or self.norm_owners or self.compiled_replay_binding
                or self.recorded_module_binding or self.raw_affine_binding or self.four_norm_binding
                or self.centered_norm_binding or self.unscaled_rms_batch_binding
                or selection.canonical.final_norm.native_caller is not self.native_caller
                or selection.canonical.final_norm.weight is not self.final_norm_weight):
            raise ValueError('Unscaled batch final norm needs its exact source caller and fresh plain-head owner')
        self.unscaled_rms_batch_binding['selection']=selection

    def bind_centered_norm_contract(self, contract, *, sequence_buckets,batch_size=1):
        from .dense_centered_norm_contract import LITERAL_CONTRACT
        from .dense_centered_norm_caller import DenseCenteredNormCaller
        if (contract != LITERAL_CONTRACT or not isinstance(self.native_caller,DenseCenteredNormCaller)
                or self.norm_owners or self.compiled_replay_binding or self.recorded_module_binding
                or self.raw_affine_binding or self.four_norm_binding or self.centered_norm_binding
                or not isinstance(sequence_buckets,tuple) or not sequence_buckets
                or tuple(sorted(set(sequence_buckets))) != sequence_buckets
                or any(type(rows) is not int or rows <= 0 or rows % 32 for rows in sequence_buckets)
                or type(batch_size) is not int or batch_size<=0):
            raise ValueError('literal centered final edge requires one fresh actual tiled contract')
        validate_native_norm_state(DenseNormState('final',self.final_norm_kind,self.final_norm_weight,
            self.final_norm_bias,self.final_norm_epsilon,self.native_caller),hidden_width=self.native_caller.hidden_width)
        self.centered_norm_binding.update(contract=contract,sequence_buckets=sequence_buckets)
        if batch_size!=1:self.centered_norm_binding['batch_size']=batch_size

    def bind_four_norm_profile(self, profile):
        from .dense_four_norm_profile import DenseFourNormCompiledProfile
        if (not isinstance(profile,DenseFourNormCompiledProfile) or self.norm_owners
                or self.compiled_replay_binding or self.recorded_module_binding or self.raw_affine_binding
                or self.four_norm_binding or getattr(self,'centered_norm_binding',{})or getattr(self,'unscaled_rms_batch_binding',{})):
            raise ValueError('four-norm final edge requires a fresh distinct explicit profile')
        norm=profile.canonical.final_norm
        if (norm.native_caller is not self.native_caller or norm.weight is not self.final_norm_weight
                or norm.bias is not self.final_norm_bias or norm.epsilon!=self.final_norm_epsilon):
            raise ValueError('four-norm final edge changed its actual canonical state')
        self.four_norm_binding['profile']=profile

    def bind_raw_affine_norm_profile(self,profile):
        """Norm-only contract; never pretend this is a whole-model replay."""
        from .dense_raw_affine_profile import DenseRawAffineNormProfile
        if (not isinstance(profile,DenseRawAffineNormProfile) or self.norm_owners
                or self.compiled_replay_binding or self.recorded_module_binding or self.raw_affine_binding or self.four_norm_binding
                or getattr(self,'centered_norm_binding',{})or getattr(self,'unscaled_rms_batch_binding',{})):
            raise ValueError('raw affine final norm needs a fresh distinct profile binding')
        norm=profile.canonical.final_norm
        if (norm.native_caller is not self.native_caller or norm.weight is not self.final_norm_weight
                or norm.bias is not self.final_norm_bias or norm.epsilon!=self.final_norm_epsilon):
            raise ValueError('raw affine final edge differs from the actual canonical state')
        self.raw_affine_binding['profile']=profile

    def bind_recorded_module_profile(self, profiles):
        """Explicit module-family final norm; not a compiled branch-replay owner."""
        from .dense_compiled_module_position import CompiledModuleChunkPositionContract
        from .dense_module_causal_domain import _bounded_rms
        if (not profiles or any(not isinstance(p, CompiledModuleChunkPositionContract) for p in profiles)
                or self.compiled_replay_binding or self.norm_owners or self.recorded_module_binding or self.raw_affine_binding or self.four_norm_binding
                or getattr(self,'centered_norm_binding',{})or getattr(self,'unscaled_rms_batch_binding',{})):
            raise ValueError('module final norm requires its fresh explicit complete compiled profile')
        _bounded_rms(self.native_caller)
        self.recorded_module_binding['profiles'] = tuple(profiles)

    def bind_compiled_replay(self, owner):
        """Explicit frozen-head binding; no silent selection of another oracle."""
        from .dense_compiled_replay import DenseCompiledReplay
        if self.recorded_module_binding or self.raw_affine_binding or self.four_norm_binding or getattr(self,'centered_norm_binding',{})or getattr(self,'unscaled_rms_batch_binding',{}):
            raise ValueError('module final norm cannot be reclassified as branch replay')
        if not isinstance(owner, DenseCompiledReplay):
            raise ValueError('causal replay requires its actual typed engine contract')
        previous = self.compiled_replay_binding.get('owner')
        if previous is not None and previous is not owner:
            raise RuntimeError('causal replay cannot replace its optimizer authority')
        if owner.engine.device != self.lm_head_weight.device:
            raise ValueError('causal replay engine/head device mismatch')
        self.compiled_replay_binding['owner'] = owner

    def select_geometry_replay(self, owner):
        """Select a prebuilt geometry view of the SAME optimizer authority.

        This does not permit replacing an independently bound engine/oracle.
        All chains must be idle, with the actual selected layer owners paired
        to their cached replay. No tensor or optimizer bytes are copied.
        """
        from .dense_compiled_replay import DenseCompiledReplay
        previous = self.compiled_replay_binding.get('owner')
        if previous is owner:
            return
        if (not isinstance(owner, DenseCompiledReplay) or previous is None
                or type(previous) is not type(owner) or previous.engine is not owner.engine):
            raise RuntimeError('causal geometry cannot replace its optimizer authority')
        engine = owner.engine
        cache = getattr(engine, '_geometry_replay_owners', {})
        chains = getattr(engine, '_chains', {})
        selected = [key for key, value in cache.items() if value is owner]
        if (len(selected) != 1 or cache.get(next((key for key, value in cache.items() if value is previous), None)) is not previous
                or chains.get(selected[0]) is not engine.chain
                or engine.compiled_replay_owner is not owner
                or engine._pending_shape is not None or engine._pending_gradients is not None
                or any(chain._pending or chain._failed for chain in chains.values())
                or previous.float_top is not None or owner.float_top is not None
                or any(getattr(layer, 'compiled_replay_owner', None) is not owner for layer in engine.chain.layers)
                or any(chain.packed.trainable_pages is not engine.packed.trainable_pages
                       or chain.packed.gradient_plan is not engine.packed.gradient_plan
                       for chain in chains.values())
                or engine.device != self.lm_head_weight.device):
            raise RuntimeError('causal geometry selection requires idle shared physical optimizer ownership')
        self.compiled_replay_binding['owner'] = owner

    def _build_raw_affine_final_norm(self, *, rows, destinations):
        profile = self.raw_affine_binding["profile"]
        return profile.build(profile.canonical.final_norm, rows=rows, device=destinations.device,
                             destinations=destinations, prefix="final_raw_compiled_affine")

    def _build_four_norm_final_norm(self, *, rows, destinations):
        profile = self.four_norm_binding["profile"]
        return profile.build_norm(profile.canonical.final_norm, rows=rows, device=destinations.device,
                                  destinations=destinations, prefix="final_native_norm")

    def prepare_symbolic_final_norm(self, *, batch_size, sequence_length):
        from .segmented_resident_engine import building_symbolic_streamed_graph

        four_norm = self.four_norm_binding.get("profile")
        if four_norm is not None:
            profile = four_norm
            buckets = profile.sequence_buckets
            build = self._build_four_norm_final_norm
        else:
            profile = self.raw_affine_binding.get("profile")
            if profile is None or not profile.prepared_forward_affines:
                return
            buckets = profile.physical_sequence_buckets
            build = self._build_raw_affine_final_norm
        if (not building_symbolic_streamed_graph() or self.lm_head_weight.device.type != "xla"
                or profile.batch_size != batch_size
                or sequence_length not in buckets):
            raise ValueError("Final norm preparation needs its selected symbolic geometry")
        rows = batch_size * sequence_length
        if rows not in self.norm_owners:
            # Give the original immutable operands an initialization owner
            # before any update captures them.
            destinations = DenseDestinations(self.lm_head_weight.device, namespace=(1 << 46) + rows)
            self.norm_owners[rows] = build(rows=rows, destinations=destinations)

    def final_norm(self, hidden_states):
        if (hidden_states.ndim < 2 or hidden_states.shape[-1] != self.native_caller.hidden_width
                or hidden_states.dtype != torch.bfloat16 or hidden_states.device != self.lm_head_weight.device):
            raise ValueError('actual final norm hidden geometry/dtype/device changed')
        rows = math.prod(hidden_states.shape[:-1])
        caller_batch_size = 1
        if (self.compiled_replay_binding
                and self.compiled_replay_binding['owner'].norm_execution_contract in (
                    'recorded_caller_checkpoints', 'recorded_compiled_nonaffine')):
            caller_batch_size = self.compiled_replay_binding['owner'].engine.chain.packed.shape.batch_size
            if caller_batch_size != 1 and (hidden_states.ndim != 3 or hidden_states.shape[0] != caller_batch_size):
                raise ValueError('compiled literal final norm requires its actual batch/sequence shape')
        if self.centered_norm_binding:
            batch=self.centered_norm_binding.get('batch_size',1)
            if batch!=1:
                if hidden_states.ndim!=3 or hidden_states.shape[0]!=batch:
                    raise ValueError('literal centered final edge changed its actual batch/sequence shape')
                caller_batch_size=batch
            if rows//batch not in self.centered_norm_binding['sequence_buckets']:
                raise ValueError('literal centered final edge changed its admitted physical bucket')
        original_unscaled=getattr(self,'unscaled_rms_batch_binding',{}).get('original_norm_contract')
        if original_unscaled is not None:
            if (hidden_states.ndim!=3 or hidden_states.shape[0]!=1
                    or hidden_states.shape[1]not in self.unscaled_rms_batch_binding['sequence_buckets']):
                raise ValueError('Original unscaled final norm lost its admitted B1/S/H source caller')
        unscaled=getattr(self,'unscaled_rms_batch_binding',{}).get('selection')
        if unscaled is not None:
            if hidden_states.ndim!=3 or hidden_states.shape[0]!=unscaled.batch_size:
                raise ValueError('Unscaled batch final norm lost its actual B/S/H caller')
            unscaled.validate(unscaled.canonical,int(hidden_states.shape[1]),batch_size=int(hidden_states.shape[0]))
            caller_batch_size=unscaled.batch_size
        if rows not in self.norm_owners:
            # Per-physical-row owner: one output edge, bucket-private norm
            # destinations/identity operands. No model-name or home-path key.
            destinations = DenseDestinations(hidden_states.device, namespace=(1 << 46) + rows)
            norm = DenseNormState('final', self.final_norm_kind, self.final_norm_weight,
                                 self.final_norm_bias, self.final_norm_epsilon, self.native_caller)
            options = ({'execution_contract': self.compiled_replay_binding['owner'].norm_execution_contract}
                if self.compiled_replay_binding else
                {'execution_contract': self.centered_norm_binding['contract']} if self.centered_norm_binding else
                {'execution_contract': 'recorded_caller_checkpoints'} if self.recorded_module_binding else
                {'execution_contract': original_unscaled} if original_unscaled is not None else {})
            if caller_batch_size != 1:
                options['caller_batch_size'] = caller_batch_size
            if unscaled is not None:
                from .dense_unscaled_rms_batch import DenseBatchedUnscaledRMSNorm
                self.norm_owners[rows]=DenseBatchedUnscaledRMSNorm(self.native_caller,self.final_norm_weight,
                    rows=rows,batch_size=unscaled.batch_size,sequence_length=rows//unscaled.batch_size,
                    device=hidden_states.device,destinations=destinations,prefix='final_unscaled_batch_rms')
            elif self.four_norm_binding:
                self.norm_owners[rows] = self._build_four_norm_final_norm(rows=rows, destinations=destinations)
            elif self.raw_affine_binding:
                self.norm_owners[rows] = self._build_raw_affine_final_norm(rows=rows, destinations=destinations)
            else:
                self.norm_owners[rows] = build_native_norm(norm, rows=rows,
                    device=hidden_states.device, destinations=destinations, prefix='final_native_norm', **options)
        if self.four_norm_binding:
            return _NativeFinalNormFunction.apply(hidden_states,self.norm_owners[rows],self.four_norm_binding['profile'])
        if self.compiled_replay_binding:
            from .dense_literal_norm import DenseLiteralNorm
            from .dense_compiled_nonaffine_norm import DenseCompiledNonAffineNorm
            owner = self.norm_owners[rows]
            if not isinstance(owner, (DenseLiteralNorm, DenseCompiledNonAffineNorm)) or owner.adjoint_boundary != 'consumer':
                raise ValueError('compiled final norm requires its literal consumer-boundary owner')
            return _NativeFinalNormFunction.apply(hidden_states, owner, self.compiled_replay_binding['owner'])
        return _NativeFinalNormFunction.apply(hidden_states, self.norm_owners[rows])

    def allocate_native_workspace(self, *args, **kwargs):
        raise NotImplementedError('actual non-affine final norm has no qualified bounded-logit/replay owner')

    native_bounded_loss_and_top_gradient = allocate_native_workspace
    streamed_loss_and_top_gradient = allocate_native_workspace

    def loss_and_top_gradient(self, *args, backward_hidden=None, compiled_backward_math=False, **kwargs):
        if self.compiled_replay_binding:
            if backward_hidden is None or not compiled_backward_math:
                raise ValueError('compiled causal replay requires the paired backward hidden contract')
            owner = self.compiled_replay_binding['owner']
            owner.require_head_replay(backward_hidden)
            result = CausalLMDeviceEdges.loss_and_top_gradient(self, *args,
                backward_hidden=backward_hidden, compiled_backward_math=False, **kwargs)
            owner.require_final_norm_adjoint()
            return result
        if backward_hidden is not None or compiled_backward_math:
            raise NotImplementedError('actual non-affine final norm does not own compiled head replay')
        return super().loss_and_top_gradient(*args, **kwargs)
