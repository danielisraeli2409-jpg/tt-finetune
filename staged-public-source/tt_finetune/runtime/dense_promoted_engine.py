"""Public-phase adapter for the distinct FP32 stochastic native profile.

One packed AdamW authority, actual physical buckets, shared frozen weights and
owned input generations. Only the final norm/head/CE uses local autograd; the
decoder forward/backward is the manual native chain. No fallback or reference
frame dependency. Construction does not imply numerical/lifecycle acceptance.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .dense_buckets import dense_bucket_view
from .dense_promoted_chain import PromotedLayerChain
from .dense_promoted_dropout import OrdinalFP32DropoutController
from .dense_promoted_stochastic_inputs import StochasticInputStager
from .resident_engine import PackedUpdateEngine
from .streamed_training_engine import StreamedTrainingEngine


@dataclass
class _InputLifetime:
    sequence: int
    training: bool
    frame: object
    values: dict
    hidden: object = None
    final_hidden: object = None
    loss_done: bool = False
    probability_frame: object = None


@dataclass(frozen=True)
class _AccumulationLifetime:
    controller: object
    initial_microstep: int


class PromotedTrainingEngine(StreamedTrainingEngine):
    execution_family = 'dense_streamed_resident_experimental'

    def __init__(self, packed, profile, *, descriptor_bundle, device, initial_sequence,
                 max_seq_length, dropout_seed, chain_type=None, module_host=None):
        if torch.device(device).type != 'xla' or packed.canonical is not profile.canonical:
            raise ValueError('promoted native engine needs XLA and its actual canonical profile')
        self.device, self.packed, self.profile = torch.device(device), packed, profile
        if getattr(profile,'joint_projection_callers',None)is not None:self.activation_dtype=torch.float32
        self._chain_type = PromotedLayerChain if chain_type is None else chain_type
        if not isinstance(self._chain_type, type) or not issubclass(self._chain_type, PromotedLayerChain):
            raise ValueError('promoted engine needs an explicit typed native chain owner')
        self.sequence_buckets = tuple(sorted(profile.input_plans))
        if packed.shape.sequence_length != initial_sequence or initial_sequence not in self.sequence_buckets:
            raise ValueError('promoted initial bucket differs from actual packed/data geometry')
        if max(self.sequence_buckets) > max_seq_length:
            raise ValueError('promoted physical bucket exceeds the configured context ceiling')
        self.max_seq_length = max_seq_length
        self._active = None
        self._failed = False
        self._pending_shape = self._pending_gradients = None
        self._materialized = False
        self.compiled_backward_recompute = False
        self._streamed_compiled_replay_owner = None
        self.dropout_controller = OrdinalFP32DropoutController(profile.sites_by_sequence, seed=dropout_seed)
        self.update_engine = PackedUpdateEngine(packed, descriptor_bundle=descriptor_bundle, device=device,
            grouped_norms=False, compiled_norm_math=True, bf16_rounding_contract=True,
            gradient_layout=packed.gradient_plan)
        self.materialize_device_state()
        canonical = packed.canonical
        self.global_edges=(None if module_host is None else module_host.to(device,packed=packed,
            dropout_controller=self.dropout_controller))
        if self.global_edges is None:
            from .segmented_resident_engine import stream_initialized_input

            self.head, self.final_weight, self.final_bias = self.canonicalize_device_tensors(
                stream_initialized_input('causal.lm_head.weight', canonical.lm_head_weight, device),
                stream_initialized_input('causal.final_norm.weight', canonical.final_norm.weight, device),
                stream_initialized_input('causal.final_norm.bias', canonical.final_norm.bias, device))
        chain = self._chain_type(packed, profile, device=device, boundary=self._boundary,
            **(dict(global_edges=self.global_edges)if self.global_edges is not None else{}))
        self.chain, self._initial_chain = chain, chain
        self._chains = {initial_sequence: chain}
        self._stagers = {}
        self.edges = PromotedCausalDeviceEdges(self)if self.global_edges is None else self.global_edges
        if self.global_edges is not None:self.global_edges.bind_engine(self)

    def _boundary(self, values):
        values=tuple(values)
        if any(isinstance(value,tuple)for value in values):
            from .dense_mixed_packed_state import tensor_tree_boundary
            return tensor_tree_boundary(values,self._boundary)
        from .segmented_resident_engine import _device_data_leaves
        return _device_data_leaves(values, allow_materialized_aliases=True)

    def canonicalize_device_tensors(self, *values):
        return self._boundary(values)

    @property
    def synchronize_phase_outputs_only(self):
        # The input-lease scheduler closes every original/replayed layer and
        # the packed-gradient result with actual device-data leaves. A global
        # live-tensor sync also submits historical DPS/cache wrappers, outside
        # that completed schedule. Keep legacy owners' synchronization intact.
        return getattr(self.chain, 'forward_input_lifetime', None) is not None

    @property
    def optimizer_state(self):
        return self.update_engine.optimizer_state

    @optimizer_state.setter
    def optimizer_state(self, value):
        if self._active is not None or self._failed:
            raise RuntimeError('cannot replace promoted optimizer authority during an active/unhealthy lifetime')
        StreamedTrainingEngine.optimizer_state.fset(self, value)

    @property
    def selected_sequence_bucket(self):
        return self.chain.packed.shape.sequence_length

    @property
    def selected_batch_size(self):
        return self.chain.packed.shape.batch_size

    @property
    def constructed_sequence_buckets(self):
        return tuple(sorted(self._chains))

    def select_sequence_bucket(self, sequence):
        if self._failed or self._active is not None or self._pending_shape is not None or self._pending_gradients is not None:
            raise RuntimeError('cannot switch promoted bucket during an active/unhealthy training lifetime')
        if type(sequence) is not int or sequence not in self.sequence_buckets:
            raise ValueError('promoted physical bucket was not admitted/observed')
        edges=getattr(self,'global_edges',None)
        if edges is not None:edges.require_bucket_switch(sequence)
        if sequence not in self._chains:
            self._chains[sequence] = self._chain_type(dense_bucket_view(self.packed, sequence_length=sequence),
                self.profile, device=self.device, boundary=self._boundary,
                namespace=self.sequence_buckets.index(sequence)+1, shared_frozen_from=self._initial_chain,
                **(dict(global_edges=edges)if edges is not None else{}))
        self.chain = self._chains[sequence]

    def select_geometry(self,batch_size,sequence):
        if type(batch_size)is not int or batch_size!=self.packed.shape.batch_size:
            raise ValueError('Promoted module inputs require their actual observed physical batch owner')
        return self.select_sequence_bucket(sequence)

    @torch.no_grad()
    def prepare_initial_hidden(self, input_ids, *, training=True):
        self.validate_input_mode(training=training)
        if (input_ids.device.type != 'cpu' or input_ids.dtype != torch.long or input_ids.ndim != 2
                or input_ids.shape[0] != 1 or type(training) is not bool):
            raise ValueError('promoted input requires actual CPU int64 B1 tokens and explicit training mode')
        sequence = int(input_ids.shape[1])
        self.select_sequence_bucket(sequence)
        try:
            if sequence not in self._stagers:
                self._stagers[sequence] = StochasticInputStager(self.profile.sites_by_sequence[sequence], device=self.device,
                    stage=lambda values:self._boundary(tuple(v.to(self.device) for v in values)))
            frame = self.dropout_controller.frame(training=training)
            stager = self._stagers[sequence]
            values = stager.consume(stager.prepare_generated(self.dropout_controller.host_inputs(sequence, training=training)))
            self._active = _InputLifetime(sequence, training, frame, values)
            plan = self.profile.input_plans[sequence]
            def inputs(node):
                if node[0] == 'lookup':
                    _path, weight, fixed = plan.lookups[node[1]]
                    index = input_ids if fixed is None else fixed
                    return self._boundary((F.embedding(index, weight).to(self.device),))[0]
                if node[0] == 'add': return self._boundary((inputs(node[1]) + inputs(node[2]),))[0]
                if node[0] == 'reshape': return inputs(node[1]).reshape(node[2])
                raise ValueError('unrepresented promoted frozen input expression')
            site, = [row for row in self.profile.sites_by_sequence[sequence] if row['role'] == 'input']
            hidden, = self._boundary((inputs(plan.tree[2]).float() * values[site['path']],))
            self._active.hidden = hidden
            return hidden
        except Exception:
            self._failed = True
            raise

    def current_parameter_pages(self):
        if getattr(self.packed,'abi_version',None)=='plural_typed_matrix_parameters_v1':
            return self.packed.parameter_pages(self.optimizer_state)
        return self.optimizer_state[:self.packed.trainable_pages.shape[0]]

    def _require_active(self, hidden, *, training):
        active = self._active
        if (self._failed or active is None or active.training is not training or hidden is not active.hidden
                or self._pending_shape is not None or self._pending_gradients is not None
                or self.dropout_controller.microstep != active.frame.microstep
                or active.probability_frame is not None and (
                    active.probability_frame.microstep!=active.frame.microstep
                    or active.probability_frame.training is not active.training)):
            raise RuntimeError('promoted decoder requires its exact healthy input generation/lifetime')
        return active

    def forward_hidden(self, hidden):
        active = self._require_active(hidden, training=True)
        try:
            arguments=(dict(stochastic_frame=active.frame)
                if getattr(self.profile,'joint_projection_callers',None) is not None else {})
            if active.probability_frame is not None:
                arguments['probability_frame']=active.probability_frame
            result = self.chain.forward_hidden(hidden,self.current_parameter_pages(),active.values,**arguments)
            self._pending_shape = tuple(hidden.shape)
            active.final_hidden = result
            return result
        except Exception:
            self._failed = True
            raise

    def forward_inference(self, hidden):
        active = self._require_active(hidden, training=False)
        try:
            result = self.chain.forward_hidden(hidden, self.current_parameter_pages(), active.values, save_backward=False,**(dict(stochastic_frame=active.frame)if getattr(self.profile,'joint_projection_callers',None)is not None else{}))
            self._active = None
            return result
        except Exception:
            self._failed = True
            raise

    def backward_raw(self, initial_hidden, top_gradient):
        if (self._failed or self._active is None or initial_hidden is not self._active.hidden
                or not self._active.loss_done
                or self.dropout_controller.microstep != self._active.frame.microstep):
            raise RuntimeError('promoted backward requires its actual saved input lifetime')
        try:
            return super().backward_raw(initial_hidden, top_gradient)
        except Exception:
            self._failed = True
            raise

    def validate_input_mode(self, *, training):
        if not training and getattr(self, '_gradient_window', None) is not None:
            raise RuntimeError('finish the complete gradient window before promoted evaluation')

    def _validate_idle_consumers(self):
        for chain in self._chains.values():
            if (getattr(chain,'_failed',False) or getattr(chain,'_pending',False)
                    or getattr(chain,'pending',False)):
                raise RuntimeError('promoted accumulation still has a live/unhealthy chain')
            lifetime=getattr(chain,'forward_input_lifetime',None)
            if lifetime is not None:lifetime.validate_idle()
            for block in getattr(chain,'layers',()):
                owners=[block,*getattr(block,'projections',{}).values()]
                attention=getattr(block,'attention',None)
                if attention is not None:owners.append(attention)
                if any(getattr(owner,'pending',None)is not None or getattr(owner,'failed',False)
                       or getattr(owner,'_failed',False)for owner in owners):
                    raise RuntimeError('promoted accumulation still has live/unhealthy consumers')
        if any(stager.pending is not None for stager in self._stagers.values()):
            raise RuntimeError('promoted accumulation has unconsumed stochastic inputs')

    def validate_accumulation_window(self):
        self.validate_checkpoint_boundary()
        self._validate_idle_consumers()
        return _AccumulationLifetime(self.dropout_controller,self.dropout_controller.microstep)

    def _require_accumulation_clock(self,window,*,retiring):
        window.require_owner()
        lifetime=window.microbatch_lifetime
        if (not isinstance(lifetime,_AccumulationLifetime)or lifetime.controller is not self.dropout_controller
                or self.dropout_controller.microstep != lifetime.initial_microstep+window.completed-int(retiring)):
            raise RuntimeError('promoted gradient window lost its actual stochastic microstep')

    def retire_accumulation_microbatch(self,gradients,window):
        self._require_accumulation_clock(window,retiring=True)
        active=self._active
        if (self._failed or active is None or not active.training or not active.loss_done
                or active.frame.microstep!=self.dropout_controller.microstep):
            raise RuntimeError('promoted accumulation requires its completed actual input frame')
        self._validate_idle_consumers()
        # PackedGradientWindow canonicalized its owning accumulator before
        # reaching this hook. Keep the existing raw-identity and state guards.
        super().retire_accumulation_microbatch(gradients,window)
        self._active=None
        self.dropout_controller.set_microstep(active.frame.microstep+1)

    def clip_adamw(self, gradients, scalars):
        window=getattr(self,'_gradient_window',None)
        if window is not None:
            self._require_accumulation_clock(window,retiring=False)
            if (self._failed or self._active is not None or not window.bound
                    or window.completed!=window.microbatches or gradients is not window.arena):
                raise RuntimeError('promoted update requires every accumulated frame to retire')
            self._validate_idle_consumers()
            try:return super().clip_adamw(gradients,scalars)
            except Exception:
                self._failed=True
                raise
        if (self._failed or self._active is None or not self._active.training
                or self.dropout_controller.microstep != self._active.frame.microstep):
            raise RuntimeError('promoted update requires its healthy native training generation')
        try:
            state = super().clip_adamw(gradients, scalars)
            next_step = self._active.frame.microstep + 1
            self._active = None
            self.dropout_controller.set_microstep(next_step)
            return state
        except Exception:
            self._failed = True
            raise

    def provenance(self):
        from .promoted_projection_storage import chain_projection_destination_census
        plural=self.packed.abi_version=='plural_typed_matrix_parameters_v1'
        if plural:
            self.packed.validate_lanes(self.optimizer_state,planes=3)
            state_dtype=tuple(str(value.dtype)for value in self.optimizer_state)
            state_precision='SOURCE_TYPED_PLURAL'
        else:
            state_dtype=self.optimizer_state.dtype
            if state_dtype not in(torch.bfloat16,torch.float32):
                raise ValueError('promoted optimizer provenance requires its actual BF16 or FP32 state authority')
            state_precision='BF16'if state_dtype==torch.bfloat16 else'FP32'
        lifetimes={str(sequence):chain.forward_input_lifetime.provenance()
            for sequence,chain in self._chains.items() if getattr(chain,'forward_input_lifetime',None) is not None}
        return dict(**self.profile.provenance(), actual_native_owner_ids=sorted({identifier
            for chain in self._chains.values() for identifier in chain.owner_ids}),
            dropout=self.dropout_controller.provenance(),
            constructed_physical_buckets=list(self.constructed_sequence_buckets),
            projection_destination_census=chain_projection_destination_census(self._chains),
            optimizer_authority='one_packed_'+state_precision+'_p_m_v',
            optimizer_state_dtype=str(state_dtype),decoder_autograd=False,
            owner_ids_NOT_emitted_execution_proof=True,
            **({'forward_input_checkpoint_storage':lifetimes} if lifetimes else {}))

    def native_execution_provenance(self):
        return self.provenance()

    def validate_checkpoint_boundary(self):
        if getattr(self, '_gradient_window', None) is not None:
            raise RuntimeError('promoted checkpoint/export requires a complete healthy update boundary')
        self.validate_geometry_boundary()

    def validate_geometry_boundary(self):
        window = getattr(self, '_gradient_window', None)
        if window is not None:
            window.require_next_microbatch(self)
            self._require_accumulation_clock(window, retiring=False)
            self._validate_idle_consumers()
        if (self._failed or self._active is not None or self._pending_shape is not None
                or self._pending_gradients is not None):
            raise RuntimeError('promoted checkpoint/export requires a complete healthy update boundary')
        edges=getattr(self,'global_edges',None)
        if edges is not None and(edges.pending or edges.validation_pending or edges._failed):
            raise RuntimeError('Promoted module checkpoint requires completed healthy endpoint owners')
        for chain in self._chains.values():
            lifetime=getattr(chain,'forward_input_lifetime',None)
            if lifetime is not None:lifetime.validate_idle()


class PromotedCausalDeviceEdges:
    requires_training_lifetime = True
    ignored_index = -100

    def __init__(self, engine):
        self.engine = engine
        from .streamed_compile_policy import HOST_CONSTANT_BUDGET_BYTES

        # The original causal-slice VJP broadcasts an all-true mask over
        # compact vocabulary rows. Use the original runtime-scalar version
        # only for buckets exceeding the existing FP32 constant budget.
        batch = engine.packed.shape.batch_size
        self._runtime_mask_sequences = frozenset(
            sequence for sequence in engine.sequence_buckets
            if 4 * batch * (sequence - 1) * self.vocabulary_size >= HOST_CONSTANT_BUDGET_BYTES
        )
        self._runtime_mask_truth = None
        self._bounded_fp32_loss = None
        if self._runtime_mask_sequences:
            from .promoted_fp32_nll import prepare_source_loss

            self._bounded_fp32_loss = prepare_source_loss(
                engine, self._runtime_mask_sequences, self.vocabulary_size, self.ignored_index)
        if getattr(engine.profile,'promoted_layer_bindings',None) is not None:
            from .dense_promoted_loss_memory import PromotedTiledNLLWorkspace

            selected=any(bucket['causal_loss_workspace']['contract']==PromotedTiledNLLWorkspace.CONTRACT
                         for bucket in engine.profile.memory.get('per_bucket',{}).values())
            if selected!=(self._bounded_fp32_loss is not None):
                raise RuntimeError('promoted causal loss must match the selected physical workspace')
        if self._runtime_mask_sequences and self._bounded_fp32_loss is None:
            from torch_xla.core import xla_model as xm
            from .segmented_resident_engine import stream_initialized_input

            cpu_state = torch.get_rng_state()
            device = str(engine.device)
            device_state = xm.get_rng_state(device)
            identity = stream_initialized_input('causal.mask_truth',torch.tensor(True,dtype=torch.bool),engine.device)
            truth,=engine.canonicalize_device_tensors(identity)
            if (truth.shape != torch.Size([]) or truth.dtype != torch.bool or truth.device != engine.device
                    or truth.requires_grad or not torch.equal(torch.get_rng_state(), cpu_state)
                    or xm.get_rng_state(device) != device_state):
                raise RuntimeError('Promoted causal mask initialization changed its device or RNG contract')
            self._runtime_mask_truth = truth

    @property
    def vocabulary_size(self): return self.engine.head.shape[0]

    @property
    def lm_head_weight(self): return self.engine.head

    def prepare_initial_hidden(self, input_ids, *, training=True):
        return self.engine.prepare_initial_hidden(input_ids, training=training)

    def embed(self, input_ids, *, training=True):
        return self.prepare_initial_hidden(input_ids, training=training)

    def final_norm(self, hidden):
        if getattr(self.engine.profile,'promoted_layer_bindings',None) is not None:
            return F.layer_norm(hidden,(hidden.shape[-1],),self.engine.final_weight,self.engine.final_bias,
                self.engine.packed.canonical.final_norm.epsilon)
        centered = hidden - hidden.mean(-1, keepdim=True)
        root = ((centered * centered).mean(-1, keepdim=True) + self.engine.packed.canonical.final_norm.epsilon).rsqrt()
        return (centered * root) * self.engine.final_weight.float() + self.engine.final_bias.float()

    def project_logits(self, hidden):
        return F.linear(self.final_norm(hidden), self.engine.head)

    def loss_and_top_gradient(self, final_hidden, labels, *, loss_contract='public_logits',
                              backward_hidden=None, compiled_backward_math=False, loss_divisor=1):
        from .loss_backward import loss_for_backward, loss_divisor_options
        if (loss_contract != 'public_logits' or backward_hidden is not None or compiled_backward_math
                or final_hidden.dtype != torch.float32 or labels.shape != final_hidden.shape[:-1]
                or labels.device != final_hidden.device or final_hidden.device != self.engine.device):
            raise ValueError('promoted local causal edge needs its actual FP32 hidden/full labels and public loss contract')
        active = self.engine._active
        if (self.engine._failed or active is None or active.final_hidden is not final_hidden
                or active.loss_done or not active.training
                or self.engine.dropout_controller.microstep != active.frame.microstep):
            raise RuntimeError('promoted local loss requires this generation\'s actual decoder output exactly once')
        leaf = final_hidden.detach().requires_grad_(True)
        raw_logits = self.project_logits(leaf)
        logits, = self.engine.canonicalize_device_tensors(raw_logits)
        logits = logits.detach().requires_grad_(True)
        if self._bounded_fp32_loss is not None:
            if loss_divisor != 1:
                raise ValueError('Bounded promoted loss requires the source unit adjoint')
            loss, dlogits = self._bounded_fp32_loss.loss_and_causal_gradient(logits.detach(), labels)
        else:
            if logits.shape[1] in self._runtime_mask_sequences:
                from .promoted_causal_mask import causal_slice

                shifted_logits = causal_slice(logits, self._runtime_mask_truth)
            else:
                shifted_logits = logits[:, :-1, :]
            loss = F.cross_entropy(shifted_logits.contiguous().reshape(-1, self.vocabulary_size),
                labels[:, 1:].contiguous().reshape(-1), ignore_index=self.ignored_index)
            dlogits, = torch.autograd.grad(loss_for_backward(loss, loss_divisor), logits)
        top, = torch.autograd.grad(raw_logits, leaf, grad_outputs=dlogits)
        if self._bounded_fp32_loss is None:
            result = self.engine.canonicalize_device_tensors(loss, top)
        else:
            # Keep the original raw gradient writer and head VJP in one
            # graph so the full vocabulary gradient can stay tiled.
            completed = self.engine.canonicalize_device_tensors(loss, top, dlogits)
            self._bounded_fp32_loss.finish_causal_gradient(completed)
            result = completed[:2]
        active.loss_done = True
        return result
