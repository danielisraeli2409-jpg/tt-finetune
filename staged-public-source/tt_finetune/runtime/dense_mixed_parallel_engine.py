"""Mixed-phase training adapter: frozen BF16 input, unchanged packed updates.

Only final norm/head/CE uses local autograd. Decoder adjoints remain explicit
native owners. No evaluation or trainable embedding contract is implied.
"""
import torch
import torch.nn.functional as F

from .dense_mixed_parallel_chain import MixedParallelLayerChain
from .dense_promoted_engine import PromotedTrainingEngine, PromotedCausalDeviceEdges, _InputLifetime
from .dense_promoted_stochastic_inputs import (StochasticInputStager, frozen_promoted_lookup,
                                                 symbolic_ordinal_linear_inputs)
from .segmented_resident_engine import building_symbolic_streamed_graph, stream_initialized_input


class MixedParallelTrainingEngine(PromotedTrainingEngine):
    def __init__(self,*args,chain_type=MixedParallelLayerChain,**kwargs):
        if chain_type is not MixedParallelLayerChain:raise ValueError('mixed engine requires its explicit mixed chain')
        super().__init__(*args,chain_type=chain_type,**kwargs)
        bias=self.packed.canonical.lm_head_bias
        self.head_bias = None if bias is None else self._boundary((
            stream_initialized_input('causal.lm_head.bias', bias, self.device),))[0]
        self.edges=MixedParallelCausalDeviceEdges(self)

    def _decoder_parameters(self, state):
        if self.profile.memory.get('layerwise_optimizer_plane_views'):
            return state
        return state[:self.packed.trainable_pages.shape[0]]

    @torch.no_grad()
    def prepare_initial_hidden(self,input_ids,*,training=True):
        if (type(training) is not bool or not training):
            raise NotImplementedError('mixed evaluation has a distinct precision path and is not qualified')
        if (input_ids.device.type!='cpu' or input_ids.dtype!=torch.long or input_ids.ndim!=2
                or input_ids.shape[0]!=self.packed.shape.batch_size):
            raise ValueError('mixed input requires actual CPU int64 tokens for its observed physical batch')
        sequence=int(input_ids.shape[1]);self.select_sequence_bucket(sequence)
        try:
            sites = self.profile.sites_by_sequence[sequence]
            frame = self.dropout_controller.frame(training=True)
            if building_symbolic_streamed_graph():
                values = symbolic_ordinal_linear_inputs(sites)
                if len(values) != len(sites):
                    raise ValueError('Mixed input requires its complete original linear coefficient roster')
            else:
                if sequence not in self._stagers:
                    self._stagers[sequence] = StochasticInputStager(sites, device=self.device,
                        stage=lambda values: self._boundary(tuple(v.to(self.device) for v in values)))
                stager = self._stagers[sequence]
                values = stager.consume(stager.prepare_generated(
                    self.dropout_controller.host_inputs(sequence, training=True)))
            self._active=_InputLifetime(sequence,True,frame,values)
            plan=self.profile.input_plans[sequence]
            def inputs(node):
                if node[0]=='lookup':
                    return frozen_promoted_lookup(plan, node[1], input_ids,
                        embedding_weight=self.packed.canonical.embedding_weight,
                        device=self.device, boundary=self._boundary)
                if node[0]=='reshape':return inputs(node[1]).reshape(node[2])
                raise ValueError('unrepresented frozen mixed input expression')
            hidden,=self._boundary((inputs(plan.tree),))
            if hidden.shape!=self.chain.hidden_shape or hidden.dtype!=torch.bfloat16 or hidden.requires_grad:
                raise ValueError('mixed input lost its frozen BF16 phase or observed batch geometry')
            self._active.hidden=hidden
            return hidden
        except Exception:
            self._failed=True
            raise

    def backward_raw(self,initial_hidden,top_gradient):
        active=self._active
        if (self._failed or active is None or initial_hidden is not active.hidden or not active.loss_done
                or not active.training or self.dropout_controller.microstep!=active.frame.microstep
                or self._pending_shape!=tuple(initial_hidden.shape) or self._pending_gradients is not None
                or top_gradient.shape!=initial_hidden.shape or top_gradient.dtype!=torch.float32
                or top_gradient.device!=self.device or not getattr(active,'replay_ready',False)
                or self.optimizer_state is not active.replay_parameters):
            raise RuntimeError('mixed backward requires its actual complete healthy loss/input lifetime')
        try:
            gradients,dx=self.chain.backward_raw(top_gradient)
            if dx is not None:raise RuntimeError('mixed frozen initial input has no trainable upstream derivative')
            self._pending_shape=None;self._pending_gradients=gradients
            active.replay_ready=False
            self._mixed_backward_calls=getattr(self,'_mixed_backward_calls',0)+1
            return gradients,None
        except Exception:
            self._failed=True
            raise

    def forward_hidden(self,hidden):
        active=self._require_active(hidden,training=True)
        try:
            parameters=self.optimizer_state
            result=self.chain.forward_hidden(hidden,self._decoder_parameters(parameters),
                active.values,save_backward=False,execution_phase='reported')
            if self.chain._pending:raise RuntimeError('mixed reported loss retained decoder checkpoints')
            self._pending_shape=tuple(hidden.shape)
            active.final_hidden=result;active.replay_parameters=parameters;active.replay_ready=False
            self._mixed_reported_calls=getattr(self,'_mixed_reported_calls',0)+1
            return result
        except Exception:
            self._failed=True
            raise

    @torch.no_grad()
    def recompute_hidden(self,reported_hidden):
        active=self._active
        if (self._failed or active is None or active.final_hidden is not reported_hidden
                or active.loss_done or getattr(active,'replay_ready',False)
                or self.optimizer_state is not active.replay_parameters
                or self._pending_shape!=tuple(active.hidden.shape) or self._pending_gradients is not None
                or self.dropout_controller.microstep!=active.frame.microstep or self.chain._pending):
            raise RuntimeError('mixed replay requires its exact reported input/state/mask generation')
        try:
            result=self.chain.forward_hidden(active.hidden,
                self._decoder_parameters(self.optimizer_state),active.values,
                save_backward=True,execution_phase='replay')
            if not self.chain._pending:raise RuntimeError('mixed replay did not retain actual decoder checkpoints')
            active.replay_ready=True
            self._mixed_replay_calls=getattr(self,'_mixed_replay_calls',0)+1
            return result
        except Exception:
            self._failed=True
            raise

    def provenance(self):
        result=super().provenance()
        result['whole_backward_replay']=dict(contract='mixed_reported_SDK_loss_logical_whole_adjoint_v1',
            reported_forward_calls=getattr(self,'_mixed_reported_calls',0),
            logical_replay_calls=getattr(self,'_mixed_replay_calls',0),
            actual_backward_calls=getattr(self,'_mixed_backward_calls',0),
            reported_logits_own_CE_derivative=True,replay_hidden_owns_final_norm_and_decoder_adjoint=True,
            one_optimizer_and_mask_generation=True,reported_forward_retains_no_backward_checkpoints=True,
            discarded_zero_backward=False,private_checkpoint_clearing=False)
        if self.profile.batch_size>1:
            result['mixed_ordinal_clock']=dict(batch_size=self.profile.batch_size,
                advancement='one_frame_per_physical_batch',replay_reuses_reported_input_frame=True)
        memory=self.typed_attention_memory_provenance()
        if memory is not None:result['two_axis_typed_attention']=memory
        return result

    def typed_attention_memory_provenance(self):
        values={str(sequence):chain.typed_attention_memory_provenance()
            for sequence,chain in getattr(self,'_chains',{}).items()
            if hasattr(chain,'typed_attention_memory_provenance')}
        values={sequence:value for sequence,value in values.items() if value is not None}
        return None if not values else dict(buckets=values,physical_peak='UNKNOWN',
            provenance_NOT_whole_model_or_physical_acceptance=True)


class MixedParallelCausalDeviceEdges(PromotedCausalDeviceEdges):
    def project_logits(self,hidden):
        # Actual frozen nn.Linear semantics with FP32 input and BF16 operands.
        return F.linear(self.final_norm(hidden),self.engine.head,self.engine.head_bias)

    def loss_and_top_gradient(self,final_hidden,labels,*,loss_contract='public_logits',
                              backward_hidden=None,compiled_backward_math=False, loss_divisor=1):
        from .loss_backward import loss_for_backward, loss_divisor_options
        engine,active=self.engine,self.engine._active
        if (loss_contract!='public_logits' or backward_hidden is not None or compiled_backward_math
                or final_hidden.dtype!=torch.float32 or labels.shape!=final_hidden.shape[:-1]
                or labels.device!=final_hidden.device or final_hidden.device!=engine.device):
            raise ValueError('mixed causal edge requires its actual FP32 hidden/full labels/public loss')
        if (engine._failed or active is None or active.final_hidden is not final_hidden
                or active.loss_done or not active.training
                or engine.dropout_controller.microstep!=active.frame.microstep):
            raise RuntimeError('mixed loss requires this generation\'s actual reported decoder output once')
        try:
            logits,=engine.canonicalize_device_tensors(self.project_logits(final_hidden))
            logits=logits.detach().requires_grad_(True)
            loss=F.cross_entropy(logits[:,:-1,:].contiguous().reshape(-1,self.vocabulary_size),
                labels[:,1:].contiguous().reshape(-1),ignore_index=self.ignored_index)
            dlogits,=torch.autograd.grad(loss_for_backward(loss, loss_divisor),logits)
            # Complete loss/dlogits BEFORE reusing decoder DPS destinations.
            loss,dlogits=engine.canonicalize_device_tensors(loss,dlogits)
            del logits
            replay=engine.recompute_hidden(final_hidden).detach().requires_grad_(True)
            raw_replay_logits=self.project_logits(replay)
            top,=torch.autograd.grad(raw_replay_logits,replay,grad_outputs=dlogits)
            result=engine.canonicalize_device_tensors(loss,top)
            active.loss_done=True
            return result
        except Exception:
            engine._failed=True
            raise
