"""Original saved-affine-head checkpoint handoff to bounded NLL.

This is NOT the streamed/centered replay contract. The original frozen head
already owns the exact saved norm checkpoint. Invoke its unchanged adjoint
once, after the original BF16 loss owner has finished. No head recomputation,
new arithmetic, relaxed word gate, CPU training or guessed precision owner.
"""
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace

CONTRACT = 'compact_frozen_saved_head_existing_completed_loss_lifetime_v3'


def saved_head_loss_memory(previous):
    import torch
    from tt_finetune.runtime.public_bf16_nll_storage import PublicBF16NLLGeometry
    from tt_finetune.runtime.public_bf16_nll_batched_memory import BatchedReplayLossWorkspace
    from tt_finetune.runtime.dense_frozen_training_memory import _bytes
    from .frozen_completed_cache_lifetime import CONTRACT as CACHE
    if previous['engine_memory_contract'] != CACHE:
        raise ValueError('saved-head loss memory needs the bound completed-cache owner')
    result = deepcopy(previous)
    removed_constants = previous['persistent_all_bucket_loss_constants_bytes']
    removed_head = previous['explicit_transposed_head_reserve_bytes']
    common = previous['common_persistent_bytes']-removed_constants-removed_head
    maxima=[]
    for sequence, bucket in result['physical_bucket_engine_ledgers'].items():
        g=bucket['public_loss_workspace']
        batch,seq,vocab=g['physical_batch_size'],g['physical_sequence'],g['vocabulary_size']
        # Five residual destination slots are not retained backward operands:
        # the actual layer's only saved roots are norms/activation/attention
        # plus projection checkpoints. Keep the current layer cache intact.
        # The selected runtime also checks the complete pending key contract.
        extra=sum(layer['conservative_saved_residual_output_bytes'] for layer in bucket['layer_workspaces'])
        saved=bucket['active_checkpoint_bytes']-extra
        hidden=bucket['global_affine_destination_bytes']//(4*4+2*2)//(batch*seq)
        if hidden<=0 or hidden%32 or bucket['global_affine_destination_bytes']!=20*batch*seq*hidden:
            raise ValueError('unrepresented frozen output geometry')
        workspace=BatchedReplayLossWorkspace(PublicBF16NLLGeometry(batch,seq,vocab),hidden)
        phases=dict(workspace.phase_bytes)
        # Raw affine norm has a larger private allowance than RMS replay.
        # Its completed norm seam precedes logits/LP. Its backward starts
        # after NLL probability/seed retirement. Do not sum serial phases.
        phases['saved_affine_norm_before_head']=workspace.plane_bytes+bucket['serial_norm_private_bytes']
        phases['saved_affine_head_backward']=2*workspace.plane_bytes+bucket['serial_norm_private_bytes']
        private=max(phases.values())
        old=bucket['phase_bytes']; new_phases=dict(old)
        for name in ('forward','backward'):new_phases[name]-=extra
        new_phases['causal_loss']=saved+private
        bucket.update(active_checkpoint_bytes=saved,public_loss_private_bytes=private,
            selected_saved_head_loss_workspace=dict(contract=CONTRACT,geometry=vars(workspace.geometry),
                hidden_width=hidden,phase_bytes=phases,serial_private_MAX_not_SUM_bytes=private,
                raw_rank3_NLL_mathematics_UNCHANGED=True,paired_head='actual_saved_affine_checkpoint_not_replay'),
            residual_history_checkpoint_bytes=0,
            phase_bytes=new_phases,serial_active_phase_MAX_not_SUM_bytes=max(new_phases.values()))
        maxima.append(max(new_phases.values()))
    extra=previous['estimated_device_bytes']-previous['common_persistent_bytes']-previous['active_bucket_phase_MAX_not_SUM_bytes']
    result.update(engine_memory_contract=CONTRACT,common_persistent_bytes=common,
        estimated_device_bytes=common+max(maxima)+extra,
        active_bucket_phase_MAX_not_SUM_bytes=max(maxima),
        persistent_all_bucket_loss_constants_bytes=0,explicit_transposed_head_reserve_bytes=0,
        unused_transposed_head_not_uploaded=True,
        saved_head_loss_contract=CONTRACT,old_CE_constants_not_constructed=True,
        reported_logits_released_only_after_completed_logprob=True,
        actual_physical_peak='UNKNOWN;ESTIMATE_NOT_CAPACITY_PROOF',numerical_or_lifecycle_accepted=False)
    return result


class SavedHeadNLLBinding:
    def __init__(self,edges,engine,*,batch_size,sequence_buckets):
        import torch
        from tt_finetune.runtime.dense_compiled_frozen_profile import DenseCompiledFrozenDeviceEdges
        from tt_finetune.runtime.dense_projection import DenseDestinations
        from tt_finetune.runtime.segmented_resident_engine import _device_data_leaves
        from tt_finetune.runtime.public_bf16_nll_storage import PublicBF16NLLGeometry
        if (type(edges)is not DenseCompiledFrozenDeviceEdges or edges.lm_head_weight.device.type!='xla'
                or edges.lm_head_weight.dtype!=torch.bfloat16 or edges.lm_head_weight_t is not None
                or edges.physical_batch_size!=batch_size or set(edges.admitted_buckets)!=set(sequence_buckets)
                or any(edges.head_contracts[s].get('caller_dtype')!='f32' for s in sequence_buckets)
                or getattr(engine,'compiled_backward_recompute',False)
                or not all(getattr(v,'completed_frozen_cache_lifetime_contract',None) for v in engine.chain.layers)):
            raise ValueError('saved-head handoff requires actual compact affine-head owner and matching execution geometry')
        self.edges,self.engine,self.head,self.packed=edges,engine,edges.lm_head_weight,engine.packed
        self.geometries={s:PublicBF16NLLGeometry(batch_size,s,edges.vocabulary_size,edges.ignored_index) for s in sequence_buckets}
        self.destinations=DenseDestinations(engine.device,namespace=1<<42)
        self.boundary=lambda values:_device_data_leaves(tuple(values),allow_materialized_aliases=True)
        self.owners={}; self.state='idle';self.completed=0;self.pending=None
        self.policy=CONTRACT

    def _identity(self):
        if (self.engine.packed is not self.packed or self.edges.lm_head_weight is not self.head
                or getattr(self.engine,'public_bf16_nll_binding',None)is not self
                or getattr(self.edges,'_public_bf16_nll_binding',None)is not self):
            raise RuntimeError('saved-head loss lost its optimizer/head/executor authority')

    def validate_idle(self):
        self._identity()
        if self.state!='idle' or self.pending is not None:
            raise RuntimeError('saved-head loss has an incomplete or failed generation')
        from tt_finetune.runtime.public_bf16_nll_storage import BOUNDED_REPLAY_ROW_TILE
        for sequence,owner in self.owners.items():
            if (owner.state!='idle' or owner.geometry is not self.geometries[sequence]
                    or not owner.allow_reported_logit_handoff or not owner.materialize_probability_before_seed
                    or owner.materialize_scaled_seed or owner.vjp_row_tile!=BOUNDED_REPLAY_ROW_TILE
                    or not owner.stream_gradient_words or not owner.stream_batched_words
                    or owner._prepared is not None or getattr(owner,'_compact_token',None)is not None or owner._probability is not None
                    or owner._gradient_chunks is not None or owner._gradient_next_level is not None
                    or owner._pending_gradient_assembly is not None or owner._gradient_stream_state is not None
                    or owner._gradient_stream_chunk is not None or owner._gradient_stream_next_row!=0):
                raise RuntimeError('saved-head loss lost its completed bounded NLL generation')
        self.edges.validate_idle()

    def step(self,hidden,labels,*,loss_contract='public_logits',backward_hidden=None,compiled_backward_math=False):
        import torch
        from tt_finetune.runtime.dense_compiled_frozen_head import DenseCompiledFrozenHead,_UnroundedFrozenHeadFunction
        from tt_finetune.runtime.public_bf16_nll_storage import BOUNDED_REPLAY_ROW_TILE
        from tt_finetune.runtime.public_bf16_nll_lifetime import PublicBF16NLLLifetimeStorage
        self.validate_idle()
        if (loss_contract!='public_logits' or backward_hidden is not None or compiled_backward_math
                or hidden.shape[1] not in self.geometries
                or tuple(labels.shape)!=tuple(hidden.shape[:2])):
            raise ValueError('saved-head loss cannot substitute a different/replayed loss graph')
        self.state='forward'
        try:
            with torch.enable_grad():
                leaf=hidden.detach().requires_grad_(True)
                project=self.edges._select_coupled_norm_head(leaf)
                if project is None:raise ValueError('saved-head handoff requires actual compiler-elected FP32 caller')
                logits=project(leaf,save_backward=True)
            ctx=logits.grad_fn
            owner=self.edges.head_owners[hidden.shape[0]*hidden.shape[1]]
            if (type(owner)is not DenseCompiledFrozenHead or ctx.owner is not owner
                    or ctx.generation!=owner.generation or owner.pending is None):
                raise RuntimeError('saved-head output lost its exact original autograd generation')
            self.pending=SimpleNamespace(owner=owner,generation=ctx.generation)
            reported=logits.detach()
            del logits,ctx,leaf
            sequence=hidden.shape[1]
            if sequence not in self.owners:
                self.owners[sequence]=PublicBF16NLLLifetimeStorage(self.geometries[sequence],
                    destinations=self.destinations.scoped(f'B{hidden.shape[0]}.S{sequence}.V{self.head.shape[0]}'),
                    boundary=self.boundary,allow_reported_logit_handoff=True,
                    materialize_probability_before_seed=True,vjp_row_tile=BOUNDED_REPLAY_ROW_TILE,
                    stream_gradient_words=True,stream_batched_words=True)
            nll=self.owners[sequence]
            compact=nll.prepare_compact(reported,labels)
            del reported
            prepared=nll.finish_compact(compact)
            # Reuse its qualified serial full-HW scalar reductions and
            # completed-exp/raw-probability relay, including all BF16 seams.
            loss,gradient=nll.finish_prepared(prepared)
            with torch.no_grad():
                top,_,_=_UnroundedFrozenHeadFunction.backward(self.pending,gradient)
            self.pending=None;self.state='idle';self.completed+=1
            return loss,top
        except BaseException:
            self.state='failed'
            raise

    def metrics_publisher(self,publish,packing_audit):
        def selected_publish():
            self._identity()
            packing_audit['dense_public_bf16_nll_storage']=self.provenance()
            return publish()
        return selected_publish

    def checkpoint_identity(self):
        return dict(contract=CONTRACT,paired_head='actual_original_saved_affine_checkpoint',
            reported_logits_released_only_after_completed_logprob=True,
            actual_buckets=sorted(self.geometries),head_weight_shape=list(self.head.shape),
            no_head_replay_or_changed_numerical_kernels=True,
            raw_gradient_assembly='batched_rank3_completed_raw_words_v1')

    def provenance(self):
        return dict(**self.checkpoint_identity(),completed_calls=self.completed,state=self.state,
            buckets={s:o.provenance()for s,o in self.owners.items()},
            numerical_and_physical_acceptance=False)


def _bind_wide_head(selection, edges, engine, buckets):
    """Resolve the symbolic transpose and storage ledger after TTNN election.

    The compiler uses the original untransposed weight for its election.
    Defer only the optional transpose until its consumer is known.
    """
    from tt_finetune.runtime.segmented_resident_engine import building_symbolic_streamed_graph, stream_initialized_input
    from .frozen_completed_cache_lifetime import bind_completed_layer, completed_cache_memory

    if (not building_symbolic_streamed_graph() or edges.lm_head_weight_t is not None
            or not buckets or set(edges.head_contracts) != set(buckets)
            or 'candidate' not in selection or 'callers' in selection):
        raise ValueError('Unproven symbolic frozen-head storage election')
    callers = [edges.head_contracts[s]['caller_dtype'] for s in buckets]
    if any(dtype not in ('bf16', 'f32') for dtype in callers):
        raise ValueError('Missing compiler-elected frozen affine precision')
    selection['callers'] = callers
    ledger = selection.pop('candidate')
    if 'bf16' in callers:
        weight = selection['output'].lm_head_weight_t
        if weight is None:
            raise ValueError('BF16 caller requires its original transpose')
        transpose = stream_initialized_input('causal.head_transposed', weight, edges.lm_head_weight.device)
        object.__setattr__(edges, 'lm_head_weight_t', transpose)
        return False
    selected = saved_head_loss_memory(completed_cache_memory(ledger))
    for layer in engine.chain.layers:
        bind_completed_layer(layer)
    # Existing packing audit retains this object. Publish the actual owner
    # before any physical allocation or forward/backward graph construction.
    ledger.clear()
    ledger.update(selected)
    selection['memory'] = ledger
    return True


@contextmanager
def saved_frozen_head_nll(*, elect=False):
    from tt_finetune.runtime import dense_frozen_training_memory as memory
    from tt_finetune.runtime import public_bf16_nll_storage as storage
    from tt_finetune.runtime.causal_lm import CausalLMHostEdges
    from tt_finetune.runtime.dense_compiled_frozen_profile import DenseCompiledFrozenDeviceEdges
    from tt_finetune.runtime.dense_ordinary_layer import DenseOrdinaryLayer
    admit0,configure0,to0=memory.admit_frozen_training_memory,storage.configure_public_bf16_nll_storage,CausalLMHostEdges.to
    step0,rebind0=DenseCompiledFrozenDeviceEdges.loss_and_top_gradient,DenseOrdinaryLayer.rebind
    selection={}

    def admit(*args,**kwargs):
        result=admit0(*args,**kwargs)
        if not elect:
            result=saved_head_loss_memory(result)
        selection['output']=getattr(kwargs['host_edges'],'output_edges',kwargs['host_edges'])
        selection['candidate' if elect else 'memory']=result
        return result

    def upload(self,device):
        if self is selection.get('output'):
            return to0(self, device, include_transposed_head=False)
        return to0(self, device)

    def configure(edges,engine,*,batch_size,sequence_buckets,policy=None):
        if type(edges)is not DenseCompiledFrozenDeviceEdges:
            return configure0(edges,engine,batch_size=batch_size,sequence_buckets=sequence_buckets,policy=policy)
        if elect and not _bind_wide_head(selection, edges, engine, sequence_buckets):
            return configure0(edges,engine,batch_size=batch_size,sequence_buckets=sequence_buckets,policy=policy)
        if not selection.get('memory') or policy not in (None,''):
            raise RuntimeError('saved-head storage must match its preupload memory selection')
        if getattr(engine,'public_bf16_nll_binding',None)is not None or getattr(edges,'_public_bf16_nll_binding',None)is not None:
            raise RuntimeError('saved-head loss cannot replace an existing binding')
        binding=SavedHeadNLLBinding(edges,engine,batch_size=batch_size,sequence_buckets=sequence_buckets)
        object.__setattr__(edges,'_public_bf16_nll_binding',binding);engine.public_bf16_nll_binding=binding
        binding.validate_idle()
        return binding

    def step(self,*args,**kwargs):
        binding=getattr(self,'_public_bf16_nll_binding',None)
        return binding.step(*args,**kwargs) if type(binding)is SavedHeadNLLBinding else step0(self,*args,**kwargs)

    def rebind(self,*args,**kwargs):
        if getattr(self,'completed_frozen_cache_lifetime_contract',None) and self.pending is not None:
            if set(self.pending)!={'norms','activation','attention','attention_owner','generation'}:
                raise RuntimeError('new saved layer root invalidates compact lifetime accounting')
        return rebind0(self,*args,**kwargs)

    memory.admit_frozen_training_memory,storage.configure_public_bf16_nll_storage=admit,configure
    CausalLMHostEdges.to,DenseCompiledFrozenDeviceEdges.loss_and_top_gradient,DenseOrdinaryLayer.rebind=upload,step,rebind
    try:yield dict(contract=CONTRACT,selection=selection)
    finally:
        memory.admit_frozen_training_memory,storage.configure_public_bf16_nll_storage=admit0,configure0
        CausalLMHostEdges.to,DenseCompiledFrozenDeviceEdges.loss_and_top_gradient,DenseOrdinaryLayer.rebind=to0,step0,rebind0
