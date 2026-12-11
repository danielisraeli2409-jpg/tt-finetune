"""Actual global projection edges with one shared packed optimizer authority.

Paired input/output globals and an actually absent final norm are explicit
semantics, not a synthetic norm or a frozen substitute for trainable edges.
Frozen table gathering is host word selection; evolving projection/residual/
norm/dropout/loss/gradient arithmetic stays on the execution device.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .dense_global_edge_observation import DenseGlobalEdgeObservation,observe_dense_global_edges
from .dense_global_projection_edge import DenseGlobalProjectionEdge,pack_dense_decoder_and_edge_gradients
from .dense_layer_norm import frozen_layer_norm_forward,frozen_layer_norm_backward


def _has_projection(tree):
    if tree[0]=='projection':
        return True
    if tree[0]=='add':
        return _has_projection(tree[1]) or _has_projection(tree[2])
    if tree[0] in ('mul','reshape'):
        return _has_projection(tree[1])
    if tree[0] in ('norm','dropout'):
        return _has_projection(tree[2])
    return False


def validate_global_observation(canonical,observation,*,batch_size=None,sequence_length=None):
    if (not isinstance(observation,DenseGlobalEdgeObservation)
            or len(observation.projections)!=len(canonical.global_projections)
            or any(a is not b for a,b in zip(observation.projections,canonical.global_projections))
            or canonical.final_norm is not None or canonical.architecture.final_norm
            or canonical.lm_head_bias is not None
            or observation.hidden_features!=canonical.architecture.hidden_size
            or observation.vocabulary_size!=canonical.lm_head_weight.shape[0]
            or batch_size is not None and observation.batch_size!=batch_size
            or sequence_length is not None and observation.sequence_length!=sequence_length):
        raise ValueError('global causal edges require this complete actual canonical observation and absent final norm')
    token=[weight for _path,weight,indices in observation.lookups if indices is None]
    if (len(token)!=1 or token[0].shape!=canonical.embedding_weight.shape
            or token[0].data_ptr()!=canonical.embedding_weight.data_ptr()
            or token[0].stride()!=canonical.embedding_weight.stride()):
        raise ValueError('global causal input must own the actual canonical frozen token table')
    if observation.batch_size!=1:
        observation.require_batched_positions()
    out=next(p for p in canonical.global_projections if p.role=='embedding_out')
    if out.weight_out_in.shape[0]!=canonical.lm_head_weight.shape[1]:
        raise ValueError('global output and actual frozen vocabulary head have different feature widths')
    def require_derivative(tree):
        if tree[0]=='norm' and _has_projection(tree[2]) and observation.norms[tree[1]][4]!='stable':
            raise ValueError('global trainable prefix does not yet own native_layer_norm backward boundaries')
        if tree[0]=='add':
            require_derivative(tree[1])
            require_derivative(tree[2])
        elif tree[0] in ('mul','reshape'):
            require_derivative(tree[1])
        elif tree[0] in ('norm','dropout','projection'):
            require_derivative(tree[2])
    require_derivative(observation.input_tree)


@dataclass
class DenseGlobalCausalHostEdges:
    canonical: object
    model: object
    sequence_buckets: tuple
    plans: dict
    ignored_index: int = -100
    dropout_namespace: str | None = None
    batch_size: int = 1

    def plan_for(self,sequence):
        if type(sequence) is not int or sequence not in self.sequence_buckets:
            raise ValueError('global causal input requires an actual selected physical bucket')
        if sequence not in self.plans:
            plan=observe_dense_global_edges(self.model,self.canonical,sequence_length=sequence,
                dropout_namespace=self.dropout_namespace,batch_size=self.batch_size)
            validate_global_observation(self.canonical,plan,batch_size=self.batch_size,
                sequence_length=sequence)
            first=next(iter(self.plans.values()))
            if plan.dropout_sites!=first.dropout_sites or plan.output_dtype!=first.output_dtype:
                raise ValueError('global causal consumer semantics differ across physical buckets')
            self.plans[sequence]=plan
        return self.plans[sequence]

    def to(self,device,*,packed,dropout_controller=None):
        return DenseGlobalCausalDeviceEdges(self,packed=packed,device=device,dropout_controller=dropout_controller)


def dense_global_causal_host_edges(canonical,model,*,sequence_buckets,initial_sequence,
        ignored_index=-100,dropout_namespace=None,batch_size=1):
    buckets=tuple(sorted(set(sequence_buckets)))
    if (type(batch_size) is not int or batch_size<=0
            or not buckets or any(type(s) is not int or s<=0 or s%32 for s in buckets)
            or type(initial_sequence) is not int or initial_sequence not in buckets):
        raise ValueError('global causal edges need explicit actual tiled physical buckets')
    plan=observe_dense_global_edges(model,canonical,sequence_length=initial_sequence,
        dropout_namespace=dropout_namespace,batch_size=batch_size)
    validate_global_observation(canonical,plan,batch_size=batch_size,sequence_length=initial_sequence)
    return DenseGlobalCausalHostEdges(canonical,model,buckets,{initial_sequence:plan},ignored_index,
        dropout_namespace,batch_size)


class _GlobalInputBucket:
    def __init__(self,plan,canonical,*,device,dropout_controller,shared=None):
        from .dense_dropout import DenseDropoutOwner
        from .dense_projection import DenseDestinations
        self.plan,self.device,self.controller=plan,torch.device(device),dropout_controller
        self.edge=DenseGlobalProjectionEdge(canonical,role='embedding_in',tokens=plan.sequence_length,
            device=device,namespace=2**46+4*plan.sequence_length,batch_size=plan.batch_size,
            shared_frozen_from=None if shared is None else shared.edge)
        from .segmented_resident_engine import stream_initialized_input

        self.fixed=tuple(None if indices is None else stream_initialized_input(
            f'global_input.fixed_lookup.{slot}', F.embedding(indices,weight), device)
            for slot,(_path,weight,indices) in enumerate(plan.lookups))
        self.norms=tuple((stream_initialized_input(f'global_input.norm_weight.{slot}', weight, device),
                          stream_initialized_input(f'global_input.norm_bias.{slot}', bias, device),epsilon,kind)
                         for slot,(_path,weight,bias,epsilon,kind) in enumerate(plan.norms))
        self.destinations=DenseDestinations(device,namespace=2**45+plan.sequence_length)
        self.dropout=tuple(DenseDropoutOwner(site,device=device,destinations=self.destinations) for site in plan.dropout_sites)
        self.saved_norms={}
        self.frame=None

    def boundary(self,values):
        if self.device.type=='xla':
            from .segmented_resident_engine import _device_data_leaves
            return _device_data_leaves(tuple(values),allow_materialized_aliases=True)
        return tuple(values)

    def forward(self,ids,*,training):
        from .dense_dropout import DenseDropoutController
        if self.plan.dropout_sites and not isinstance(self.controller,DenseDropoutController):
            raise ValueError('global input dropout requires the shared native step authority')
        self.frame=None if self.controller is None else self.controller.frame(training=training)
        self.saved_norms={}
        def retire(value):
            value,=self.boundary((value,))
            return value
        def execute(tree):
            kind=tree[0]
            if kind=='lookup':
                value=self.fixed[tree[1]]
                if value is not None:
                    return value
                from .segmented_resident_engine import symbolic_frame_input

                weight=self.plan.lookups[tree[1]][1]
                lookup=(symbolic_frame_input('token_lookup_rows', (*ids.shape, weight.shape[1]), weight.dtype)
                        if self.device.type == 'xla' else None)
                return F.embedding(ids,weight).to(self.device) if lookup is None else lookup
            if kind=='projection':
                value=self.edge.forward(execute(tree[2]),save_backward=training)
                value,=self.edge.rebind(self.boundary,(value,))
                return value
            if kind=='add':
                a,b=execute(tree[1]),execute(tree[2])
                from .dense_compiled_dropout import uses_compiled_postnorm_profile
                if uses_compiled_postnorm_profile(self.controller) and self.device.type=='xla':
                    return retire(self.controller.add(a,b))
                return retire((a.float()+b.float()).bfloat16()) if self.device.type=='xla' else a+b
            if kind=='mul':
                value=execute(tree[1])
                return retire((value.float()*tree[2]).bfloat16()) if self.device.type=='xla' else value*tree[2]
            if kind=='reshape':
                return execute(tree[1]).reshape(tree[2])
            if kind=='norm':
                value=execute(tree[2])
                weight,bias,epsilon,norm_kind=self.norms[tree[1]]
                if norm_kind=='stable':
                    result,saved=frozen_layer_norm_forward(value,weight,bias,epsilon=epsilon)
                    if training:
                        self.saved_norms[tree[1]]=saved.rebind(self.boundary)
                    return retire(result)
                return retire(F.layer_norm(value,(value.shape[-1],),weight,bias,epsilon))
            if kind=='dropout':
                value=execute(tree[2])
                return self.dropout[tree[1]].apply(value.reshape(-1,value.shape[-1]),self.frame).reshape_as(value)
            raise ValueError('unrepresented actual global input expression')
        value=execute(self.plan.input_tree)
        expected=(self.plan.batch_size,self.plan.sequence_length,self.plan.hidden_features)
        if value.shape!=expected or value.dtype!=torch.bfloat16:
            raise ValueError('global input did not produce actual decoder physical geometry')
        return retire(value)

    def backward(self,gradient):
        # Exactly one evolving projection exists in this actual prefix. Frozen
        # lookup siblings have no trainables; never manufacture their gradients.
        def derivative(tree,dy):
            kind=tree[0]
            if kind=='projection':
                _dx,named=self.edge.backward(
                    dy.reshape(self.plan.batch_size,self.plan.sequence_length,self.edge.owner.outputs))
                return named
            if kind=='add':
                child=tree[1] if _has_projection(tree[1]) else tree[2]
                return derivative(child,dy)
            if kind=='mul':
                value=(dy.float()*tree[2]).bfloat16() if self.device.type=='xla' else dy*tree[2]
                value,=self.boundary((value,))
                return derivative(tree[1],value)
            if kind=='reshape':
                return derivative(tree[1],dy.reshape(self.plan.batch_size,self.plan.sequence_length,dy.shape[-1]))
            if kind=='norm':
                return derivative(tree[2],frozen_layer_norm_backward(self.saved_norms[tree[1]],dy))
            if kind=='dropout':
                value=self.dropout[tree[1]].apply(dy.reshape(-1,dy.shape[-1]),self.frame).reshape_as(dy)
                return derivative(tree[2],value)
            raise ValueError('global input derivative lost its actual trainable projection')
        named=derivative(self.plan.input_tree,gradient)
        leaves=self.edge.rebind(self.boundary,tuple(named.values()))
        self.saved_norms={}
        self.frame=None
        return dict(zip(named,leaves,strict=True))


class DenseGlobalCausalDeviceEdges:
    """One coordinator across buckets; sole optimizer is the bound engine."""
    requires_training_lifetime = True
    def __init__(self,host,*,packed,device,dropout_controller=None):
        if (packed.abi_version!='dense_adapters_v1' or packed.canonical is not host.canonical
                or packed.shape.batch_size!=host.batch_size
                or packed.shape.sequence_length not in host.sequence_buckets):
            raise ValueError('global causal edges must share the exact canonical packed authority')
        self.host,self.packed,self.device=host,packed,torch.device(device)
        self.controller=dropout_controller
        from .segmented_resident_engine import stream_initialized_input

        self.lm_head_weight=stream_initialized_input('global_lm_head_weight', host.canonical.lm_head_weight, device)
        self.ignored_index=host.ignored_index
        self.vocabulary_size=self.lm_head_weight.shape[0]
        self.engine=None
        self.inputs,self.outputs={},{}
        self._initial_bucket=None
        self._active_sequence=None
        self._pending_hidden=self._parameter_authority=self._output_gradients=None
        self._validation_hidden=self._validation_authority=None
        self._failed=False

    @property
    def pending(self):
        return self._pending_hidden is not None or self._output_gradients is not None

    @property
    def validation_pending(self):
        return self._validation_hidden is not None

    def require_bucket_switch(self,sequence):
        if self._failed or ((self.pending or self.validation_pending) and sequence!=self._active_sequence):
            raise RuntimeError('cannot switch global bucket during a pending or unhealthy edge lifetime')

    def validate_chain(self,packed,device):
        if (packed.canonical is not self.packed.canonical or torch.device(device)!=self.device
                or packed.shape.batch_size!=self.host.batch_size
                or packed.shape.sequence_length not in self.host.sequence_buckets):
            raise ValueError('global decoder chain differs from its bound canonical edges/device/buckets')

    def bind_engine(self,engine):
        if self.engine is not None or engine.packed is not self.packed or engine.device!=self.device:
            raise ValueError('global causal edges can bind exactly one matching optimizer engine')
        self.engine=engine

    def _bucket(self,sequence):
        plan=self.host.plan_for(sequence)
        validate_global_observation(self.host.canonical,plan,batch_size=self.host.batch_size,
            sequence_length=sequence)
        if sequence not in self.inputs:
            shared=None if self._initial_bucket is None else self.inputs[self._initial_bucket]
            self.inputs[sequence]=_GlobalInputBucket(plan,self.host.canonical,device=self.device,
                dropout_controller=self.controller,shared=shared)
            self.outputs[sequence]=DenseGlobalProjectionEdge(self.host.canonical,role='embedding_out',tokens=sequence,
                device=self.device,namespace=2**46+4*sequence+1,batch_size=plan.batch_size,
                shared_frozen_from=None if self._initial_bucket is None else self.outputs[self._initial_bucket])
            if self._initial_bucket is None:
                self._initial_bucket=sequence
        return self.inputs[sequence],self.outputs[sequence]

    def _current_pages(self):
        if self.engine is None or self._failed:
            raise RuntimeError('global causal edges require a healthy bound optimizer authority')
        rows=self.packed.trainable_pages.shape[0]
        return self.engine.canonicalize_device_tensors(self.engine.optimizer_state[:rows])[0]

    def prepare_initial_hidden(self,input_ids,*,training=True):
        if (input_ids.device.type!='cpu' or input_ids.dtype!=torch.long or input_ids.ndim!=2
                or input_ids.shape[0]!=self.host.batch_size or type(training) is not bool):
            raise ValueError('global causal input requires CPU int64 actual IDs and explicit training lifetime')
        if self.pending or self.validation_pending or self._failed:
            raise RuntimeError('consume the complete global training step before preparing another input')
        sequence=int(input_ids.shape[1])
        if self.engine is None or self.engine._pending_shape is not None or self.engine._pending_gradients is not None:
            raise RuntimeError('global causal preparation requires its healthy idle bound engine')
        try:
            select=getattr(self.engine,'select_sequence_bucket',None)
            if callable(select):
                select(sequence)
            elif sequence!=self.engine.chain.packed.shape.sequence_length:
                raise ValueError('global input sequence differs from its fixed engine geometry')
            inputs,output=self._bucket(sequence)
            pages=self._current_pages()
            active_packed=self.packed if self.host.batch_size==1 else self.engine.chain.packed
            inputs.edge.refresh_from_parameter_pages(active_packed,pages)
            output.refresh_from_parameter_pages(active_packed,pages)
            hidden=inputs.forward(input_ids,training=training)
            self._active_sequence=sequence
            if training:
                self._pending_hidden=hidden
                self._parameter_authority=self.engine.optimizer_state
            else:
                self._validation_hidden=hidden
                self._validation_authority=self.engine.optimizer_state
            return hidden
        except Exception:
            self._failed=True
            raise

    embed=prepare_initial_hidden

    def require_decoder_forward(self,hidden,*,training):
        if self._failed or self.engine is None:
            raise RuntimeError('global decoder forward requires healthy bound edges')
        if training and (hidden is not self._pending_hidden or self.engine.optimizer_state is not self._parameter_authority):
            raise RuntimeError('global decoder must consume this prepared input and unchanged optimizer authority')
        if not training and (self.pending or hidden is not self._validation_hidden
                or self.engine.optimizer_state is not self._validation_authority):
            raise RuntimeError('global validation requires its prepared input and unchanged optimizer authority')

    def project_logits(self,hidden):
        if self._failed or self.engine is None:
            raise RuntimeError('global logits require their healthy bound optimizer authority')
        sequence=int(hidden.shape[-2])
        inputs,output=self._bucket(sequence)
        if self.validation_pending:
            if sequence!=self._active_sequence or self.engine.optimizer_state is not self._validation_authority:
                raise RuntimeError('global validation logits differ from their saved parameter authority')
        elif self.pending:
            if sequence!=self._active_sequence or self.engine.optimizer_state is not self._parameter_authority:
                raise RuntimeError('global logits differ from the prepared step and parameter authority')
        else:
            active_packed=self.packed if self.host.batch_size==1 else self.engine.chain.packed
            output.refresh_from_parameter_pages(active_packed,self._current_pages())
        projected=output.forward(hidden,save_backward=False)
        projected,=output.rebind(inputs.boundary,(projected,))
        logits=F.linear(projected,self.lm_head_weight).to(inputs.plan.output_dtype)
        if self.validation_pending:
            self._validation_hidden=self._validation_authority=None
        return logits

    def loss_and_top_gradient(self,hidden,labels,*,loss_contract='hf_float32',backward_hidden=None,compiled_backward_math=False, loss_divisor=1):
        from .loss_backward import loss_for_backward, loss_divisor_options
        if (not self.pending or self._output_gradients is not None or self._failed
                or self.engine._pending_shape is None or hidden.shape!=(
                    self.host.batch_size,self._active_sequence,self.host.canonical.architecture.hidden_size)):
            raise RuntimeError('global causal loss requires exactly one pending decoder forward')
        if loss_contract not in ('hf_float32','public_logits') or backward_hidden is not None or compiled_backward_math:
            raise ValueError('global causal loss does not own unknown/recomputed head boundaries')
        if labels.shape!=hidden.shape[:-1] or labels.device!=self.device:
            raise ValueError('global causal labels differ from actual physical hidden/device geometry')
        if self.engine.optimizer_state is not self._parameter_authority:
            raise RuntimeError('global causal loss cannot consume changed optimizer state')
        inputs,output=self._bucket(self._active_sequence)
        try:
            projected=output.forward(hidden)
            projected,=output.rebind(inputs.boundary,(projected,))
            leaf=projected.detach().requires_grad_(True)
            logits=F.linear(leaf,self.lm_head_weight).to(inputs.plan.output_dtype)
            # Literal accepted causal loss spelling (causal_lm.py and biased
            # head owner): public S-1 preserves logits dtype; HF casts FP32.
            # There is NO final-norm operation/weight in this actual model.
            if loss_contract=='public_logits':
                loss_logits=logits[...,:-1,:].contiguous().reshape(-1,self.vocabulary_size)
                shifted=labels[...,1:].contiguous().reshape(-1)
            else:
                loss_logits=logits.float().reshape(-1,self.vocabulary_size)
                shifted=F.pad(labels,(0,1),value=self.ignored_index)[...,1:].contiguous().reshape(-1)
            loss=F.cross_entropy(loss_logits,shifted,ignore_index=self.ignored_index,reduction='mean')
            dy,=torch.autograd.grad(loss_for_backward(loss, loss_divisor),leaf)
            loss,dy=inputs.boundary((loss,dy))
            top,named=output.backward(dy)
            leaves=output.rebind(inputs.boundary,(top,*named.values()))
            self._output_gradients=dict(zip(named,leaves[1:],strict=True))
            return loss,leaves[0]
        except Exception:
            self._failed=True
            raise

    def merge_backward(self,decoder_named,input_gradient):
        if not self.pending or self._output_gradients is None or self._failed:
            raise RuntimeError('global backward requires this complete input/decoder/loss lifetime')
        if self.engine.optimizer_state is not self._parameter_authority:
            raise RuntimeError('global backward cannot consume changed optimizer authority')
        inputs,_output=self._bucket(self._active_sequence)
        try:
            input_named=inputs.backward(input_gradient.reshape(self.host.batch_size,self._active_sequence,-1))
            arena=pack_dense_decoder_and_edge_gradients(self.packed,decoder_named,(self._output_gradients,input_named))
            arena,=inputs.boundary((arena,))
            self._pending_hidden=self._parameter_authority=self._output_gradients=None
            return arena
        except Exception:
            self._failed=True
            raise
