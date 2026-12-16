"""Projection ABI bridge to the separate bounded eager owner, experimental.

Observed eager consumers with tiled head geometry; positive probability
dropout requires its typed owner and step authority. The explicit split-half
input composes the existing BF16 position owner before functional dropout.
Query/key FP32 casts are actual observed score-operand boundaries, not a Flash
rescale or physical-D reinterpretation. CPU execution is diagnostic, explicitly
not a byte-exact blocked FP32 oracle. XLA never uses that CPU execution path.
"""
import torch

from .dense_eager_attention import DenseEagerAttentionPlan,DenseBoundedEagerAttention,dense_eager_block_tokens
from .dense_eager_mask import DenseEagerMaskContract


class DenseEagerLayerAttention:
    def __init__(self,*,query_heads,kv_heads,dimension,tokens,contract,mask_contract,device,destinations,
                 dropout_controller=None,owns_key_phases=False,batch_size=1,host_attention_probe=False,
                 split_position=None):
        contract.requires_bounded_eager()
        if getattr(contract,'key_scale_operations',()) and not owns_key_phases:
            raise ValueError('key phases need their explicit positional/scalar owner, not the legacy eager bridge')
        self.device=torch.device(device)
        if (not isinstance(mask_contract,DenseEagerMaskContract)
                or self.device.type not in ('cpu','xla') or destinations.device!=self.device
                or dimension%32):
            raise ValueError('eager layer attention requires actual mask and tiled shared execution geometry')
        mask_contract.require_geometry(tokens=tokens,expected_window=mask_contract.window)
        self.contract,self.mask_contract=contract,mask_contract
        self.destinations=destinations
        from .public_attention_memory_policy import public_attention_memory_report
        canonical_two_axis=self.device.type=='xla' and public_attention_memory_report() is not None
        if type(batch_size) is not int or batch_size<=0:
            raise ValueError('eager bridge requires an actual positive batch')
        from .dense_phased_dropout import PhasedDropoutController
        functional=(type(dropout_controller) is PhasedDropoutController
                    and contract.probability_dropout is not None)
        self.completed_layer_destination_cache_retirement = False
        self.split_positions=()
        if split_position is not None and not functional:
            raise ValueError('split-half eager position needs its typed functional probability owner')
        if batch_size!=1:
            if (not functional and (not canonical_two_axis or query_heads!=kv_heads or dropout_controller is not None
                    or contract.probability_dropout is not None or contract.score_operand_dtype!=torch.float32
                    or contract.score_output_dtype!=torch.float32 or contract.softmax_input_dtype!=torch.float32
                    or contract.softmax_output_dtype!=torch.float32 or contract.probability_dtype!=torch.bfloat16)):
                raise NotImplementedError('true eager batches require the actual no-dropout FP32-score/BF16-probability two-axis MHA core')
            self.batch_size=batch_size
        plan_type=DenseEagerAttentionPlan
        if canonical_two_axis:
            from .dense_two_axis_canonical_eager_attention import CanonicalTwoAxisEagerPlan
            plan_type=CanonicalTwoAxisEagerPlan
        if host_attention_probe and self.device.type!='cpu':
            raise ValueError('phased attention observation requires its CPU prefix probe')
        # The phased profiler reads the actual caller contracts from this
        # CPU owner. Its executable owner has a separate two-axis plan.
        # Give the observer one full-key query tile at its actual length.
        minimum_probe_elements=32*tokens if host_attention_probe else 0
        block_tokens=(32 if canonical_two_axis else dense_eager_block_tokens(
            tokens,maximum_score_elements=max(32*4096,minimum_probe_elements)))
        self.plan=plan_type(tokens,query_heads,kv_heads,dimension,
            block_tokens=block_tokens,
            window=mask_contract.window,mask_fill=mask_contract.mask_fill)
        dropout={}
        if functional:
            observed=contract.probability_dropout
            sites={site.identity:site for site in dropout_controller.frame().plan.sites}
            site=sites.get(observed.identity)
            if (not canonical_two_axis or batch_size<=1 or query_heads==kv_heads or site is None
                    or site.shape!=(batch_size,query_heads,tokens,tokens)):
                raise ValueError('functional ThreeFry bridge needs its actual batched grouped site and compact mask')
            from .dense_two_axis_scalar_grouped_dropout_attention import (
                CanonicalGroupedScalarDropoutTwoAxisEagerAttention)
            self.owner=CanonicalGroupedScalarDropoutTwoAxisEagerAttention(self.plan,contract,
                mask_contract=mask_contract,device=device,destinations=destinations,
                dropout_controller=dropout_controller,batch_size=batch_size,functional_site=site)
            # This owner keeps the actual operands of backward in its explicit
            # checkpoint. The enclosing layer can retire the other completed
            # destinations while keeping the source generations and RNG tile.
            self.completed_layer_destination_cache_retirement = True
            if split_position is not None:
                from .dense_bf16_split_position_observation import BF16SplitPositionObservation
                from .dense_row_head_position import DenseRowHeadPosition

                position,cosine,sine=split_position
                if (type(position) is not BF16SplitPositionObservation
                        or dict(contract.position_provenance)!=position.provenance()
                        or contract.query_scale_operations or getattr(contract,'key_scale_operations',())):
                    raise ValueError('functional split-half position requires the observed pre-score BF16 helper')
                self.split_positions=tuple(DenseRowHeadPosition(
                    heads=heads,tokens=tokens,dimension=dimension,device=device,destinations=destinations,
                    cosine=cosine,sine=sine,position_contract=position,batch_size=batch_size,
                    prefix='functional_eager_position.'+role)
                    for role,heads in (('query',query_heads),('key',kv_heads)))
            return
        if contract.probability_dropout is not None:
            from .dense_dropout import DenseDropoutOwner,DenseDropoutController
            if not isinstance(dropout_controller,DenseDropoutController):
                raise ValueError('actual probability dropout requires its shared step authority')
            dropout=dict(dropout_owner=DenseDropoutOwner(contract.probability_dropout,
                device=device,destinations=destinations),dropout_controller=dropout_controller)
        if self.device.type=='xla':
            if canonical_two_axis:
                from .dense_two_axis_canonical_eager_attention import CanonicalTwoAxisEagerAttention
                canonical_options={}
                # The actual BF16 softmax contract has different VJP packs
                # from FP32 softmax. Head geometry keeps ordinary per-head
                # and ordered-group adjoints distinct from flattened MQA.
                bf16_softmax=all(dtype==torch.bfloat16 for dtype in (
                    contract.score_operand_dtype,contract.score_output_dtype,contract.probability_dtype,
                    contract.softmax_input_dtype,contract.softmax_output_dtype))
                finite_floor=(mask_contract.score_mask_operation=='additive_maximum'
                    and dropout and query_heads==kv_heads and batch_size==1)
                if bf16_softmax and (mask_contract.score_mask_operation=='where' or finite_floor):
                    from .dense_two_axis_bf16_softmax_eager_attention import (
                        CanonicalBF16SoftmaxDropoutTwoAxisAttention,CanonicalBF16SoftmaxPlainTwoAxisAttention,
                        CanonicalGroupedBF16SoftmaxTwoAxisAttention)
                    canonical_owner=(CanonicalGroupedBF16SoftmaxTwoAxisAttention if query_heads!=kv_heads else
                        CanonicalBF16SoftmaxDropoutTwoAxisAttention if dropout else CanonicalBF16SoftmaxPlainTwoAxisAttention)
                    if dropout:canonical_options['dropout_controller']=dropout_controller
                elif dropout:
                    from .dense_two_axis_canonical_dropout_attention import CanonicalDropoutTwoAxisEagerAttention
                    from .dense_two_axis_canonical_grouped_dropout_attention import CanonicalGroupedDropoutTwoAxisEagerAttention
                    canonical_owner=(CanonicalGroupedDropoutTwoAxisEagerAttention if query_heads!=kv_heads
                        else CanonicalDropoutTwoAxisEagerAttention)
                    canonical_options['dropout_controller']=dropout_controller
                elif query_heads!=kv_heads:
                    from .dense_two_axis_canonical_grouped_attention import CanonicalGroupedTwoAxisEagerAttention
                    canonical_owner=CanonicalGroupedTwoAxisEagerAttention
                elif contract.score_operand_dtype==torch.bfloat16:
                    from .dense_two_axis_canonical_bf16_attention import CanonicalTwoAxisBF16EagerAttention
                    canonical_owner=CanonicalTwoAxisBF16EagerAttention
                else:
                    canonical_owner=CanonicalTwoAxisEagerAttention
                if batch_size!=1:
                    if canonical_owner is not CanonicalTwoAxisEagerAttention:
                        raise NotImplementedError('another canonical owner has no qualified actual batch transport')
                    canonical_options['batch_size']=batch_size
                self.owner=canonical_owner(self.plan,contract,device=device,
                    destinations=destinations,mask_contract=mask_contract,**canonical_options)
            else:
                from .dense_native_eager_attention import DenseNativeBoundedEagerAttention
                self.owner=DenseNativeBoundedEagerAttention(self.plan,contract,device=device,destinations=destinations,
                    mask_contract=mask_contract,**dropout)
        else:
            self.owner=DenseBoundedEagerAttention(self.plan,contract,allow_unqualified_fp32=True,
                mask_contract=mask_contract,**dropout)

    def boundary_scratch_names(self):
        capability=getattr(self.owner,'boundary_scratch_names',None)
        return () if capability is None else capability()

    @property
    def tensors(self):
        return (*self.owner.tensors,*(item for position in self.split_positions for item in position.tensors))

    def rebind(self,mapping):
        self.owner.rebind(mapping)
        for position in self.split_positions:
            position.rebind(mapping)

    def provenance(self):
        actual=getattr(self.owner,'provenance',None)
        return dict(owner_class=type(self).__module__+'.'+type(self).__qualname__,
            actual_core_class=type(self.owner).__module__+'.'+type(self.owner).__qualname__,
            execution_contract=self.contract.provenance(),physical_plan=vars(self.plan),
            attention_core=None if actual is None else actual(),
            model_numerical_or_lifecycle_accepted=False)

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        p=self.plan
        batch=getattr(self,'batch_size',1)
        if (query.shape!=(batch,p.tokens,p.query_heads,p.dimension)
                or key.shape!=(batch,p.tokens,p.kv_heads,p.dimension)
                or value.shape!=(batch,p.kv_heads,p.tokens,p.dimension) or scale!=self.contract.score_scale
                or any(v.dtype!=torch.bfloat16 or v.device!=self.device for v in (query,key,value))):
            raise ValueError('eager layer attention inputs differ from the BF16 projection ABI')
        if self.split_positions:
            query_position,key_position=self.split_positions
            q=query_position.forward(query.reshape(batch*p.tokens,-1),name='q')
            k=key_position.forward(key.reshape(batch*p.tokens,-1),name='k')
            q=q.reshape(batch,p.query_heads,p.tokens,p.dimension)
            k=k.reshape(batch,p.kv_heads,p.tokens,p.dimension)
        else:
            from .dense_query_scaling import apply_bf16_query_phases
            query=apply_bf16_query_phases(query,self.contract.query_scale_operations,
                device=self.device,destinations=self.destinations)
            q,k=(query.transpose(1,2).to(self.contract.score_operand_dtype),
                 key.transpose(1,2).to(self.contract.score_operand_dtype))
        if self.device.type=='xla':
            q,k,value=self.owner._retire(q,k,value)
        return self.owner.forward(context,q,k,value,training=getattr(context,'training',True))

    @torch.no_grad()
    def backward(self,context,gradient):
        if self.device.type=='xla':
            gradient,=self.owner._retire(gradient)
        dq,dk,dv=self.owner.backward(context,gradient)
        if self.split_positions:
            query_position,key_position=self.split_positions
            dq=query_position.backward(dq.reshape(query_position.forward_plan.head_shape),name='dq')
            dk=key_position.backward(dk.reshape(key_position.forward_plan.head_shape),name='dk')
            p=self.plan
            return (dq.reshape(self.batch_size,p.tokens,p.query_heads,p.dimension),
                    dk.reshape(self.batch_size,p.tokens,p.kv_heads,p.dimension),dv)
        from .dense_query_scaling import apply_bf16_query_phases
        dq=apply_bf16_query_phases(dq.to(torch.bfloat16).transpose(1,2),
            self.contract.query_scale_operations,device=self.device,
            destinations=self.destinations,backward=True)
        return dq,dk.to(torch.bfloat16).transpose(1,2),dv
