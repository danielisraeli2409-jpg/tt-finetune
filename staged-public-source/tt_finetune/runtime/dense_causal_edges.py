"""Canonical dense model edges reusing the accepted causal loss.

No model-path guesses. Other positional/embedding/global projection semantics
must acquire actual owners before admission, not be silently discarded.
An explicit observed input plan owns positional arithmetic outside the decoder.
This remains experimental and does not extend public native admission.
"""
from dataclasses import dataclass

import torch

from .causal_lm import CausalLMHostEdges
from .dense_input_edges import (DenseInputEdgePlan, validate_dense_input_numerical_contract,
    validate_native_input_affine_contract)


def _validate_input_plan(canonical,input_plan):
    if not isinstance(input_plan,DenseInputEdgePlan) or input_plan.hidden_size!=canonical.architecture.hidden_size:
        raise ValueError('observed input plan must match the actual canonical hidden geometry')
    tables=[weight for _path,weight,indices in input_plan.lookups if indices is None]
    if (len(tables)!=1 or tables[0].shape!=canonical.embedding_weight.shape
            or tables[0].untyped_storage().data_ptr()!=canonical.embedding_weight.untyped_storage().data_ptr()
            or tables[0].storage_offset()!=canonical.embedding_weight.storage_offset()
            or tables[0].stride()!=canonical.embedding_weight.stride()):
        raise ValueError('observed input plan does not own this canonical token table')


def dense_causal_host_edges(canonical,*,ignored_index=-100,input_plan=None,output_contract=None):
    d = canonical.architecture
    norm = canonical.final_norm
    if input_plan is not None:
        _validate_input_plan(canonical,input_plan)
    native_norm=norm is not None and (norm.weight is None or norm.native_caller is not None)
    if native_norm:
        from .dense_native_layer_norm import validate_native_norm_state
        validate_native_norm_state(norm,hidden_width=d.hidden_size)
    if ((input_plan is None and (not d.rope.uses_rope or d.embedding_scale != 1.0)) or canonical.global_projections
            or norm is None or (canonical.lm_head_bias is not None and output_contract is None)
            or canonical.embedding_weight.shape[1] != d.hidden_size
            or canonical.lm_head_weight.shape[1] != d.hidden_size
            or (not native_norm and norm.weight.shape != (d.hidden_size,))):
        raise ValueError('dense causal edge semantics are not fully represented by this candidate')
    head = canonical.lm_head_weight
    edge_type=CausalLMHostEdges
    norm_arguments={}
    if native_norm:
        from .dense_native_norm_causal_edges import DenseNativeNormHostEdges
        edge_type=DenseNativeNormHostEdges
        norm_arguments=dict(native_caller=norm.native_caller)
    output=edge_type(embedding_weight=canonical.embedding_weight,final_norm_weight=norm.weight,
        lm_head_weight=head,lm_head_weight_t=head.T.contiguous(),final_norm_epsilon=norm.epsilon,
        ignored_index=ignored_index,final_norm_kind=norm.kind,final_norm_bias=norm.bias,**norm_arguments)
    if output_contract is not None:
        from .dense_softcap_causal_edges import DenseSoftcapHostEdges,DenseSoftcapOutputContract
        from .dense_scalar_causal_edges import DenseScalarHostEdges,DenseScalarOutputContract,DensePlainOutputContract
        from .dense_functional_tied_output import DenseFunctionalTiedOutputContract
        functional=(isinstance(output_contract,DenseFunctionalTiedOutputContract)
            or isinstance(output_contract,tuple) and bool(output_contract)
            and all(isinstance(value,DenseFunctionalTiedOutputContract) for value in output_contract))
        if functional:
            from .dense_functional_tied_causal_edges import (
                DenseFunctionalTiedHostEdges,validate_functional_output_contracts)
            output=DenseFunctionalTiedHostEdges(output,
                validate_functional_output_contracts(canonical,output_contract,ignored_index=ignored_index))
        elif isinstance(output_contract,DensePlainOutputContract):
            if (canonical.lm_head_bias is not None or head.dtype!=torch.bfloat16 or head.requires_grad
                    or (output_contract.hidden_features,output_contract.vocabulary_size)!=(d.hidden_size,head.shape[0])):
                raise ValueError('plain causal edges differ from actual frozen output observation')
            # The actual caller has no outer phase. Retain the existing norm,
            # head and causal-loss owner without adding arithmetic or a wrapper.
        elif isinstance(output_contract,DenseScalarOutputContract):
            if (canonical.lm_head_bias is not None or head.dtype!=torch.bfloat16 or head.requires_grad
                    or (output_contract.hidden_features,output_contract.vocabulary_size)!=(d.hidden_size,head.shape[0])):
                raise ValueError('scalar causal edges differ from actual frozen bias-free output observation')
            output=DenseScalarHostEdges(output,output_contract)
        elif isinstance(output_contract,DenseSoftcapOutputContract):
            if (canonical.lm_head_bias is not None or head.dtype!=torch.bfloat16 or head.requires_grad
                    or (output_contract.hidden_features,output_contract.vocabulary_size)!=(d.hidden_size,head.shape[0])):
                raise ValueError('softcap causal edges differ from actual frozen bias-free output observation')
            output=DenseSoftcapHostEdges(output,output_contract)
        else:
            from .dense_biased_causal_edges import DenseBiasedHostEdges,DenseBiasedOutputContract,_sha
            bias=canonical.lm_head_bias
            if (not isinstance(output_contract,DenseBiasedOutputContract) or bias is None
                    or (output_contract.hidden_features,output_contract.vocabulary_size)!=(d.hidden_size,head.shape[0])
                    or output_contract.output_dtype not in (torch.bfloat16,torch.float32)
                    or bias.shape!=(head.shape[0],) or bias.dtype!=torch.bfloat16 or bias.device.type!='cpu'
                    or bias.requires_grad or output_contract.bias_sha256!=_sha(bias)):
                raise ValueError('biased causal edges differ from actual frozen output observation')
            output=DenseBiasedHostEdges(output,bias,output_contract)
    return output if input_plan is None else DenseCausalHostEdges(output,input_plan)


@dataclass(frozen=True)
class DenseCausalHostEdges:
    output_edges: CausalLMHostEdges
    input_plan: DenseInputEdgePlan

    def to(self,device,*,dropout_controller=None,numerical_contract=None,native_affine_contract=None,
            output_upload_contract=None):
        validate_dense_input_numerical_contract(numerical_contract)
        validate_native_input_affine_contract(native_affine_contract)
        options={} if output_upload_contract is None else dict(output_upload_contract=output_upload_contract)
        return DenseCausalDeviceEdges(self.output_edges.to(device,**options),
                                     self.input_plan.to(device,dropout_controller=dropout_controller,
                                         numerical_contract=numerical_contract,
                                         **(dict(native_affine_contract=native_affine_contract)
                                            if native_affine_contract is not None else {})))


class _DenseCausalOutputInterface:
    """Public loss/evaluation interface without host positional arithmetic."""

    @property
    def supports_dynamic_position_ids(self):
        plan=getattr(getattr(self,'input_edges',None),'plan',None)
        plans=(plan,) if plan is not None else tuple(getattr(getattr(self,'host',None),'plans',{}).values())
        return bool(plans) and all(bool(getattr(item,'position_lookups',())) for item in plans)

    @property
    def ignored_index(self):
        return self.output_edges.ignored_index

    @property
    def vocabulary_size(self):
        return self.output_edges.vocabulary_size

    @property
    def lm_head_weight(self):
        return self.output_edges.lm_head_weight

    def final_norm(self,hidden):
        return self.output_edges.final_norm(hidden)

    def project_logits(self,hidden):
        if hasattr(self.output_edges,'project_logits'):
            return self.output_edges.project_logits(hidden)
        return torch.nn.functional.linear(self.output_edges.final_norm(hidden),self.output_edges.lm_head_weight)

    def prepare_initial_hidden(self,input_ids,*,training=True,position_ids=None):
        # IDs stay on the host for frozen token lookup; only the input owner
        # performs device positional/norm arithmetic. Never call embed_host.
        return self.embed(input_ids,training=training,**(dict(position_ids=position_ids) if position_ids is not None else {}))


@dataclass(frozen=True)
class DenseCausalDeviceEdges(_DenseCausalOutputInterface):
    output_edges: object
    input_edges: object

    def embed(self,input_ids,*,training=True,position_ids=None):
        return self.input_edges.embed(input_ids,training=training,**(dict(position_ids=position_ids) if position_ids is not None else {}))

    def loss_and_top_gradient(self,*args,**kwargs):
        # Final norm/head/loss arithmetic is the existing explicit contract;
        # positional input ownership does not alter loss or optimizer math.
        return self.output_edges.loss_and_top_gradient(*args,**kwargs)


def dense_bucketed_causal_host_edges(canonical,model,*,sequence_buckets,initial_sequence,ignored_index=-100,
                                    dropout_namespace=None,output_contract=None,batch_size=1):
    """Build one frozen output edge and lazy actual-S input plans (candidate)."""
    buckets=tuple(sorted(set(sequence_buckets)))
    if (not buckets or any(isinstance(s,bool) or not isinstance(s,int) or s<=0 or s%32 for s in buckets)
            or isinstance(initial_sequence,bool) or not isinstance(initial_sequence,int)
            or initial_sequence not in buckets):
        raise ValueError('causal input buckets require an actual initial tiled B1 geometry')
    from .dense_input_edges import observe_dense_input_edges
    first=observe_dense_input_edges(model,canonical,sequence_length=initial_sequence,dropout_namespace=dropout_namespace,
        **(dict(batch_size=batch_size) if batch_size != 1 else {}))
    if output_contract is None and canonical.lm_head_bias is not None:
        from .dense_biased_causal_edges import observe_dense_biased_output
        output_contract=observe_dense_biased_output(model,canonical,dropout_namespace=dropout_namespace)
    edges=dense_causal_host_edges(canonical,input_plan=first,ignored_index=ignored_index,output_contract=output_contract)
    return DenseBucketedCausalHostEdges(canonical,model,buckets,edges.output_edges,{initial_sequence:first},dropout_namespace)


@dataclass
class DenseBucketedCausalHostEdges:
    canonical: object
    model: object
    sequence_buckets: tuple
    output_edges: CausalLMHostEdges
    plans: dict
    dropout_namespace: str | None = None

    def plan_for(self,sequence,*,batch_size=None):
        initial=next(iter(self.plans.values()))
        batch_size=initial.batch_size if batch_size is None else batch_size
        if isinstance(sequence,bool) or not isinstance(sequence,int) or sequence not in self.sequence_buckets:
            raise ValueError('causal physical sequence is not in the selected bucket plan')
        if type(batch_size)is not int or not 0<batch_size<=initial.batch_size:
            raise ValueError('causal physical batch is outside the selected input plan')
        key=sequence if batch_size==initial.batch_size else(batch_size,sequence)
        if key not in self.plans:
            from .dense_input_edges import observe_dense_input_edges
            plan=observe_dense_input_edges(self.model,self.canonical,sequence_length=sequence,
                dropout_namespace=self.dropout_namespace,
                **(dict(batch_size=batch_size)if batch_size!=1 else {}))
            _validate_input_plan(self.canonical,plan)
            initial=next(iter(self.plans.values()))
            if plan.dropout_sites!=initial.dropout_sites:
                raise ValueError('input dropout consumer contract changes across physical buckets')
            self.plans[key]=plan
        return self.plans[key]

    def to(self,device,*,dropout_controller=None,numerical_contract=None,native_affine_contract=None,
            output_upload_contract=None):
        validate_dense_input_numerical_contract(numerical_contract)
        validate_native_input_affine_contract(native_affine_contract)
        # Head/transposed head/finalnorm are transferred ONCE. Each input
        # geometry gets only its immutable positional values and norm vectors.
        options={} if output_upload_contract is None else dict(output_upload_contract=output_upload_contract)
        return DenseBucketedCausalDeviceEdges(self,self.output_edges.to(device,**options),torch.device(device),{},
            dropout_controller,numerical_contract,native_affine_contract)


@dataclass
class DenseBucketedCausalDeviceEdges(_DenseCausalOutputInterface):
    host: DenseBucketedCausalHostEdges
    output_edges: object
    device: torch.device
    inputs: dict
    dropout_controller: object | None = None
    numerical_contract: str | None = None
    native_affine_contract: str | None = None

    def prepare_geometry(self,batch_size,sequence,*,materialize_frozen=False):
        """Construct the actual input owner before a device-owned schedule.

        This prepares frozen operands only; no dummy batch, forward, RNG or
        optimizer update is executed. Numerical input arithmetic stays in embed.
        """
        plan=self.host.plan_for(sequence,batch_size=batch_size)
        key=sequence if batch_size==next(iter(self.host.plans.values())).batch_size else(batch_size,sequence)
        if key not in self.inputs:
            self.inputs[key]=plan.to(self.device,dropout_controller=self.dropout_controller,
                numerical_contract=self.numerical_contract,
                **(dict(native_affine_contract=self.native_affine_contract)
                   if self.native_affine_contract is not None else {}))
        if materialize_frozen and self.device.type=='xla':
            from dataclasses import replace
            from .segmented_resident_engine import _device_data_leaves
            owner=self.inputs[key];fixed=owner.fixed_lookups
            values=[value for value in fixed if value is not None]
            if values:
                prepared=iter(_device_data_leaves(tuple(values),allow_materialized_aliases=True))
                self.inputs[key]=replace(owner,fixed_lookups=tuple(None if value is None else next(prepared)for value in fixed))
        return self.inputs[key]

    def embed(self,input_ids,*,training=True,position_ids=None):
        if (input_ids.device.type!='cpu' or input_ids.dtype!=torch.long or input_ids.ndim!=2
                or not 0<input_ids.shape[0]<=next(iter(self.host.plans.values())).batch_size):
            raise ValueError('bucketed causal input requires actual CPU int64 batch geometry')
        owner=self.prepare_geometry(int(input_ids.shape[0]),int(input_ids.shape[1]))
        return owner.embed(input_ids,training=training,**(dict(position_ids=position_ids)if position_ids is not None else {}))

    def bind_execution_geometry(self,engine):
        binding=getattr(self.output_edges,'compiled_replay_binding',None)
        if binding:
            owner=getattr(engine,'compiled_replay_owner',None)
            if owner is not binding.get('owner'):
                self.output_edges.select_geometry_replay(owner)

    def loss_and_top_gradient(self,*args,**kwargs):
        return self.output_edges.loss_and_top_gradient(*args,**kwargs)
