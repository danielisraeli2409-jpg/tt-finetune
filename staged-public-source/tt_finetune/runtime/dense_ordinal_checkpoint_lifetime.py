"""Same-input checkpoint replay for explicitly admitted stochastic ordinal blocks.

Selected only with its preupload physical ledger. No new RNG, arithmetic,
parameter refresh, neighbor propagation or replacement of the original output.
This state machine alone grants no numerical, memory or lifecycle acceptance.
"""
from dataclasses import dataclass
from copy import deepcopy

import torch

from tt_finetune.runtime.dense_ordinal_affine_block import OrdinalAffineBlock
from tt_finetune.runtime.dense_ordinal_partial_block import OrdinalPartialAffineBlock
from tt_finetune.runtime.dense_ordinal_mha_attention import DenseOrdinalMHAAttention
from tt_finetune.runtime.dense_ordinal_mqa_attention import DenseOrdinalMQAAttention, OrdinalAttentionCheckpoint
from tt_finetune.runtime.dense_ordinal_probability_tiles import PreparedOrdinalProbability
from tt_finetune.runtime.dense_phased_dropout import PhasedDropoutFrame, PromotedProbabilityDropoutPlan
from tt_finetune.runtime.dense_two_axis_phased_attention import DensePhasedTwoAxisAttention, PhasedAttentionCheckpoint
from tt_finetune.runtime.dense_promoted_lora_projection import PromotedLoRAProjection, Checkpoint
from tt_finetune.runtime.dense_projection import retire_attention_boundary_scratch
from .dense_ordinal_projection_lease import (represented_typed_projection,
    require_expanded_typed_projection,TypedProjectionInputLease)

CONTRACT = 'ordinal_original_forward_inputs_same_stochastic_input_local_checkpoint_v1'


def _tensor_key(value):
    if not isinstance(value, torch.Tensor) or value.requires_grad:
        raise ValueError('ordinal lease requires actual immutable tensor inputs')
    return id(value), value._version, tuple(value.shape), value.dtype, value.device


def _same_tensor_authority(left,right):
    if left is right:return True
    if (left.shape!=right.shape or left.dtype!=right.dtype or left.device!=right.device
            or left.device.type!='xla' or left._version!=right._version):return False
    import torch_xla
    from .segmented_resident_engine import _is_single_device_data_root
    # Existing completed-boundary DATA wrappers are matched by actual XLA
    # TensorID, never value/shape inference or an unrecorded wait(tensor).
    return (int(torch_xla._XLAC._xla_get_tensor_id(left))==int(torch_xla._XLAC._xla_get_tensor_id(right))
        and _is_single_device_data_root(torch_xla._XLAC._get_xla_tensors_text([left]))
        and _is_single_device_data_root(torch_xla._XLAC._get_xla_tensors_text([right])))


def _probability_frame(probability):
    return probability if type(probability) is PhasedDropoutFrame else probability.frame


def _probability_identity(probability):
    if type(probability) is PhasedDropoutFrame:
        return probability.plan, probability.microstep, probability.training
    return deepcopy(probability.provenance())


@dataclass(frozen=True)
class _Lease:
    owner: object
    source: object
    probability: object
    probability_metadata: object
    probability_input: torch.Tensor
    masks: tuple
    projections: tuple
    projection_order: tuple
    typed_projections: tuple
    attention: object
    attention_plan: object
    attention_generation: int
    attention_context: object
    attention_context_pin: object
    norms: tuple
    source_norm_bindings: tuple
    source_norm_affine_pins: tuple
    activation: object
    geometry: tuple
    tensors: tuple


class OrdinalForwardInputLifetime:
    def __init__(self, layers, *, boundary, parameter_validator=None):
        self.layers = tuple(layers)
        if not self.layers or not callable(boundary):
            raise ValueError('ordinal input lifetime requires actual layers and their existing boundary')
        for owner in self.layers:
            affine = type(owner) is OrdinalAffineBlock
            valid_attention = (type(owner) is OrdinalPartialAffineBlock
                               and type(owner.attention) is DenseOrdinalMQAAttention
                or affine and type(owner.attention) is DenseOrdinalMHAAttention
                or affine and type(owner.attention) is DensePhasedTwoAxisAttention
                   and owner.attention.plan.execution is not None)
            roles = {'q', 'kv', 'o', 'up', 'down'} if type(owner) is OrdinalPartialAffineBlock else {'qkv', 'o', 'up', 'down'}
            if (not valid_attention
                    or any(type(p) is not PromotedLoRAProjection and not represented_typed_projection(p)
                        for p in owner.projections.values())
                    or set(owner.projections) != roles
                    or set(owner.norms)|set(getattr(owner,'native_norms',{})) != {'input', 'post'}
                    or set(owner.norms)&set(getattr(owner,'native_norms',{}))):
                raise ValueError('ordinal input lifetime requires a represented typed MQA/MHA block')
        if parameter_validator is not None and not callable(parameter_validator):
            raise ValueError('Typed ordinal parameters need the actual packed lane validator')
        self.parameter_validator=parameter_validator
        self.boundary = boundary
        self.leases = []
        self.parameters = self.parameter_key = self.frame = self.active = None
        self.next_layer = -1
        self.state = 'idle'
        self.failed = False
        self.captured = self.rematerialized = self.completed = self.generations = 0

    def validate_idle(self):
        if (self.failed or self.state not in ('idle', 'done') or self.parameters is not None
                or self.active is not None or any(lease is not None for lease in self.leases)):
            raise RuntimeError('ordinal input leases require a healthy completed optimizer boundary')

    def begin(self, parameters):
        self.validate_idle()
        key = self._parameter_key(parameters)
        if any(owner.pending is not None
                or owner.attention.pending is not None or owner.attention.failed
                or any(p.pending is not None or p._failed for p in owner.projections.values())
                or any(norm.pending is not None or norm._gradients is not None
                    for norm in getattr(owner,'native_norms',{}).values())
                for owner in self.layers):
            raise RuntimeError('ordinal input leases require healthy idle owners and actual packed parameters')
        self.parameters, self.parameter_key = parameters, key
        self.leases, self.frame = [], None
        self.next_layer = len(self.layers)-1
        self.state = 'recording'

    def _parameter_key(self,parameters):
        if self.parameter_validator is None:
            if not isinstance(parameters,torch.Tensor)or parameters.dtype!=torch.bfloat16:
                raise RuntimeError('Ordinal homogeneous input leases require original BF16 parameter authority')
            return _tensor_key(parameters)
        self.parameter_validator(parameters)
        if isinstance(parameters,torch.Tensor):return _tensor_key(parameters)
        if not isinstance(parameters,tuple)or not parameters:
            raise ValueError('Typed ordinal authority must retain its actual tensor or ordered lanes')
        return tuple(_tensor_key(value)for value in parameters)

    def _require_parameters(self):
        if self.failed or self.parameters is None or self._parameter_key(self.parameters) != self.parameter_key:
            raise RuntimeError('ordinal forward-input parameter authority changed')

    @staticmethod
    def _expanded(owner, source, masks):
        owner._check(source)
        probability = masks.get('probability')
        saved, attention = owner.pending, owner.attention
        phase=type(attention) is DensePhasedTwoAxisAttention
        pending=attention.pending
        if phase:
            valid_probability=(type(probability) is PhasedDropoutFrame and probability.training
                and type(probability.plan) is PromotedProbabilityDropoutPlan
                and type(pending) is PhasedAttentionCheckpoint and pending.frame is probability
                and pending.rng_state is not None)
        else:
            valid_probability=(type(probability) is PreparedOrdinalProbability and probability.frame.training
                and type(pending) is OrdinalAttentionCheckpoint and pending.frame==probability.frame
                and pending.input_identity==probability.provenance())
        if (set(masks) != {'probability', 'attention_output', 'mlp_output'}
                or not valid_probability or saved is None
                or saved['attention_generation'] != attention.generation
                or pending.generation != attention.generation
                or attention.failed):
            raise RuntimeError('ordinal expanded checkpoint lost its actual input/generation')
        saved_context=attention._require_context(attention.pending)
        current_context=getattr(attention,'batch_attention_context',None)
        if ((saved_context is None)!=(current_context is None)
                or saved_context is not None and not _same_tensor_authority(saved_context,current_context)):
            raise RuntimeError('Ordinal expanded checkpoint lost its actual compact input')
        for name in ('attention_output', 'mlp_output'):
            owner._check(masks[name])
            if saved['masks'][name] is not masks[name]:
                raise RuntimeError('ordinal expanded checkpoint replaced a real residual mask')
        for norm in getattr(owner,'native_norms',{}).values():
            checkpoint=norm.pending
            if (checkpoint is None or checkpoint.generation!=norm.generation
                    or checkpoint.authority is not norm.authority or norm._gradients is not None):
                raise RuntimeError('Ordinal expanded norm lost the same actual packed generation')
            checkpoint.require_unchanged_runtime_inputs()
        for projection in owner.projections.values():
            if represented_typed_projection(projection):
                require_expanded_typed_projection(projection)
                continue
            p = projection.pending
            if (type(p) is not Checkpoint or p.generation != projection.generation
                    or p.a is not projection.a or p.b is not projection.b or projection._failed):
                raise RuntimeError('ordinal expanded projection lost its exact current parameter generation')

    def capture(self, owner, source, masks, *, completed_boundary):
        self._require_parameters()
        index = len(self.leases)
        if (completed_boundary is not True or self.state != 'recording'
                or index >= len(self.layers) or self.layers[index] is not owner):
            raise RuntimeError('ordinal capture requires its completed original layer in forward order')
        self._expanded(owner, source, masks)
        probability = masks['probability']
        frame=_probability_frame(probability)
        if self.frame is not None and self.frame != frame:
            raise RuntimeError('ordinal capture cannot mix original stochastic microsteps')
        projections = tuple((role, p, p.generation, p.a, p.b, p.weight, p.bias)
            for role, p in owner.projections.items()if type(p)is PromotedLoRAProjection)
        typed=tuple((role,TypedProjectionInputLease.capture(p,completed_boundary=True))
            for role,p in owner.projections.items()if represented_typed_projection(p))
        norms = tuple((role, *values) for role, values in owner.norms.items())
        source_norm_pins=tuple((role,norm,norm.retain_completed_affine_generation(completed_boundary=True))
            for role,norm in getattr(owner,'native_norms',{}).items())
        source_norms=tuple((role,norm,norm.generation,norm.authority,tuple(norm.current.items()),
            norm.parameter_names,norm.input_dtype,norm.input_shape)
            for role,norm in getattr(owner,'native_norms',{}).items())
        probability_input = (owner.attention.retain_completed_probability(probability)
                             if type(probability) is PhasedDropoutFrame else probability.pages)
        tensors = [source, probability_input, masks['attention_output'], masks['mlp_output']]
        attention_context=owner.attention.pending.attention_context
        if attention_context is not None:tensors.append(attention_context)
        context_pin=owner.attention.retain_completed_attention_context(completed_boundary=True)
        tensors += [v for _, _, _, a, b, weight, bias in projections
            for v in (a, b, weight, bias) if v is not None]
        tensors += [v for _,lease in typed for v in lease.tensors]
        tensors += [v for _, weight, bias in norms for v in (weight, bias)]
        tensors += [value for _,norm,_,_,current,_,_,_ in source_norms for _,value in current]
        lease = _Lease(owner, source, probability, _probability_identity(probability),probability_input,
            tuple((name, masks[name]) for name in ('attention_output', 'mlp_output')),
            projections,tuple(owner.projections),typed,owner.attention, owner.attention.plan, owner.attention.generation,
            attention_context,context_pin,norms,source_norms,source_norm_pins,getattr(owner, 'activation', None),
            (owner.batch_size, owner.tokens, owner.hidden, owner.dimension, owner.epsilon, owner.device),
            tuple((v, _tensor_key(v)) for v in tensors))
        # Every dropped value was already completed at the original layer
        # boundary. Preserve generations, all cache roots and original inputs.
        if source_norms:
            owner.suspend_source_norm_checkpoints(completed_boundary=True)
        for _,projection in typed:projection.suspend(completed_boundary=True)
        owner.attention.pending = None
        for projection in owner.projections.values():
            projection.pending = None
        owner.pending = None
        self.leases.append(lease)
        self.frame = frame
        self.captured += 1

    def _require_lease(self, owner, *, expanded, consumed_norms=False):
        self._require_parameters()
        if (self.next_layer < 0 or self.next_layer >= len(self.leases)
                or self.layers[self.next_layer] is not owner):
            raise RuntimeError('ordinal replay must follow reverse layer order')
        lease = self.leases[self.next_layer]
        if (lease is None or lease.owner is not owner or lease.attention is not owner.attention
                or lease.attention_plan is not owner.attention.plan or owner.attention.failed
                or owner.attention.generation != lease.attention_generation + int(expanded)
                or getattr(owner, 'activation', None) is not lease.activation
                or (owner.batch_size, owner.tokens, owner.hidden, owner.dimension, owner.epsilon, owner.device) != lease.geometry
                or _probability_identity(lease.probability) != lease.probability_metadata
                or any(_tensor_key(v) != key for v, key in lease.tensors)
                or tuple(owner.projections) != lease.projection_order
                or tuple(owner.norms) != tuple(row[0] for row in lease.norms)
                or tuple(getattr(owner,'native_norms',{})) != tuple(row[0]for row in lease.source_norm_bindings)):
            raise RuntimeError('ordinal replay lost its actual immutable inputs or owners')
        lease.attention_context_pin.require_current()
        if (owner.attention._compact_context_input_pin is not lease.attention_context_pin
                or getattr(owner.attention,'batch_attention_context',None)is not lease.attention_context):
            raise RuntimeError('Ordinal replay lost its exact completed compact input generation')
        if type(lease.probability) is PhasedDropoutFrame:
            owner.attention.require_retained_probability(lease.probability,lease.probability_input)
            if expanded and not consumed_norms and owner.attention.pending.rng_state is not lease.probability_input:
                raise RuntimeError('Ordinal replay regenerated its completed phased probability input')
        for role, p, generation, a, b, weight, bias in lease.projections:
            if (owner.projections[role] is not p or p.generation != generation or p.a is not a
                    or p.b is not b or p.weight is not weight or p.bias is not bias or p._failed):
                raise RuntimeError('ordinal replay cannot refresh or substitute projection parameters')
        for role,projection in lease.typed_projections:
            projection.require_current(owner.projections[role],expanded=(expanded and not consumed_norms))
        for role, weight, bias in lease.norms:
            if owner.norms[role][0] is not weight or owner.norms[role][1] is not bias:
                raise RuntimeError('ordinal replay cannot substitute normalization parameters')
        for role,norm,pin in lease.source_norm_affine_pins:
            if owner.native_norms.get(role)is not norm or pin.owner is not norm:
                raise RuntimeError('Ordinal replay substituted its completed affine owner')
            pin.require_current()
        for role,norm,generation,authority,current,names,dtype,shape in lease.source_norm_bindings:
            if (owner.native_norms[role]is not norm or norm.generation!=generation
                    or norm.authority is not authority or norm.parameter_names!=names
                    or norm.input_dtype!=dtype or norm.input_shape!=shape
                    or tuple(norm.current)!=tuple(name for name,_ in current)
                    or any(not _same_tensor_authority(norm.current[name],value)for name,value in current)
                    or norm._gradients is not None):
                raise RuntimeError('Ordinal replay cannot refresh/substitute a trainable source norm generation')
            if expanded and not consumed_norms:
                if (norm.pending is None or norm.pending.authority is not authority
                        or norm.pending.generation!=generation):
                    raise RuntimeError('Ordinal replay lost its actual rematerialized norm checkpoint')
                norm.pending.require_unchanged_runtime_inputs()
            elif norm.pending is not None:
                raise RuntimeError('Ordinal replay cannot retain a suspended expanded norm graph')
        return lease

    def finish(self):
        self._require_parameters()
        if (self.state != 'recording' or len(self.leases) != len(self.layers)
                or any(owner.pending is not None or owner.attention.pending is not None
                    or any(p.pending is not None for p in owner.projections.values())
                    or any(norm.pending is not None or norm._gradients is not None
                        for norm in getattr(owner,'native_norms',{}).values())for owner in self.layers)):
            raise RuntimeError('ordinal forward-input recording is incomplete')
        self.state = 'ready'

    @torch.no_grad()
    def rematerialize(self, owner):
        if self.state != 'ready' or self.active is not None:
            raise RuntimeError('ordinal replay requires one unconsumed local backward')
        lease = self._require_lease(owner, expanded=False)
        if (owner.pending is not None or owner.attention.pending is not None
                or any(p.pending is not None for p in owner.projections.values())):
            raise RuntimeError('ordinal replay cannot overwrite expanded forward state')
        try:
            masks = dict(lease.masks, probability=lease.probability)
            output = owner.forward(lease.source, masks, save_backward=True)
            output, = retire_attention_boundary_scratch((owner.attention,),
                boundary=self.boundary, extra=(output,))
            # Only its checkpoint is authoritative for the upcoming local
            # backward. Never replace the original forward/head output.
            del output
            self._require_lease(owner, expanded=True)
            self._expanded(owner, lease.source, masks)
            self.active = lease
            self.state = 'backward'
            self.rematerialized += 1
        except Exception:
            self.failed = True
            raise

    def consume(self, owner, *, completed_boundary):
        if self.state != 'backward' or completed_boundary is not True:
            raise RuntimeError('ordinal consume requires the completed actual local backward')
        lease = self._require_lease(owner, expanded=True,consumed_norms=True)
        if (self.active is not lease or owner.pending is not None or owner.attention.pending is not None
                or any(p.pending is not None for p in owner.projections.values())):
            raise RuntimeError('ordinal backward did not consume its current expanded checkpoint')
        for _,norm,pin in lease.source_norm_affine_pins:
            norm.release_completed_affine_generation(pin,completed_boundary=True)
        owner.attention.release_completed_attention_context(lease.attention_context_pin,completed_boundary=True)
        if type(lease.probability) is PhasedDropoutFrame:
            owner.attention.release_retained_probability(lease.probability,lease.probability_input)
        self.leases[self.next_layer] = None
        self.next_layer -= 1
        self.active = None
        self.completed += 1
        self.state = 'ready'
        if self.next_layer < 0:
            self.parameters = self.parameter_key = self.frame = None
            self.state = 'done'
            self.generations += 1

    def provenance(self):
        result = dict(contract=CONTRACT, state=self.state, failed=self.failed, captured_original_forward_inputs=self.captured, local_rematerializations=self.rematerialized, completed_local_backwards=self.completed, completed_backward_generations=self.generations, retained_original_forward_inputs=sum((lease is not None for lease in self.leases)), active_expanded_checkpoint_layers=int(self.active is not None), same_actual_original_probability_inputs=True, new_RNG_draws_for_replay=0, original_forward_output_NOT_replaced=True, parameter_refresh_during_replay=False, numerical_or_lifecycle_accepted=False, actual_physical_peak='UNKNOWN')
        typed=[p for owner in self.layers for p in owner.projections.values()if represented_typed_projection(p)]
        if typed:
            result.update(actual_typed_expression_projection_owners=len(typed),
                typed_projection_lifetime='actual_expression_roots_parameters_coefficient_frame_completed_local_checkpoint_v1',
                typed_projection_checkpoint_or_rng_regeneration=False)
        bindings = [(p, getattr(p, 'projection_cache_leaf_boundary', None)) for owner in self.layers
            for p in owner.projections.values()if type(p)is PromotedLoRAProjection]
        if any((boundary is not None for _, boundary in bindings)):
            from .projection_cache_leaf import ProjectionCacheLeafBoundary
            if any((type(boundary) is not ProjectionCacheLeafBoundary or p.boundary is not boundary for p, boundary in bindings)):
                raise RuntimeError('ordinal projection cache boundary authority changed')
            result.update(projection_cache_leaf_boundaries_selected=True, actual_projection_cache_leaf_boundary_owners=len(bindings), actual_completed_projection_cache_leaf_joins=sum((boundary.completed_joins for _, boundary in bindings)), all_physical_projection_destination_banks_preserved=True, cache_release_or_storage_donation=False)
        return result
