"""Public-path adapter for actual original-ordinal compact partial-MQA.

No model names, extra optimizer, decoder autograd or alternate stochastic
contract. Legacy engine/block/source arithmetic remains unchanged.
"""
import math

import torch

from .dense_promoted_partial_chain import PromotedPartialLayerChain
from .dense_promoted_chain import ROLE
from .dense_promoted_engine import PromotedTrainingEngine, _InputLifetime
from .dense_promoted_stochastic_inputs import (StochasticInputStager, frozen_promoted_lookup,
                                                 symbolic_ordinal_linear_inputs)
from .dense_promoted_dropout import OrdinalFP32DropoutController
from .dense_phased_dropout import PhasedDropoutController,PhasedDropoutFrame,PromotedProbabilityDropoutPlan
from .training_dropout import DropoutMaskController
from .dense_ordinal_probability_tiles import prepare_ordinal_probability
from .dense_ordinal_mqa_attention import OrdinalMQAPlan, DenseOrdinalMQAAttention, COMPACT
from .dense_ordinal_partial_block import OrdinalPartialAffineBlock
from .dense_projection import retire_attention_boundary_scratch
from .segmented_resident_engine import building_symbolic_streamed_graph


def linear_stochastic_inputs(controller, sequence, probability_paths, *, training):
    """Skip BEFORE allocation; original full ordinals and literal input math.

    The unchanged controller still owns checkpoint identity and advancement.
    Never enumerate a filtered list when deriving the original site seed.
    """
    if type(controller) is not OrdinalFP32DropoutController or type(training) is not bool:
        raise ValueError('bounded inputs require the actual original ordinal controller')
    rows = controller.sites_by_sequence[sequence]
    excluded = frozenset(probability_paths)
    actual = {row['path'] for row in rows if len(row['shape']) == 4
        and type(row['shape'][0]) is int and row['shape'][0] > 0
        and row['shape'][-2:] == (sequence, sequence)}
    if excluded != actual:
        raise ValueError('bounded inputs must exclude exactly the actual probability consumers')
    frame = controller.frame(training=training)
    def generate():
        for index, row in enumerate(rows):
            if controller.microstep != frame.microstep:
                raise RuntimeError('ordinal counter changed during linear input generation')
            if row['path'] in excluded:
                continue
            if frame.training:
                generator = torch.Generator().manual_seed(DropoutMaskController._seed_for(controller, index))
                keep = torch.rand(row['shape'], generator=generator, dtype=torch.float32) >= row['probability']
                value = keep.to(dtype=torch.float32) / (1.0 - row['probability'])
            else:
                value = torch.ones(row['shape'], dtype=torch.float32)
            yield row['path'], value
    return generate()


class OrdinalPartialLayerChain(PromotedPartialLayerChain):
    actual_batch_owned = True
    def __init__(self, packed, profile, **kwargs):
        if (getattr(profile, 'attention_memory_policy', None) != COMPACT
                or getattr(profile, 'batch_size', 1) != packed.shape.batch_size):
            raise ValueError('compact chain needs its actual selected ordinal profile/resource accounting')
        super().__init__(packed, profile, **kwargs)
        from .ordinal_checkpoint_storage import (
            selected_ordinal_checkpoint_storage, EXPANDED, FORWARD_INPUTS, CONTRACT)
        memory=getattr(profile,'memory',{})
        storage=memory.get('selected_ordinal_checkpoint_storage',EXPANDED)
        if storage!=selected_ordinal_checkpoint_storage():
            raise ValueError('ordinal checkpoint storage changed after physical admission')
        self.forward_input_lifetime=None
        if storage==FORWARD_INPUTS:
            if (memory.get('checkpoint_memory_contract')!=CONTRACT
                    or memory.get('all_layer_checkpoints_retained') is not False
                    or not all(memory.get(key) is True for key in (
                        'all_original_layer_input_leases_retained',
                        'same_actual_prepared_probability_inputs_retained',
                        'one_complete_active_expanded_checkpoint_RESERVED',
                        'all_projection_destinations_and_loss_planes_maps_preserved'))):
                raise ValueError('ordinal forward-input lifetime needs its actual preupload physical ledger')
            from .dense_ordinal_checkpoint_lifetime import OrdinalForwardInputLifetime
            self.forward_input_lifetime=OrdinalForwardInputLifetime(self.layers,boundary=self._boundary,
                parameter_validator=((lambda values: self.packed.validate_lanes(values,planes=1))
                    if self.packed.abi_version=='plural_typed_matrix_parameters_v1'else
                    self._validate_typed_parameter_plane
                    if self.packed.abi_version=='typed_matrix_parameters_v1'else None))
            from .projection_cache_leaf import bind_projection_cache_leaf_boundary
            for owner in self.layers:
                for projection in owner.projections.values():
                    from .dense_ordinal_projection_lease import represented_typed_projection
                    if not represented_typed_projection(projection):
                        bind_projection_cache_leaf_boundary(projection)

    def _validate_typed_parameter_plane(self,values):
        # The actual homogeneous typed packing ABI supplies these immutable
        # metadata. Do not reconstruct logical tensors just to validate a
        # lease: that would introduce unused XLA reshape/index expressions.
        expected=self.packed.trainable_pages
        if (not isinstance(values,torch.Tensor)or values.requires_grad
                or values.shape!=expected.shape or values.dtype!=expected.dtype
                or values.device!=self.device or values.stride()!=expected.stride()):
            raise ValueError('Ordinal typed lease differs from its actual packed parameter plane')
        return values.device

    def _prepare_attention_inputs(self, tokens):
        # Profile already verifies the COMPLETE actual causal table and finite
        # FP32 where + BF16 positive-zero/min ADD grammar. No device mask.
        self.allowed = self.additive = None

    def _build_block(self, projections, norms, *, tokens, index, destinations, descriptor):
        found = [(ordinal, row) for ordinal, row in enumerate(self.profile.sites_by_sequence[tokens])
            if row['layer'] == index and row['role'] == 'probability']
        (ordinal, site), = found
        if tuple(site['shape']) != (self.packed.shape.batch_size, descriptor.attention_heads, tokens, tokens):
            raise ValueError('ordinal attention consumer differs from actual decoder geometry')
        phases = self.profile.layer_observations[index]['attention']['score_scale_operations']
        expected = float(torch.tensor(math.sqrt(descriptor.head_dimension), dtype=torch.float32))
        if tuple(tuple(v) for v in phases) != (('div', expected, 'torch.float32'),):
            raise ValueError('ordinal block requires the actual qualified FP32 tensor divisor')
        attention = DenseOrdinalMQAAttention(OrdinalMQAPlan(descriptor.attention_heads, tokens,
            descriptor.head_dimension, site['probability'], phases[0][1], site['path'], ordinal,
            batch_size=self.packed.shape.batch_size),
            device=self.device, destinations=destinations.scoped('ordinal_attention'), boundary=self._boundary)
        return OrdinalPartialAffineBlock(projections, norms, tokens=tokens,
            query_heads=descriptor.attention_heads, head_dimension=descriptor.head_dimension,
            epsilon=self.packed.canonical.layers[index].input_norm.epsilon,
            boundary=self._boundary, attention=attention, activation=self.profile.activation_plans[index],
            destinations=destinations)

    @torch.no_grad()
    def forward_hidden(self, hidden, current_parameters, masks, *, save_backward=True,
                       stochastic_frame=None,probability_frame=None):
        if self._failed or self._pending or type(save_backward) is not bool:
            raise RuntimeError('ordinal chain requires a healthy idle generation')
        tokens, width = self.packed.shape.sequence_length, self.packed.shape.hidden_features
        if hidden.shape != (self.packed.shape.batch_size, tokens, width) or hidden.dtype != torch.float32 or hidden.device != self.device:
            raise ValueError('ordinal chain requires actual B FP32 physical hidden geometry')
        plans=getattr(self.profile,'promoted_probability_plans',None)
        if (probability_frame is not None)!=(plans is not None):
            raise ValueError('ordinal decoder probability ownership differs from its prepared profile')
        if probability_frame is not None and (type(probability_frame) is not PhasedDropoutFrame
                or probability_frame.plan is not plans[tokens] or not probability_frame.training):
            raise ValueError('ordinal decoder received a different phased probability generation')
        self._pending = save_backward
        try:
            if self.forward_input_lifetime is not None and save_backward:
                self.forward_input_lifetime.begin(current_parameters)
            logical = self.packed.logical_state(current_parameters)
            for layer, block, slots in zip(self.packed.canonical.layers, self.layers, self.sites, strict=True):
                self._refresh_projections(layer,block,logical,masks,stochastic_frame)
                block.refresh_source_norms(logical,save_backward=save_backward)
                layer_input=hidden
                layer_masks={role: masks[path] for role, path in slots.items()}
                if probability_frame is not None:
                    if 'probability' in layer_masks:
                        raise ValueError('a probability site cannot have both lifted and functional RNG inputs')
                    layer_masks['probability']=probability_frame
                hidden = block.forward(layer_input, layer_masks, save_backward=save_backward)
                hidden, = retire_attention_boundary_scratch((block.attention,), boundary=self._boundary, extra=(hidden,))
                if self.forward_input_lifetime is not None and save_backward:
                    self.forward_input_lifetime.capture(block,layer_input,layer_masks,completed_boundary=True)
                del layer_input,layer_masks
                self.owner_ids.update(block.attention.owner_ids)
                if not save_backward:
                    block.pending = None
                    for projection in block.projections.values():
                        projection.pending = None
            if self.forward_input_lifetime is not None and save_backward:
                self.forward_input_lifetime.finish()
            return hidden
        except Exception:
            self._failed = True
            raise

    @torch.no_grad()
    def backward_raw(self, top):
        if self._failed or not self._pending:
            raise RuntimeError('ordinal backward requires its healthy saved forward')
        try:
            gradient = top.reshape(self.packed.shape.batch_size,
                self.packed.shape.sequence_length, self.packed.shape.hidden_features)
            named = {}
            for layer, block in reversed(tuple(zip(self.packed.canonical.layers, self.layers, strict=True))):
                if self.forward_input_lifetime is not None:
                    self.forward_input_lifetime.rematerialize(block)
                gradient, values = block.backward(gradient)
                norm_gradients=block.take_source_norm_gradients()if getattr(block,'native_norms',{})else{}
                names = tuple(values)
                norm_names=tuple(norm_gradients)
                leaves = retire_attention_boundary_scratch((block.attention,), boundary=self._boundary,
                    extra=(gradient,)+tuple(t for name in names for t in values[name])+tuple(norm_gradients.values()))
                gradient, *leaves = leaves
                cursor=0;rebound={}
                for name in names:
                    count=len(values[name]);rebound[name]=tuple(leaves[cursor:cursor+count]);cursor+=count
                norm_gradients=dict(zip(norm_names,leaves[cursor:],strict=True))
                assert cursor+len(norm_names)==len(leaves)
                values=rebound
                self.owner_ids.update(block.attention.owner_ids)
                if self.forward_input_lifetime is not None:
                    self.forward_input_lifetime.consume(block,completed_boundary=True)
                for role in self.projection_roles:
                    p = layer.projection(role)
                    from .dense_joint_stochastic import projection_parameter_names
                    names=projection_parameter_names(p)
                    local=dict(zip(names,values[ROLE.get(role,role)],strict=True))
                    if named.keys()&local.keys():raise ValueError('Ordinal chain produced duplicate projection gradients')
                    named.update(local)
                if named.keys()&norm_gradients.keys():raise ValueError('Ordinal chain produced duplicate norm gradients')
                named.update(norm_gradients)
            edges=getattr(self,'global_edges',None)
            arena=(self.packed.pack_logical_gradients(named)if edges is None else
                edges.merge_backward(named,gradient))
            arena, = self._boundary((arena,))
            self._pending = False
            return arena, gradient.reshape(-1, gradient.shape[-1])
        except Exception:
            self._failed = True
            raise


class OrdinalPartialTrainingEngine(PromotedTrainingEngine):
    chain_class = OrdinalPartialLayerChain

    def __init__(self, *args, chain_type=None, **kwargs):
        if chain_type not in (None, self.chain_class):
            raise ValueError('ordinal engine cannot substitute a different attention chain')
        super().__init__(*args, chain_type=self.chain_class, **kwargs)

    def promoted_probability_identity(self, sequence):
        plans=getattr(self.profile,'promoted_probability_plans',None)
        if plans is None:return None
        plan=plans.get(sequence)
        if (type(plan) is not PromotedProbabilityDropoutPlan or
                len(plan.sites)!=len(self.packed.canonical.layers)
                or (self.packed.shape.batch_size,sequence)!=plan.sites[0].shape[::2]):
            raise ValueError('promoted probability needs its actual whole stacked geometry')
        return PhasedDropoutController(plan,model_seed=self.dropout_controller.config_seed).provenance()

    def prepare_stochastic_input_lifetime(self,sequence,*,training=True):
        self.validate_input_mode(training=training)
        if (type(training)is not bool or self._active is not None or self._failed
                or sequence!=self.selected_sequence_bucket):
            raise RuntimeError('Original ordinal input preparation needs its selected idle generation')
        try:
            sites = self.profile.sites_by_sequence[sequence]
            probability_paths = tuple(row['path'] for row in sites if row['role'] == 'probability')
            frame = self.dropout_controller.frame(training=training)
            probability_frame=None
            plans=getattr(self.profile,'promoted_probability_plans',None)
            if plans is not None:
                if probability_paths or not training:
                    raise ValueError('promoted functional probability requires exclusive training sites')
                self.promoted_probability_identity(sequence)
                # One atomic frontier owns the microstep; the two RNG
                # algorithms reconstruct their independent streams from it.
                probability_frame=PhasedDropoutFrame(plans[sequence],frame.microstep,frame.training)
            if building_symbolic_streamed_graph():
                values = symbolic_ordinal_linear_inputs(sites)
            else:
                if sequence not in self._stagers:
                    selected, cursor = [], 0
                    for row in sites:
                        if row['path'] in probability_paths:
                            continue
                        selected.append(dict(row, packed_start=cursor))
                        cursor += row['elements']
                    self._stagers[sequence] = StochasticInputStager(selected, device=self.device,
                        stage=lambda values: self._boundary(tuple(v.to(self.device) for v in values)))
                stager = self._stagers[sequence]
                values = stager.consume(stager.prepare_generated(linear_stochastic_inputs(
                    self.dropout_controller, sequence, probability_paths, training=training)))
            for path in probability_paths:
                values[path] = prepare_ordinal_probability(self.dropout_controller, sequence=sequence, path=path, training=training)
                if values[path].frame != frame:
                    raise RuntimeError('ordinal input preparations changed the active frame')
            self._active = _InputLifetime(sequence, training, frame, values,probability_frame=probability_frame)
            return self._active
        except Exception:
            self._failed=True
            raise

    @torch.no_grad()
    def prepare_initial_hidden(self, input_ids, *, training=True):
        self.validate_input_mode(training=training)
        if (input_ids.device.type != 'cpu' or input_ids.dtype != torch.long or input_ids.ndim != 2
                or input_ids.shape[0] != self.packed.shape.batch_size or type(training) is not bool):
            raise ValueError('promoted input requires actual CPU int64 B tokens and explicit training mode')
        sequence = int(input_ids.shape[1])
        self.select_sequence_bucket(sequence)
        try:
            active=self.prepare_stochastic_input_lifetime(sequence,training=training)
            sites,values=self.profile.sites_by_sequence[sequence],active.values
            plan = self.profile.input_plans[sequence]
            def inputs(node):
                if node[0] == 'lookup':
                    return frozen_promoted_lookup(plan, node[1], input_ids,
                        embedding_weight=self.packed.canonical.embedding_weight,
                        device=self.device, boundary=self._boundary)
                if node[0] == 'add': return self._boundary((inputs(node[1]) + inputs(node[2]),))[0]
                if node[0] == 'reshape': return inputs(node[1]).reshape(node[2])
                raise ValueError('unrepresented promoted frozen input expression')
            site, = [row for row in sites if row['role'] == 'input']
            hidden, = self._boundary((inputs(plan.tree[2]).float() * values[site['path']],))
            self._active.hidden = hidden
            return hidden
        except Exception:
            self._failed = True
            raise

    def forward_hidden(self, hidden):
        result = super().forward_hidden(hidden)
        # Checkpoints own the DEVICE continuation pages; do not also retain
        # host page copies throughout backward. Linear residual masks stay.
        for row in self.profile.sites_by_sequence[self._active.sequence]:
            if row['role'] == 'probability':
                self._active.values.pop(row['path'])
        return result

    def typed_attention_memory_provenance(self):
        return dict(contract='original_ordinal_partial_two_axis_native_v1',
            selected_memory_policy=COMPACT, complete_physical_peak='UNKNOWN',
            buckets={str(s): dict(layers=[dict(physical_dimension=b.dimension,
                attention=b.attention.provenance()) for b in chain.layers]) for s, chain in self._chains.items()},
            public_accuracy_or_complete_peak_NOT_proven_by_selection=True)

    def provenance(self):
        result = super().provenance()
        result['two_axis_typed_attention'] = self.typed_attention_memory_provenance()
        norms={str(sequence):[dict(layer=index,slot=slot,**norm.provenance(),
            residual_VJP='actual_source_joint_norm_identity_autograd_v1',
            frozen_promoted_centered_mean_arrival_unchanged=True)
            for index,block in enumerate(chain.layers)
            for slot,norm in getattr(block,'native_norms',{}).items()]
            for sequence,chain in self._chains.items()}
        if any(norms.values()):result['actual_source_trainable_ordinal_norms']=norms
        return result
