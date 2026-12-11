"""Distinct opt-in compiled-TT PREnorm stochastic consumers, not postnorm v6.

Actual block/linear/attention observations select this candidate. The existing
ThreeFry owner, biased2D FP32 base and affine norm are reused without rewriting
their mathematics. No model labels, CPU training, decoder autograd or default
owner substitution. Construction is NOT numerical/lifecycle acceptance.
"""
from dataclasses import asdict, dataclass, field, fields

import torch

from .dense_compiled_dropout import (
    CompiledTTDropoutController, CompiledTTDropoutOwner, FORWARD_CONTRACT, BACKWARD_CONTRACT, RNG_CONTRACT)
from .dense_compiled_linear_base import CompiledLinearBaseContract

PRENORM_NUMERICAL_PROFILE = 'compiled-tt-prenorm-stochastic-affine-dual-caller-native-v3'
PRENORM_INPUT_CONTRACT = 'compiled_tt_prenorm_stochastic_bf16_input_v1'


class CompiledTTPreNormDropoutController(CompiledTTDropoutController):
    def __init__(self, *, seed, schedule, sites, linear_bases, final_norm, layer_geometries,
                 batch_size=1, sequence_length=128, operand_shapes=()):
        from .dense_state import DenseNormState
        if (not isinstance(linear_bases, tuple) or not linear_bases
                or any(not isinstance(c, CompiledLinearBaseContract) for c in linear_bases)
                or len({(c.layer, c.role) for c in linear_bases}) != len(linear_bases)
                or not isinstance(final_norm, DenseNormState) or final_norm.kind != 'layer_norm'
                or final_norm.native_caller is not None or final_norm.weight is None or final_norm.bias is None
                or not isinstance(layer_geometries, tuple) or not layer_geometries
                or any(len(g) != 3 or any(type(v) is not int or v <= 0 for v in g) for g in layer_geometries)):
            raise ValueError('compiled prenorm requires its observed affine state, bases and per-layer geometry')
        super().__init__(seed=seed, schedule=schedule, sites=sites)
        # The separate type owns the new identity; the base class still rejects
        # arbitrary profile strings and its accepted postnorm contract is intact.
        self.numerical_profile = PRENORM_NUMERICAL_PROFILE
        self.linear_bases, self.final_norm_state = linear_bases, final_norm
        self.layer_geometries = layer_geometries
        self.batch_size, self.sequence_length = batch_size, sequence_length
        self.probability_checkpoint_plan = None
        self.operand_shapes = dict(operand_shapes)
        if batch_size != 1 and (tuple(self.operand_shapes) != tuple(site.identity for site in sites)
                or any(base.tokens != self.rows for base in linear_bases)):
            raise ValueError('compiled prenorm true batch requires every observed affine and dropout operand')

    @property
    def rows(self):
        return self.batch_size * self.sequence_length

    def owner(self, site, *, device, destinations):
        if self.batch_size == 1:
            return super().owner(site, device=device, destinations=destinations)
        if site not in self.sites:
            raise ValueError('compiled prenorm dropout changed its original typed site')
        return CompiledTTDropoutOwner(site, device=device, destinations=destinations,
                                      logical_shape=self.operand_shapes[site.identity])

    def provenance(self):
        from .dense_compiled_query_literal import compiled_query_literal_identity
        return dict(rng_contract=RNG_CONTRACT, model_seed=self._frame.seed,
            schedule=asdict(self.schedule), site_order=[s.identity for s in self.sites],
            sites=[dict(observed_site=s.provenance(), forward_boundary=FORWARD_CONTRACT,
                backward_boundary=BACKWARD_CONTRACT) for s in self.sites],
            host_work='scalar RNG key metadata only; no host masks or evolving tensor arithmetic',
            TT_DEFAULT_or_unaudited_public_equivalence_NOT_claimed=True,
            numerical_profile=PRENORM_NUMERICAL_PROFILE,
            input_addition_contract=PRENORM_INPUT_CONTRACT,
            addition_contract='literal_BF16_add_without_FP32_promotion',
            normalization_contract='existing_compiled_affine_BF16_centered_RMS_forward_variance_mean_adjoint',
            frozen_up_input_contract='same_owner_prepack_affine_FP32_base_and_BF16_LoRA_v1',
            raw_affine_caller_reserved_bytes=sum(self.rows*width*4 for _heads,_dimension,width in self.layer_geometries),
            projection_adjoint_arrivals='adapter_then_base_per_projection_before_norm_residual_join_candidate',
            compiled_linear_bases=[c.provenance() for c in self.linear_bases],
            layer_geometries=[list(g) for g in self.layer_geometries],
            per_layer_query_scalar_identity=[compiled_query_literal_identity((('mul',dimension**-.5),))
                for _heads,dimension,_width in self.layer_geometries],
            final_norm_contract='existing_compiled_affine_caller_root_no_decoder_replay',
            attention_contract='BF16_score_FP32_softmax_BF16_PV_with_explicit_logical_head_word_transport',
            numerical_accepted=False, lifecycle_accepted=False,
            **(dict(probability_checkpoint_plan=self.probability_checkpoint_plan)
               if self.probability_checkpoint_plan is not None else {}),
            **(dict(batch_size=self.batch_size, sequence_length=self.sequence_length,
                    observed_dropout_operand_shapes={key: list(shape) for key, shape in self.operand_shapes.items()})
               if self.batch_size != 1 else {}))

    def add(self, left, right):
        if (left.device.type != 'xla' or left.device != right.device
                or left.dtype != torch.bfloat16 or right.dtype != left.dtype or left.shape != right.shape):
            raise ValueError('compiled prenorm addition needs actual matching XLA BF16 operands')
        return left + right

    def build_norm(self, norm, *, linear_caller=False, **kwargs):
        if torch.device(kwargs['device']).type != 'xla':
            raise ValueError('compiled prenorm has no CPU execution fallback')
        from .dense_compiled_affine_norm import DenseCompiledAffineNorm
        from .dense_compiled_affine_caller import DenseCompiledAffineCallerNorm
        if type(linear_caller) is not bool:
            raise ValueError('compiled prenorm linear caller selection must be explicit')
        owner=DenseCompiledAffineCallerNorm if linear_caller else DenseCompiledAffineNorm
        return owner(norm, **kwargs)

    def build_attention(self, **kwargs):
        from .dense_compiled_query_literal import DenseCompiledBF16QueryAttention, DenseCompiledPaddedBF16QueryAttention
        dimension = kwargs['logical_dimension']
        if self.batch_size != 1 or dimension % 32:
            owner = DenseCompiledPaddedBF16QueryAttention
        else:
            owner = DenseCompiledBF16QueryAttention
        if kwargs['tokens'] != self.sequence_length:
            raise ValueError('compiled prenorm attention changed the observed sequence')
        return owner(**kwargs, rematerialize_probabilities=self.probability_checkpoint_plan is not None,
                     **(dict(batch_size=self.batch_size) if self.batch_size != 1 else {}))

    def select_probability_checkpoint_storage(self, *, execution_reserved_bytes):
        from .physical_memory_policy import public_physical_memory_report

        memory = public_physical_memory_report()
        observation = (memory or {}).get("allocator_observation") or {}
        available = observation.get("available_bytes")
        if type(available) is not int or available <= 0:
            return
        # Every completed layer carries both the FP32 softmax and the BF16
        # probability until backward. Even ignoring all other tensor owners,
        # that checkpoint choice can exceed the actual available DRAM.
        probability_bytes = 6 * self.rows * self.sequence_length * sum(
            heads for heads, _dimension, _width in self.layer_geometries)
        if probability_bytes > max(0, available - execution_reserved_bytes):
            self.probability_checkpoint_plan = dict(
                retained_probability_descriptor_bytes=probability_bytes,
                observed_available_DRAM_bytes=available, execution_reserved_bytes=execution_reserved_bytes,
                recompute="same_completed_QK_same_qualified_probability_producer",
                physical_fit_verified=False)

    def additional_resident_bytes(self):
        # Conservative extra reservation for explicit probability/score DPS,
        # per-head transports and final/decoder affine statistics. Do not
        # silently spend the default streamed owner's bounded scratch budget.
        attention = sum(heads*(10*self.rows*self.sequence_length + 24*self.rows*((dimension+31)//32*32))
            for heads, dimension, _width in self.layer_geometries)
        norms = sum(2*self.rows*width*16 for _heads, _dimension, width in self.layer_geometries)
        raw_affine=sum(self.rows*width*4 for _heads,_dimension,width in self.layer_geometries)
        # The expanded route owns FP32 generator destinations at both sites
        # and may materialize a packed assembly and logical-axis permutation.
        rng = (sum(self.rows*width*4*6 for _heads,_dimension,width in self.layer_geometries)
               if self.batch_size != 1 else 0)
        return attention + norms + raw_affine + self.rows*self.final_norm_state.weight.numel()*16 + rng

    def bind_output(self, edges):
        from .causal_lm import CausalLMDeviceEdges
        norm = self.final_norm_state
        if (type(edges) is not CausalLMDeviceEdges or edges.final_norm_kind != 'layer_norm'
                or edges.final_norm_weight is None or edges.final_norm_bias is None
                or edges.final_norm_weight.shape != norm.weight.shape
                or edges.final_norm_bias.shape != norm.bias.shape or edges.final_norm_epsilon != norm.epsilon):
            raise ValueError('compiled prenorm final edge differs from its actual frozen affine state')
        return DenseCompiledPreNormCausalEdges(
            **{v.name: getattr(edges, v.name) for v in fields(CausalLMDeviceEdges)},
            batch_size=self.batch_size, sequence_length=self.sequence_length)


def uses_compiled_prenorm_profile(controller):
    return (isinstance(controller, CompiledTTPreNormDropoutController)
        and controller.numerical_profile == PRENORM_NUMERICAL_PROFILE)


def uses_compiled_prenorm_batch(controller, *, batch_size, sequence_length):
    return (batch_size > 1 and uses_compiled_prenorm_profile(controller)
            and (controller.batch_size, controller.sequence_length) == (batch_size, sequence_length))


def observe_compiled_prenorm_controller(model, canonical, *, seed, schedule, batch_size=1, sequence_length=128):
    from .dense_dropout import DenseDropoutController
    from .dense_ordinary_layer import DenseOrdinaryLayer
    from .dense_block_observation import DenseBlockContract
    from .dense_compiled_linear_base import observe_prenorm_linear_and_dropout, observe_prenorm_linear_bases
    from tt_finetune.kernels.tt_lang_threefry_uniform import validate_uniform_geometry
    d, norm = canonical.architecture, canonical.final_norm
    if (canonical.global_projections or canonical.lm_head_bias is not None or norm is None
            or norm.kind != 'layer_norm' or norm.native_caller is not None or norm.weight is None or norm.bias is None):
        raise ValueError('compiled prenorm requires its actual direct affine final head and no unowned globals')
    sites, bases, geometries, operand_shapes = [], [], [], []
    probe = DenseDropoutController(seed=seed)
    for index, layer in enumerate(canonical.layers):
        actual = d.for_layer(index)
        if (actual.norm_kind != 'layer_norm' or actual.block_norm_placement != 'sequential_pre_norm'
                or actual.attention_qk_norm is not None or actual.rope.uses_rope
                or actual.attention_heads != actual.kv_heads or actual.mlp_kind != 'ordinary'
                or actual.mlp_activation != 'relu' or actual.attention_window is not None
                or actual.head_dimension % 32 and actual.head_dimension != 80
                or {p.role for p in layer.projections} != {'q', 'k', 'v', 'o', 'mlp_up', 'mlp_down'}
                or any(n is None or n.native_caller is not None or n.weight is None or n.bias is None
                    for n in (layer.input_norm, layer.post_norm))):
            raise ValueError('compiled prenorm stochastic semantics/geometry are not represented')
        if batch_size == 1:
            validate_uniform_geometry(rows=128, columns=actual.hidden_size, logical_shape=(1, 128, actual.hidden_size))
        owner = DenseOrdinaryLayer.from_model(model, canonical, layer=index, tokens=32, device='cpu',
            cosine=None, sine=None, dropout_controller=probe)
        attention = owner.attention_execution_contract
        if (not isinstance(owner.contract, DenseBlockContract) or owner.contract.parallel
                or owner.contract.attention_norm != 'input' or owner.contract.mlp_norm != 'post'
                or len(owner.contract.dropout_sites) != 2 or attention.algorithm != 'sdpa'
                or attention.probability_dropout is not None or attention.score_scale != 1.
                or attention.query_scale_operations != (('mul', actual.head_dimension**-.5),)
                or any(c.sites for c in owner.output_dropout_contracts)):
            raise ValueError('compiled prenorm needs its two real residual sites and observed query-prescaled SDPA')
        sites.extend(owner.contract.dropout_sites)
        if batch_size == 1:
            bases.extend(observe_prenorm_linear_bases(model, canonical, layer=index, tokens=128))
        else:
            from tt_finetune.kernels.tt_lang_threefry_logical_uniform import bounded_uniform_shapes
            from .dense_attention_return_observation import observe_dense_attention_return

            return_contract = observe_dense_attention_return(model, canonical.mapping.layers[index],
                hidden_features=actual.hidden_size, rotary_dimension=actual.rope.rotary_dimension)
            layer_bases, observed = observe_prenorm_linear_and_dropout(model, canonical, layer=index,
                tokens=sequence_length, batch_size=batch_size, attention_return_contract=return_contract,
                dropout_namespace=f'decoder.layer.{index}.block')
            rows = batch_size * sequence_length
            if tuple(observed) != tuple(site.identity for site in owner.contract.dropout_sites):
                raise ValueError('compiled prenorm dropout order changes at the actual geometry')
            for shape in observed.values():
                if shape not in ((rows, actual.hidden_size), (batch_size, sequence_length, actual.hidden_size)):
                    raise ValueError('compiled prenorm dropout needs source-owned contiguous token rows')
                bounded_uniform_shapes(shape)
            operand_shapes.extend(observed.items())
            bases.extend(layer_bases)
        geometries.append((actual.attention_heads, actual.head_dimension, actual.hidden_size))
        del owner
    return CompiledTTPreNormDropoutController(seed=seed, schedule=schedule, sites=tuple(sites),
        linear_bases=tuple(bases), final_norm=norm, layer_geometries=tuple(geometries),
        batch_size=batch_size, sequence_length=sequence_length, operand_shapes=tuple(operand_shapes))


from .causal_lm import CausalLMDeviceEdges


@dataclass(frozen=True)
class DenseCompiledPreNormCausalEdges(CausalLMDeviceEdges):
    norm_owners: dict = field(default_factory=dict, compare=False, repr=False)
    batch_size: int = 1
    sequence_length: int = 128

    def final_norm(self, hidden_states):
        if (hidden_states.device.type != 'xla' or hidden_states.device != self.lm_head_weight.device
                or hidden_states.dtype != torch.bfloat16 or hidden_states.shape[:2] != (self.batch_size, self.sequence_length)
                or hidden_states.ndim != 3 or hidden_states.shape[-1] != self.final_norm_weight.numel()):
            raise ValueError(f'compiled prenorm final norm requires its actual B{self.batch_size}/S{self.sequence_length} BF16 head')
        rows = self.batch_size * self.sequence_length
        if rows not in self.norm_owners:
            from .dense_state import DenseNormState
            from .dense_projection import DenseDestinations
            from .dense_compiled_affine_norm import DenseCompiledAffineNorm
            norm = DenseNormState('final', 'layer_norm', self.final_norm_weight, self.final_norm_bias, self.final_norm_epsilon)
            self.norm_owners[rows] = DenseCompiledAffineNorm(norm, rows=rows, device=hidden_states.device,
                destinations=DenseDestinations(hidden_states.device, namespace=(1 << 47) + rows),
                prefix='compiled_prenorm_final', adjoint_boundary='caller')
        from .dense_native_norm_causal_edges import _NativeFinalNormFunction
        return _NativeFinalNormFunction.apply(hidden_states, self.norm_owners[rows])
