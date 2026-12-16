"""Actual scaled sequential pre-RMS contract composed with existing owners.

No model-name dispatch, unscaled RMS broad admission, or altered Qwen owner.
All residual, normalization and position consumers must be observed before
allocation. Binding preserves zero-copy weights and one canonical state.
"""
from dataclasses import replace

from .dense_attention_return_observation import observe_dense_attention_return
from .dense_attention_semantics import observe_attention_execution_contract
from .dense_bf16_split_position_observation import observe_bf16_split_position
from .dense_ordinary_layer import DenseOrdinaryLayer
from .dense_promoted_split_position import observe_indexed_layer_tables
from .dense_rms_norm_caller import observe_rms_norm_caller
from .dense_scaled_block import observe_dense_scaled_block


def _block(model, canonical, layer):
    d, mapping = canonical.architecture.for_layer(layer), canonical.mapping.layers[layer]
    structure = observe_dense_attention_return(model, mapping,
        hidden_features=d.hidden_size, rotary_dimension=d.rope.rotary_dimension)
    return observe_dense_scaled_block(model, mapping, hidden_features=d.hidden_size,
                                      attention_return_contract=structure)


def bind_scaled_rms_state(model, canonical):
    d = canonical.architecture
    if (d.norm_kind != 'rms_norm' or d.block_norm_placement != 'sequential_pre_norm'
            or d.attention_qk_norm is not None or d.mlp_kind != 'swiglu'
            or d.gate_up_layout != 'separate' or d.mlp_activation != 'silu'
            or d.moe is not None or d.attention_window is not None or d.local_attention_layers
            or not d.rope.uses_rope or d.rope.rotary_dimension != d.head_dimension
            or canonical.global_projections or canonical.final_norm is None):
        raise NotImplementedError('scaled RMS state requires complete sequential/full-RoPE/separate SiLU semantics')
    def norm(value):
        if value is None or value.kind != 'rms_norm':
            raise ValueError('scaled RMS block needs actual complete frozen norm state')
        caller = observe_rms_norm_caller(model.get_submodule(value.path), hidden_width=d.hidden_size)
        if value.native_caller is not None and value.native_caller != caller:
            raise ValueError('scaled RMS state has stale actual norm caller provenance')
        return replace(value, native_caller=caller)
    layers = []
    for index, layer in enumerate(canonical.layers):
        _block(model, canonical, index)
        layers.append(replace(layer, input_norm=norm(layer.input_norm), post_norm=norm(layer.post_norm)))
    return replace(canonical, layers=tuple(layers), final_norm=norm(canonical.final_norm))


class DenseScaledPreNormLayer(DenseOrdinaryLayer):
    @classmethod
    def from_model(cls, model, canonical, *, layer, tokens, device, cosine, sine,
                   namespace=0, shared_frozen_from=None, dropout_controller=None,
                   batch_size=1,scaled_rms_batch_selection=None, original_mask_inputs=None,
                   attention_mask=None, **kwargs):
        d, mapping = canonical.architecture.for_layer(layer), canonical.mapping.layers[layer]
        if ((cosine is None) != (sine is None) or dropout_controller is not None
                or d.norm_kind != 'rms_norm' or d.block_norm_placement != 'sequential_pre_norm'
                or d.attention_qk_norm is not None or d.mlp_kind != 'swiglu'
                or {p.role for p in canonical.layers[layer].projections} != {'q','k','v','o','gate','up','down'}):
            raise ValueError('scaled pre-RMS layer requires its actual complete separate no-dropout contract')
        block = _block(model, canonical, layer)
        attention = model.get_submodule(mapping.attention_path)
        shared_position = cosine is not None
        if shared_position:
            if batch_size != 1 or scaled_rms_batch_selection is not None:
                raise NotImplementedError('shared-table scaled RMS requires its bound single-batch SDPA owner')
            position = observe_bf16_split_position(attention,
                head_dimension=d.head_dimension, rotary_dimension=d.rope.rotary_dimension)
            producer = None  # The shared provider supplied the frozen words.
        else:
            cosine, sine, position, producer = observe_indexed_layer_tables(model, mapping,
                tokens=tokens, hidden_features=d.hidden_size, head_dimension=d.head_dimension)
        if (original_mask_inputs is None) != (attention_mask is None):
            raise ValueError('Prepared SDPA needs its block observation and original input frame together')
        options={}
        if original_mask_inputs is not None:
            from .dense_frozen_block_inputs import DenseFrozenBlockInputPlan, _producer_identity
            if (not isinstance(original_mask_inputs,DenseFrozenBlockInputPlan) or not shared_position
                    or original_mask_inputs.tokens!=tokens or original_mask_inputs.batch_size!=batch_size
                    or original_mask_inputs.producer_sha256!=_producer_identity(model,canonical)):
                raise ValueError('Explicit-mask scaled RMS needs actual shared position and physical-frame geometry')
            actual=original_mask_inputs.argument(layer,'attention_mask',attention_mask=attention_mask)
            if actual is None or actual.ndim!=4:
                raise ValueError('The requested scaled RMS consumer did not receive a physical attention mask')
            options=dict(probe_attention_mask=actual[...,:2,:2].contiguous(),require_original_boolean_mask=True)
        contract = observe_attention_execution_contract(attention,
            projection_attributes={role: mapping.projection(role).path.removeprefix(mapping.attention_path + '.')
                for role in ('q','k','v')}, query_heads=d.attention_heads, kv_heads=d.kv_heads,
            head_dimension=d.head_dimension, hidden_dimension=d.hidden_size, rotary_dimension=d.rope.rotary_dimension, **options)
        contract.requires_streamed_sdpa()
        if contract.query_scale_operations:
            raise ValueError('scaled RMS position does not own additional pre-position query phases')
        if shared_position and original_mask_inputs is None:
            call = dict(contract.sdpa_source_call)
            if not (call.get('is_causal') is True and call.get('mask_is_none') is True):
                raise ValueError('shared split position requires observed mask-free causal SDPA')
        contract = replace(contract, position_provenance=tuple(position.provenance().items()))
        if batch_size!=1:
            from .dense_scaled_rms_profile import ScaledRMSSelection
            if not isinstance(scaled_rms_batch_selection,ScaledRMSSelection):
                raise ValueError('true scaled RMS batches require their selected complete profile')
            scaled_rms_batch_selection.validate(canonical,tokens,batch_size=batch_size)
            cosine,sine=cosine.repeat(1,batch_size,1),sine.repeat(1,batch_size,1)
        owner = cls(canonical, layer=layer, tokens=tokens, device=device, fused_layout=None,
            block_contract=block, cosine=cosine, sine=sine, attention_scale=contract.score_scale,
            namespace=namespace, shared_frozen_from=shared_frozen_from,
            attention_execution_contract=contract,
            **(dict(bf16_split_position_contract=position) if shared_position else
               dict(promoted_split_position_contract=position)),
            **(dict(batch_size=batch_size,scaled_rms_batch_selection=scaled_rms_batch_selection) if batch_size!=1 else {}))
        if batch_size!=1:
            # Position/transport owns flat B*S projection rows; only the
            # bounded profile will execute attention, with actual B and S.
            owner.logical_head_attention.batch_size=batch_size
            owner.logical_head_attention.sequence_length=tokens
        if original_mask_inputs is not None:
            owner.bind_original_attention_frame(original_mask_inputs,attention_mask=attention_mask)
        owner.rotary_producer_sha256 = producer
        return owner

    def bind_original_attention_frame(self, observation, *, attention_mask):
        """Bind each actual training or evaluation generation before its first layer call."""
        from .dense_masked_module_sdpa import MaskedModuleFrame,MaskedModuleGeometry
        head=self.logical_head_attention
        if head is None or not head.requires_masked_frame or self.pending is not None:
            raise ValueError('A new attention frame requires its admitted owner at a clean layer boundary')
        call=dict(head.execution_contract.sdpa_source_call)
        mask=observation.argument(self.layer.index,'attention_mask',attention_mask=attention_mask)
        geometry=MaskedModuleGeometry(head.plan.batch,self.query_heads,self.kv_heads,head.tokens,
            self.head_dimension,mask.shape[1],call['observed_kv_mode'])
        frame=MaskedModuleFrame.from_block_inputs(observation,frame=attention_mask,layer=self.layer.index,
            geometry=geometry,execution_contract=head.execution_contract,device=self.device)
        head.bind_original_masked_frame(frame)
