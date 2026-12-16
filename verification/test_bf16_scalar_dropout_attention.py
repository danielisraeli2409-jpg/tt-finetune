import pytest
import torch

from tt_finetune.kernels.tt_lang_compact_attention_mask import CompactAttentionMaskPlan
from tt_finetune.kernels.tt_lang_kv_repeat_words import KVRepeatWordsPlan
from tt_finetune.kernels.tt_lang_two_axis_bf16_scalar_dropout import BF16ScalarDropoutAttentionPlan
from tt_finetune.kernels.tt_lang_two_axis_canonical_bf16 import (
    CanonicalBF16BackwardPlan, CanonicalBF16ForwardPlan,
)
from tt_finetune.kernels.tt_lang_two_axis_canonical_dropout import CanonicalDropoutAttentionPlan
from tt_finetune.runtime.dense_attention_semantics import observe_original_torch_functions
from tt_finetune.runtime.dense_two_axis_eager_attention import TwoAxisEagerPlan


@pytest.mark.parametrize('batch,heads,kv_heads,dimension', ((2, 24, 2, 128), (7, 12, 1, 64)))
def test_scaled_additive_dropout_keeps_typed_batch_mask_and_reader_epochs(batch, heads, kv_heads, dimension):
    geometry = TwoAxisEagerPlan(batch, heads, 64, dimension, mask_fill=torch.finfo(torch.bfloat16).min)
    phases = (('mul', dimension ** -0.5, torch.bfloat16),)
    repeat = KVRepeatWordsPlan(batch, heads, kv_heads, 64, dimension, 'bfloat16')
    assert repeat.output_shape == geometry.vector_shape
    parents = (CanonicalBF16ForwardPlan(geometry), *(
        CanonicalBF16BackwardPlan(geometry, phase) for phase in ('row_correction', 'dq', 'dkdv')))
    for parent in parents:
        existing = CanonicalDropoutAttentionPlan(parent)
        staged = BF16ScalarDropoutAttentionPlan(parent, phases)
        dynamic = CompactAttentionMaskPlan(staged)
        program = dynamic.program()
        reader, compute, writer = [kernel['cpp_source'] for kernel in program['kernels']]
        old_program = CompactAttentionMaskPlan(existing).program()
        old_compute = old_program['kernels'][1]['cpp_source']
        old_writer = old_program['kernels'][2]['cpp_source']
        assert dynamic.context_shape == (batch * 64, 32)
        assert program['num_tensors'] == old_program['num_tensors'] == len(dynamic.arg_roles)
        assert program['cb_configs'] == old_program['cb_configs']
        assert writer == old_writer
        assert f'const uint32_t compact_example=group/{heads}u;' in reader
        assert 'compact_key_live[col%32]!=0u' in reader
        assert reader.index('canonical_bf16_scalar_tile(canonical_score_words,false);') < reader.index(
            'mask.push_back(1);')
        assert 'add_tiles(3,5,0,0,0);' in compute  # Finite additive mask stays in the BF16 score path.
        assert 'typecast' in compute  # This is still the FP32 softmax path.
        if staged.phase in ('dq', 'dkdv'):
            assert reader.index('canonical_probability_tile_inplace(probability_dp,') < reader.index(
                'canonical_bf16_scalar_tile(canonical_score_gradient,true);')
            qualified_gradient = 'score_gradient();cb_wait_front(18,1);cb_pop_front(18,1);'
            assert qualified_gradient in compute
            assert compute.replace(qualified_gradient, 'score_gradient();', 1) == old_compute
        else:
            assert compute == old_compute
            assert 'canonical_score_gradient(27)' not in reader


def test_scalar_dropout_rejects_a_missing_or_wrong_precision_phase():
    geometry = TwoAxisEagerPlan(2, 12, 32, 64, mask_fill=torch.finfo(torch.bfloat16).min)
    original = CanonicalBF16ForwardPlan(geometry)
    with pytest.raises(ValueError, match='one to sixteen'):
        BF16ScalarDropoutAttentionPlan(original, ())
    with pytest.raises(ValueError, match='observed BF16 phases'):
        BF16ScalarDropoutAttentionPlan(original, (('mul', 0.125, torch.float32),))


@pytest.mark.parametrize('batch,heads,kv_heads,tokens,dimension', ((2, 24, 2, 2048, 128), (7, 12, 1, 1568, 64)))
def test_true_batch_owner_keeps_full_stochastic_geometry_and_requires_mask(
        batch, heads, kv_heads, tokens, dimension):
    from tt_finetune.runtime.dense_attention_semantics import DenseAttentionExecutionContract
    from tt_finetune.runtime.dense_dropout import DenseDropoutController, DenseDropoutSite
    from tt_finetune.runtime.dense_eager_attention import DenseEagerAttentionPlan
    from tt_finetune.runtime.dense_eager_mask import DenseEagerMaskContract
    from tt_finetune.runtime.dense_projection import DenseDestinations
    from tt_finetune.runtime.dense_two_axis_scalar_grouped_dropout_attention import (
        CanonicalGroupedScalarDropoutTwoAxisEagerAttention,
    )

    floor = torch.finfo(torch.bfloat16).min
    plan = DenseEagerAttentionPlan(tokens, heads, kv_heads, dimension, mask_fill=floor)
    mask = DenseEagerMaskContract(None, tokens, 'test-table', floor, 'additive', torch.bfloat16,
        producer_sha256='e'*64, mask_after_phase=1)
    scale = dimension ** -0.5
    site = DenseDropoutSite('test_attention.probability', 0.1)
    contract = DenseAttentionExecutionContract('eager', (), scale, torch.bfloat16, torch.bfloat16, torch.bfloat16,
        score_scale_operations=(('mul', scale, torch.bfloat16),),
        softmax_input_dtype=torch.float32, softmax_output_dtype=torch.float32,
        eager_mask_provenance=tuple(mask.provenance().items()), probability_dropout=site)
    destinations = DenseDestinations('xla', namespace=0)
    owner = CanonicalGroupedScalarDropoutTwoAxisEagerAttention(
        plan, contract, mask_contract=mask, device='xla', destinations=destinations,
        dropout_controller=DenseDropoutController(seed=11), batch_size=batch)
    assert owner.geometry.vector_shape == (batch, heads, tokens, dimension)
    assert owner.inner.splitmix_geometry.full_shape == (batch * heads * tokens, tokens)
    assert owner.destination_specs()['expanded.key'] == (owner.geometry.vector_shape, torch.bfloat16)
    assert owner.provenance()['compact_KV_shape'] == [batch, kv_heads, tokens, dimension]
    for kernel in (owner.inner.forward_plan, owner.inner.correction_plan, *owner.inner.backward_plans.values()):
        assert isinstance(kernel, BF16ScalarDropoutAttentionPlan)
        assert CompactAttentionMaskPlan(kernel).context_shape == (batch*tokens, 32)
    with pytest.raises(ValueError, match='compact mask before K/V expansion'):
        owner.forward(None, None, None, None)
    assert not destinations.values


@pytest.mark.parametrize('source', ('gpt_bigcode', 'starcoder2'))
def test_true_batch_group_reduction_matches_original_repeat_adjoint(source):
    from types import SimpleNamespace
    from transformers.models.gpt_bigcode.modeling_gpt_bigcode import repeat_kv as repeat_bigcode
    from transformers.models.starcoder2.modeling_starcoder2 import repeat_kv as repeat_starcoder2
    from tt_finetune.runtime.dense_two_axis_canonical_grouped_attention import CanonicalGroupedTwoAxisEagerAttention
    from tt_finetune.runtime.dense_eager_attention import DenseEagerAttentionPlan

    repeat, batch, kv_heads, dimension = ((repeat_bigcode, 7, 1, 64) if source == 'gpt_bigcode'
        else (repeat_starcoder2, 2, 2, 128))
    heads = 12 * kv_heads
    tokens = 32
    generator = torch.Generator().manual_seed(83)
    inputs = torch.randn(batch, kv_heads, tokens, dimension, dtype=torch.bfloat16,
                         generator=generator, requires_grad=True)
    expanded = repeat(inputs, 12)
    top = torch.randn(expanded.shape, dtype=torch.bfloat16, generator=generator)
    top[..., 0] = -0.0
    expected, = torch.autograd.grad(expanded, inputs, top)
    geometry = TwoAxisEagerPlan(batch, heads, tokens, dimension)
    plan = DenseEagerAttentionPlan(tokens, heads, kv_heads, dimension)
    # Run only the production group arithmetic. Its device retirement is tested
    # separately by the engine. These CPU inputs are for the autograd comparison.
    owner = SimpleNamespace(geometry=geometry, plan=plan, group=12, device=torch.device('cpu'),
        group_reduction_calls=0, _retire=lambda value: (value,))
    result = CanonicalGroupedTwoAxisEagerAttention._reduce_members(owner, top)
    assert torch.equal(result.contiguous().view(torch.int16), expected.contiguous().view(torch.int16))
    assert owner.group_reduction_calls == 1


def test_functional_threefry_descriptor_keeps_exact_batch_axis_and_typed_port():
    from tt_finetune.kernels.tt_lang_two_axis_bf16_threefry_dropout import BF16FunctionalThreeFryAttentionPlan
    from tt_finetune.runtime.dense_phased_dropout import PhasedDropoutSite

    tokens = 2048
    geometry = TwoAxisEagerPlan(2, 24, tokens, 128, mask_fill=torch.finfo(torch.bfloat16).min)
    scalar = float(torch.tensor(128 ** -0.5, dtype=torch.bfloat16))
    powers = (('mul', scalar, torch.bfloat16),)
    site = PhasedDropoutSite('test_attention.probability', 'decoder', 0, 0.1,
        (2, 24, tokens, tokens), 'bf16', 'functional_dropout')
    for old in (CanonicalBF16ForwardPlan(geometry), *(
            CanonicalBF16BackwardPlan(geometry, phase) for phase in ('row_correction', 'dq', 'dkdv'))):
        plan = BF16FunctionalThreeFryAttentionPlan(old, powers, site)
        assert plan.rng_plan.axis == 0 and plan.rng_plan.bits == 7
        assert plan.rng_plan.counter_lane(24 * tokens, 0) == (0, 1)
        assert plan.rng_plan.counter_lane(0, 0) == (0, 0)
        program = CompactAttentionMaskPlan(plan).program()
        parent = CompactAttentionMaskPlan(BF16ScalarDropoutAttentionPlan(old, powers)).program()
        source = program['kernels'][0]['cpp_source']
        assert program['num_tensors'] == parent['num_tensors']
        assert program['cb_configs'] == parent['cb_configs']
        assert program['kernels'][1:] == parent['kernels'][1:]
        assert 'const auto rng_state=TensorAccessor(' in source
        assert 'threefry_probability_state(' in source
        assert 'lane=uint32_t(coordinate); return counter;' in source
        assert '((lane&1u?b:a)&0xffu)>>1' in source
        assert 'return draw<115u?16270u:0u;' in source
        assert ('canonical_probability_tile_inplace<true>(probability_dp,' in source) == (plan.phase == 'dkdv')
        assert 'probability_metadata' not in source
        assert 'canonical_splitmix64' not in source
    with pytest.raises(ValueError, match='actual BF16 score'):
        BF16FunctionalThreeFryAttentionPlan(CanonicalBF16ForwardPlan(geometry),
            (('mul', 128 ** -0.5, torch.bfloat16),), site)


@pytest.mark.parametrize('batch,heads,tokens,dimension', ((2, 24, 2048, 128), (7, 12, 1568, 64)))
def test_functional_threefry_uses_original_parallel_output_schedule(batch, heads, tokens, dimension):
    from dataclasses import replace
    from tt_finetune.kernels.tt_lang_two_axis_bf16_threefry_dropout import BF16FunctionalThreeFryAttentionPlan
    from tt_finetune.kernels.tt_lang_two_axis_head_parallel_canonical import native_attention_core_grid
    from tt_finetune.runtime.dense_phased_dropout import PhasedDropoutSite

    geometry = TwoAxisEagerPlan(batch, heads, tokens, dimension, mask_fill=torch.finfo(torch.bfloat16).min)
    scalar = float(torch.tensor(dimension ** -0.5, dtype=torch.bfloat16))
    observed_scalar = (('mul', scalar, torch.bfloat16),)
    site = PhasedDropoutSite('test_attention.probability', 'decoder', 0, 0.1,
        (batch, heads, tokens, tokens), 'bf16', 'functional_dropout')
    old_phases = (CanonicalBF16ForwardPlan(geometry), *(
        CanonicalBF16BackwardPlan(geometry, phase) for phase in ('row_correction', 'dq', 'dkdv')))
    for parent in old_phases:
        serial = BF16FunctionalThreeFryAttentionPlan(parent, observed_scalar, site)
        parallel = replace(serial, parallel_output_rows=True)
        previous = CompactAttentionMaskPlan(serial).program()
        current = CompactAttentionMaskPlan(parallel).program()
        assert native_attention_core_grid(previous) == (1, 1)
        assert native_attention_core_grid(current) == parallel.core_grid == (11, 10)
        assert previous['cb_configs'] == current['cb_configs']
        assert previous['num_tensors'] == current['num_tensors']
        assert previous['num_pipe_sync_semaphores'] == current['num_pipe_sync_semaphores'] == 0
        for old, new in zip(previous['kernels'], current['kernels'], strict=True):
            assert new['tensor_indices'] == old['tensor_indices']
            assert new['kernel_config'] == old['kernel_config']
            original, scheduled = old['cpp_source'], new['cpp_source']
            scope = 'void kernel_main() {'
            prefix = scheduled.split('\n', 1)[1].split(scope)[0]
            if parallel.phase == 'forward' or new['thread_type'] == 'compute':
                assert original.split(scope)[0] == prefix
            else:
                assert prefix.startswith(original.split(scope)[0])
                if new['kernel_config']['type'] == 'WriterKernelConfig':
                    assert 'random_gains.push_back(1)' in scheduled
                    assert scheduled.index('receive_key.wait_front(1)') < scheduled.index('random_gains.push_back(1)')
                else:
                    assert 'transmit_key.push_back(1)' in scheduled
                    assert scheduled.count('probability_product,random_gains,true);') == 1
                    assert scheduled.count('probability_product,random_gains,false);') == (parallel.phase == 'dkdv')
            assert 'get_absolute_logical_y()*11u+get_absolute_logical_x();' in scheduled
            assert '+=110u)' in scheduled
        reader = current['kernels'][0]['cpp_source']
        assert f'const uint32_t compact_example=group/{heads}u;' in reader
        assert parallel.rng_plan == serial.rng_plan


@pytest.mark.parametrize('batch,heads,tokens,dimension', ((2, 24, 2048, 128), (7, 12, 1568, 64)))
@pytest.mark.parametrize('parallel', (False, True))
def test_compact_threefry_accessor_and_runtime_slots_match(batch, heads, tokens, dimension, parallel):
    import re
    from tt_finetune.kernels.tt_lang_two_axis_bf16_threefry_dropout import BF16FunctionalThreeFryAttentionPlan
    from tt_finetune.runtime.dense_phased_dropout import PhasedDropoutSite

    geometry = TwoAxisEagerPlan(batch, heads, tokens, dimension, mask_fill=torch.finfo(torch.bfloat16).min)
    scalar = float(torch.tensor(dimension ** -0.5, dtype=torch.bfloat16))
    site = PhasedDropoutSite('test_attention.probability', 'decoder', 0, 0.1,
        (batch, heads, tokens, tokens), 'bf16', 'functional_dropout')
    parents = (CanonicalBF16ForwardPlan(geometry), *(
        CanonicalBF16BackwardPlan(geometry, phase) for phase in ('row_correction', 'dq', 'dkdv')))
    accessor = re.compile(r'get_tensor_accessor_args_cta_offset<\s*(\d+)\s*,\s*\d+\s*>\(\)\s*,\s*'
                          r'(\d+)\s*>\(\)\s*,\s*get_common_arg_val<uint32_t>\(\s*(\d+)\s*\)')
    for parent in parents:
        dropout = BF16FunctionalThreeFryAttentionPlan(parent, (('mul', scalar, torch.bfloat16),), site, parallel)
        compact = CompactAttentionMaskPlan(dropout)
        index = compact.arg_roles.count('in') - 1
        source, program = dropout.program(), compact.program()
        assert program['num_tensors'] == len(compact.arg_roles) == source['num_tensors'] + 1
        for old, kernel in zip(source['kernels'], program['kernels'], strict=True):
            slots = kernel['tensor_indices']
            expected = [value + (value >= index) for value in old['tensor_indices']]
            assert slots == (expected + [index] if kernel is program['kernels'][0] else expected)
            metadata_references = accessor.findall(kernel['cpp_source'])
            assert len(metadata_references) == kernel['cpp_source'].count('get_tensor_accessor_args_cta_offset')
            for tensor, locality, argument in metadata_references:
                assert int(locality) == int(argument)
                assert int(tensor) == slots[int(argument)], (dropout.phase, tensor, argument, slots)
        writer = program['kernels'][2]
        assert writer['tensor_indices'] and all(compact.arg_roles[slot] == 'out' for slot in writer['tensor_indices'])


@pytest.mark.parametrize('suffix', (',24', ', 24', ',\n   24 ', ' , CTA_BASE'))
def test_compact_extender_shifts_literal_accessor_spacing(suffix):
    from tt_finetune.kernels.tt_lang_compact_attention_mask import extend_compact_reader

    program = dict(num_tensors=2, cb_configs=[], kernels=[
        dict(kernel_config=dict(type='ReaderKernelConfig'), tensor_indices=[0], cpp_source=(
            '    Noc noc(0);\n                mask.reserve_back(1);\n'
            '(!causal || col<=row) && (!window || col+window>row)')),
        dict(kernel_config=dict(type='WriterKernelConfig'), tensor_indices=[1], cpp_source=(
            f'get_tensor_accessor_args_cta_offset<1{suffix}>()')),
    ])
    expanded = extend_compact_reader(program, index=1, example='group')
    assert expanded['kernels'][1]['tensor_indices'] == [2]
    assert expanded['kernels'][1]['cpp_source'] == f'get_tensor_accessor_args_cta_offset<2{suffix}>()'


def test_grouped_functional_owner_keeps_observed_phased_clock_and_replay_frame():
    from tt_finetune.runtime.dense_attention_semantics import DenseAttentionExecutionContract
    from tt_finetune.runtime.dense_dropout import DenseDropoutController, DenseDropoutSite
    from tt_finetune.runtime.dense_eager_attention import DenseEagerAttentionPlan
    from tt_finetune.runtime.dense_eager_mask import DenseEagerMaskContract
    from tt_finetune.runtime.dense_projection import DenseDestinations
    from tt_finetune.runtime.dense_two_axis_scalar_grouped_dropout_attention import (
        CanonicalGroupedScalarDropoutTwoAxisEagerAttention,
    )
    from tt_finetune.runtime.dense_phased_dropout import PhasedDropoutController, PhasedDropoutPlan, PhasedDropoutSite, SeedPhase
    from tt_finetune.kernels.tt_lang_two_axis_bf16_threefry_dropout import BF16FunctionalThreeFryAttentionPlan

    floor=torch.finfo(torch.bfloat16).min
    plan=DenseEagerAttentionPlan(2048,24,2,128,mask_fill=floor)
    mask=DenseEagerMaskContract(None,2048,'test-table',floor,'additive',torch.bfloat16,
        producer_sha256='e'*64,mask_after_phase=1)
    scale=0.08837890625
    site=DenseDropoutSite('layer.0.probability',0.1)
    contract=DenseAttentionExecutionContract('eager',(),scale,torch.bfloat16,torch.bfloat16,torch.bfloat16,
        score_scale_operations=(('mul',scale,torch.bfloat16),), softmax_input_dtype=torch.float32,
        softmax_output_dtype=torch.float32,eager_mask_provenance=tuple(mask.provenance().items()),probability_dropout=site)
    destinations=DenseDestinations('xla',namespace=0)
    embedding=PhasedDropoutSite('input.embedding','forward',0,0.1,(2,2048,3072),'bf16','functional_dropout')
    probability=PhasedDropoutSite(site.identity,'forward',1,site.probability,(2,24,2048,2048),'bf16','functional_dropout')
    phase=PhasedDropoutPlan(101,3,(SeedPhase('forward',1),),(embedding,probability))
    controller=PhasedDropoutController(phase,model_seed=3407)
    options=dict(mask_contract=mask,device='xla',destinations=destinations,batch_size=2,functional_site=probability)
    with pytest.raises(ValueError,match='actual original ThreeFry site and clock'):
        CanonicalGroupedScalarDropoutTwoAxisEagerAttention(plan,contract,
            dropout_controller=DenseDropoutController(seed=3407),**options)
    owner=CanonicalGroupedScalarDropoutTwoAxisEagerAttention(plan,contract,dropout_controller=controller,**options)
    old=controller.frame()
    controller.set_microstep(1)
    assert old.key(probability)==14037117869358389124
    assert old.key(probability)!=controller.frame().key(probability)
    assert owner.inner._valid_checkpoint_frame(old)
    assert not owner.inner._valid_checkpoint_frame(controller.frame(training=False))
    assert not owner.inner._valid_checkpoint_frame(DenseDropoutController(seed=101).frame())
    assert owner.provenance()['stochastic_consumer_shape']==[2,24,2048,2048]
    for kernel in (owner.inner.forward_plan,owner.inner.correction_plan,*owner.inner.backward_plans.values()):
        assert type(kernel) is BF16FunctionalThreeFryAttentionPlan and kernel.parallel_output_rows
        assert kernel.site is probability
    with pytest.raises(ValueError,match='compact mask before K/V expansion'):
        owner.forward(None,None,None,None)
    assert not destinations.values


def test_actual_full_split_grouped_eager_probability_observer():
    from transformers import Starcoder2Config
    from transformers.models.starcoder2.modeling_starcoder2 import Starcoder2Attention
    from tt_finetune.runtime.dense_bf16_split_position_observation import (
        functional_bf16_score_operations, observe_bf16_split_functional_attention,
    )

    config=Starcoder2Config(hidden_size=3072, num_attention_heads=24, num_key_value_heads=2,
                            attention_dropout=0.1, residual_dropout=0.1)
    config._attn_implementation='eager'
    with torch.device('meta'):
        original=Starcoder2Attention(config,layer_idx=0)
    mask=torch.zeros((2,1,2,2),dtype=torch.bfloat16)
    mask[:,0,0,1]=torch.finfo(torch.bfloat16).min
    mask[0,0,1,1]=torch.finfo(torch.bfloat16).min
    args=dict(batch_size=2,projection_attributes=dict(q='q_proj',k='k_proj',v='v_proj'),
              query_heads=24,kv_heads=2,head_dimension=128,hidden_dimension=3072,rotary_dimension=128,
              dropout_namespace='observed',probe_attention_mask=mask)
    contract=observe_bf16_split_functional_attention(original,**args)
    assert contract.probability_dropout.identity=='observed.probability'
    assert contract.score_scale_operations==(('mul',128**-0.5,torch.bfloat16),)
    assert functional_bf16_score_operations(contract)==(('mul',0.08837890625,torch.bfloat16),)
    assert dict(contract.position_provenance)['derivative']=='BF16_products_then_rotated_zero_expanded_slice_add_then_direct_add'
    with pytest.raises(ValueError,match='actual separate grouped rotary, mask and batch'):
        observe_bf16_split_functional_attention(original,**dict(args,probe_attention_mask=mask[:1]))


@observe_original_torch_functions()
def test_actual_grouped_unclamped_additive_mask_retains_original_all_live_causal_words():
    from dataclasses import replace

    from transformers import Starcoder2Config
    from transformers.models.starcoder2.modeling_starcoder2 import Starcoder2Attention
    from tt_finetune.runtime.dense_external_mask import observe_additive_attention_mask

    config=Starcoder2Config(hidden_size=3072,num_attention_heads=24,num_key_value_heads=2,
        attention_dropout=0.1,residual_dropout=0.1)
    config._attn_implementation='eager'
    original=Starcoder2Attention(config,layer_idx=0).bfloat16()
    s=2048
    allowed=torch.ones((s,s),dtype=torch.bool).tril()
    mask=torch.zeros((s,s),dtype=torch.bfloat16).masked_fill(~allowed,torch.finfo(torch.bfloat16).min)
    mask=mask.expand(2,1,s,s)
    args=dict(tokens=s,expected_window=None,producer_sha256='e'*64,batch_size=2,split_functional=True,
        projection_attributes=dict(q='q_proj',k='k_proj',v='v_proj'),query_heads=24,kv_heads=2,
        head_dimension=128,hidden_dimension=3072,rotary_dimension=128,dropout_namespace='observed')
    contract, observed_mask=observe_additive_attention_mask(original,mask,**args)
    assert contract.probability_dropout.identity=='observed.probability'
    assert dict(contract.eager_mask_provenance)==observed_mask.provenance()
    assert observed_mask.score_mask_operation=='additive' and observed_mask.clamp_min is None
    assert observed_mask.mask_after_phase==1 and observed_mask.table_tokens==2048
    changed=mask.clone()
    changed[1,0,-1,-1]=torch.finfo(torch.bfloat16).min
    with pytest.raises(ValueError,match='actual full external mask is not the represented'):
        observe_additive_attention_mask(original,changed,**args)
    keys=torch.arange(s)[None,:]<torch.tensor([[1775],[1776]])
    padded=mask.masked_fill(~keys[:,None,None,:],torch.finfo(torch.bfloat16).min)
    padded_score,padded_mask=observe_additive_attention_mask(original,padded,key_validity=keys,**args)
    assert replace(padded_score,eager_mask_provenance=contract.eager_mask_provenance)==contract
    assert dict(padded_score.eager_mask_provenance)==padded_mask.provenance()
    assert padded_mask.table_sha256!=observed_mask.table_sha256
    with pytest.raises(ValueError,match='actual full external mask is not the represented'):
        observe_additive_attention_mask(original,padded,key_validity=keys.flip(0),**args)


def test_actual_split_position_signed_word_adjoint_at_true_batched_projection_boundary():
    from transformers import Starcoder2Config
    from transformers.models.starcoder2.modeling_starcoder2 import Starcoder2Attention
    from tt_finetune.runtime.dense_bf16_split_position_observation import (
        actual_split_helper, observe_bf16_split_position,
    )
    from tt_finetune.runtime.dense_projection import DenseDestinations
    from tt_finetune.runtime.dense_row_head_position import DenseRowHeadPosition

    batch,tokens,dimension=2,32,128
    config=Starcoder2Config(hidden_size=3072,num_attention_heads=24,num_key_value_heads=2)
    with torch.device('meta'):
        original=Starcoder2Attention(config,layer_idx=0)
    position=observe_bf16_split_position(original,head_dimension=dimension,rotary_dimension=dimension)
    generator=torch.Generator().manual_seed(1717)
    cosine,sine=(torch.randn((1,tokens,dimension),generator=generator,dtype=torch.bfloat16)
                 for _ in range(2))
    cosine[:,0]=1.
    sine[:,0]=0.
    projections=[torch.randn((batch,heads,tokens,dimension),generator=generator,dtype=torch.bfloat16)
                 for heads in (24,2)]
    for value in projections:
        value[...,0]=-0.
        value.requires_grad_()
    exact=actual_split_helper(original)(*projections,cosine.expand(batch,-1,-1),sine.expand(batch,-1,-1))
    destinations=DenseDestinations('cpu',namespace=0)
    for source,expected in zip(projections,exact,strict=True):
        heads=source.shape[1]
        owner=DenseRowHeadPosition(heads=heads,tokens=tokens,dimension=dimension,device='cpu',
            destinations=destinations,cosine=cosine,sine=sine,position_contract=position,batch_size=batch,
            prefix=f'head_position_{heads}')
        projection=source.transpose(1,2).reshape(batch*tokens,-1)
        actual=owner.forward(projection,name='input').reshape_as(expected)
        assert torch.equal(actual.view(torch.int16),expected.view(torch.int16))
        upstream=torch.randn(expected.shape,generator=generator,dtype=expected.dtype)
        upstream[:,:,0]=-0.
        derivative,=torch.autograd.grad(expected,source,upstream)
        actual_derivative=owner.backward(upstream.reshape(owner.forward_plan.head_shape),name='gradient')
        expected_derivative=derivative.transpose(1,2).reshape_as(projection)
        assert torch.equal(actual_derivative.view(torch.int16),expected_derivative.view(torch.int16))


def test_whole_forward_transport_reuses_original_site_order_and_keeps_legacy_gate():
    from tt_finetune.runtime.dense_phased_dropout import (
        FunctionalForwardDropoutPlan, PhasedDropoutController, PhasedDropoutPlan, PhasedDropoutSite, SeedPhase,
    )
    from tt_finetune.runtime.native_threefry_inputs import direct_threefry_inputs

    residual=(2,2048,3072)
    sites=tuple(PhasedDropoutSite(name,'forward',i,.1,shape,'bf16','functional_dropout')
        for i,(name,shape) in enumerate((
            ('decoder.input.dropout.0',residual),
            ('decoder.layer.0.attention.probability',(2,24,2048,2048)),
            ('decoder.layer.0.attention.output.0',residual),
            ('decoder.layer.0.mlp.output.0',residual),
        )))
    clock_args=(101,3,(SeedPhase('forward',1),),sites)
    legacy=PhasedDropoutController(PhasedDropoutPlan(*clock_args),model_seed=3407)
    actual=PhasedDropoutController(FunctionalForwardDropoutPlan(*clock_args),model_seed=3407)
    geometry=dict(B=2,S=2048,R=33,G=1)
    names=tuple(site.identity for site in sites)
    result=direct_threefry_inputs(actual.provenance(),(*names,names[1]),geometry)
    assert result['port_sites'][-1]==names[1]
    with pytest.raises(ValueError,match='observed physical B/S'):
        direct_threefry_inputs(actual.provenance(),names,dict(geometry,B=1))
    with pytest.raises(ValueError,match='first-consumption order'):
        direct_threefry_inputs(actual.provenance(),names[::-1],geometry)
    with pytest.raises(ValueError,match='outer batch operand or layer roster'):
        direct_threefry_inputs(legacy.provenance(),names,geometry)


def test_functional_fp32_dropout_retains_typed_divider_and_signed_zero():
    from tt_finetune.runtime.dense_phased_dropout import PhasedDropoutSite, phased_dropout_boundary

    shape = (3, 2, 32, 32)
    site = PhasedDropoutSite('attention.probability', 'forward', 0, .04, shape, 'f32', 'functional_dropout')
    value = torch.ones(shape, dtype=torch.float32)
    value[..., 0] = -1.0
    mask = torch.ones(shape, dtype=torch.bool)
    mask[..., 0] = False
    actual = phased_dropout_boundary(value, mask, site).view(torch.int32)
    assert site.uniform_bits == 23
    assert torch.all(actual[..., 0] == -2147483648)
    # 1 / float32(0.96) and float32(1 / 0.96) differ by a word.
    assert torch.all(actual[..., 1:] == 1065702742)
    bf16 = PhasedDropoutSite(site.identity, site.phase, site.ordinal, site.probability,
                             site.shape, 'bf16', 'functional_dropout')
    assert bf16.uniform_bits == 7


def test_promoted_functional_program_consumes_one_coefficient_and_additive_score():
    from tt_finetune.kernels.tt_lang_phased_dropout_boundary import functional_fp32_gain_bits
    from tt_finetune.kernels.tt_lang_two_axis_canonical_score import CanonicalScorePhases
    from tt_finetune.kernels.tt_lang_two_axis_head_parallel_phased import (
        HeadParallelMixedForwardPlan, HeadParallelMixedBackwardPlan)
    from tt_finetune.runtime.dense_two_axis_eager_attention import TwoAxisEagerPlan

    geometry = TwoAxisEagerPlan(3, 12, 160, 64, mask_fill=torch.finfo(torch.bfloat16).min)
    phases = CanonicalScorePhases((('mul', .125, torch.float32),), 1)
    options = dict(qkv_dtype=torch.float32, probability=.04, functional_fp32=True, score_phases=phases)
    forward = HeadParallelMixedForwardPlan(geometry, **options)
    assert forward.rng_plan.shape == (3, 12, 160, 160)
    gain = functional_fp32_gain_bits(.04)
    assert gain == 1065702742
    reader, compute, _ = (kernel['cpp_source'] for kernel in forward.program()['kernels'])
    assert f'?{gain:#x}u:0u' in reader
    score = compute.split('void score_tile()',1)[1].split('template <PoolType kind',1)[0]
    assert score.index('mul_unary_tile') < score.index('add_binary_tile')
    assert 'binary_max_tile' not in score
    probability = compute.split('void probability_tile()',1)[1].split('void value_tile',1)[0]
    assert probability.count('mul_binary_tile(0,1,0)') == 1
    assert 'mul_unary_tile' not in probability
    for phase in ('row_correction','dq','dkdv'):
        backward = HeadParallelMixedBackwardPlan(geometry, phase, **options)
        reader, compute, _ = (kernel['cpp_source'] for kernel in backward.program()['kernels'])
        assert f'?{gain:#x}u:0u' in reader
        dp = compute.split('void dropout_dp()',1)[1].split('}',1)[0]
        assert dp.count('mul_binary_tile(0,1,0)') == 1
        assert 'mul_unary_tile' not in dp
        gradient = compute.split('void score_gradient()',1)[1].split('template <uint32_t source',1)[0]
        assert gradient.count('mul_unary_tile') == 1
        assert 'cb_wait_front(23' not in gradient
        assert 'where_tile' not in gradient
