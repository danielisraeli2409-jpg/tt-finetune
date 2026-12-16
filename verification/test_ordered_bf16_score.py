import torch
from torch.overrides import TorchFunctionMode

from tt_finetune.runtime.dense_attention_semantics import observe_attention_execution_contract
from tt_finetune.runtime.dense_eager_mask import DenseEagerMaskContract
from tt_finetune.runtime.dense_score_pipeline import DenseOrderedScorePipeline, DenseScoreScalarPhase


class _ScoreObserved(Exception):
    pass


class _ObserveOriginalScore(TorchFunctionMode):
    def __torch_function__(self, function, types, args=(), kwargs=None):
        if function is torch.nn.functional.softmax:
            self.masked = args[0]
            self.softmax_dtype = kwargs['dtype']
            raise _ScoreObserved
        result = function(*args, **(kwargs or {}))
        if function is torch.matmul:
            self.raw = result
        return result


def test_existing_ordered_bf16_component_matches_original_eager_score_and_adjoint():
    from transformers import GPTBigCodeConfig
    from transformers.models.gpt_bigcode.modeling_gpt_bigcode import GPTBigCodeAttention, eager_attention_forward

    config = GPTBigCodeConfig(n_embd=768, n_head=12, n_layer=1, multi_query=True,
                              attn_pdrop=0.1, resid_pdrop=0.1)
    config._attn_implementation = 'eager'
    module = GPTBigCodeAttention(config, layer_idx=0).train()
    contract = observe_attention_execution_contract(module, projection_attributes={'qkv': 'c_attn'},
        query_heads=12, kv_heads=1, head_dimension=64, hidden_dimension=768,
        dropout_namespace='decoder.layer.0.attention')
    assert contract.score_scale_operations == (('mul', 0.125, torch.bfloat16),)
    assert contract.score_output_dtype == torch.bfloat16 and contract.softmax_input_dtype == torch.float32
    assert contract.probability_dropout.probability == 0.1

    generator = torch.Generator().manual_seed(37)
    query = torch.randn((2, 12, 4, 64), generator=generator, dtype=torch.bfloat16, requires_grad=True)
    key = torch.randn((2, 1, 4, 64), generator=generator, dtype=torch.bfloat16, requires_grad=True)
    value = torch.randn((2, 1, 4, 64), generator=generator, dtype=torch.bfloat16)
    causal = torch.ones((4, 4), dtype=torch.bool).tril()
    live_keys = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]], dtype=torch.bool)
    allowed = causal & live_keys[:, None]
    floor = torch.finfo(torch.bfloat16).min
    mask = torch.zeros((2, 1, 4, 4), dtype=torch.bfloat16).masked_fill(~allowed[:, None], floor)
    observation = _ObserveOriginalScore()
    try:
        with observation:
            eager_attention_forward(module, query, key, value, mask,
                                    scaling=module.scaling, dropout=module.attn_dropout)
    except _ScoreObserved:
        pass
    assert observation.softmax_dtype == torch.float32
    raw, masked = observation.raw, observation.masked
    phases = tuple(DenseScoreScalarPhase(*phase) for phase in contract.score_scale_operations)
    owner = DenseOrderedScorePipeline(DenseEagerMaskContract(
        None, 4, 'component', floor, 'additive', torch.bfloat16, mask_after_phase=1),
        score_dtype=torch.bfloat16, scalar_phases=phases, mask_after_phase=1)
    probability = torch.nn.functional.softmax(masked, dim=-1, dtype=torch.float32).to(torch.bfloat16)
    dp = torch.randn(probability.shape, generator=generator, dtype=torch.bfloat16)
    after_mask, = torch.autograd.grad(probability, masked, dp, retain_graph=True)
    expected_adjoint, = torch.autograd.grad(probability, raw, dp)
    assert after_mask.dtype == torch.bfloat16
    for batch in range(2):
        for head in range(12):
            forward = owner.forward(raw[batch, head], allowed[batch])
            backward = owner.backward(after_mask[batch, head], raw[batch, head], allowed[batch])
            assert torch.equal(forward.view(torch.int16), masked[batch, head].view(torch.int16))
            assert torch.equal(backward.view(torch.int16), expected_adjoint[batch, head].view(torch.int16))

    # The additive mask adjoint is identity even for a finite injected gradient
    # at a masked position. This also checks rounding to signed BF16 zero.
    smallest_words = torch.tensor([0, -32768, 1, -32767], dtype=torch.int16).view(torch.bfloat16).repeat(4, 1)
    expected_forward = (smallest_words * 0.125 + mask[1, 0]).view(torch.int16)
    assert torch.equal(owner.forward(smallest_words, allowed[1]).view(torch.int16), expected_forward)
    expected = (smallest_words * 0.125).view(torch.int16)
    assert torch.equal(owner.backward(smallest_words, raw[1, 0], allowed[1]).view(torch.int16), expected)
