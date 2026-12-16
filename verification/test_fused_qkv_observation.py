import pytest
import torch

from tt_finetune.runtime.dense_qkv_observation import observe_fused_qkv_layout


@pytest.mark.parametrize('changed_member', [None, 'key', 'value'])
def test_true_batch_eager_mqa_observes_every_repeated_fused_channel(monkeypatch, changed_member):
    from transformers import GPTBigCodeConfig
    from transformers.models.gpt_bigcode import modeling_gpt_bigcode as original

    config = GPTBigCodeConfig(n_embd=768, n_head=12, n_layer=1, multi_query=True,
                              attn_pdrop=0.1, resid_pdrop=0.1)
    config._attn_implementation = 'eager'
    module = original.GPTBigCodeAttention(config, layer_idx=0).train()
    if changed_member is not None:
        repeat_kv = original.repeat_kv
        ports = iter(('key', 'value') * 2)

        def change_one_member(tensor, repeat):
            expanded = repeat_kv(tensor, repeat)
            if next(ports) == changed_member:
                member = expanded[:, 1:2]
                changed = torch.cat((member[..., 1:], member[..., :1]), dim=-1)
                return torch.cat((expanded[:, :1], changed, expanded[:, 2:]), dim=1)
            return expanded

        monkeypatch.setattr(original, 'repeat_kv', change_one_member)

    rng = torch.random.get_rng_state()
    observation = observe_fused_qkv_layout(module, projection_attribute='c_attn',
        query_heads=12, kv_heads=1, head_dimension=64, hidden_dimension=768, batch_size=7)

    assert torch.equal(torch.random.get_rng_state(), rng)
    if changed_member is not None:
        assert observation.layout is None
        assert 'repeated KV heads differ' in observation.reason
    else:
        assert observation.layout.ordering == 'concat_qkv'
        assert observation.intercepted_operation == 'grouped QK score and PV'
        fused = torch.arange(7 * 2 * 896, dtype=torch.float32).reshape(7, 2, 896)
        assert torch.equal(observation.layout.join(*observation.layout.split(fused)), fused)
