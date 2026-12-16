from functools import wraps
import inspect
import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import FalconConfig, FalconForCausalLM
from tt_finetune.runtime.dense_frame_fused_sdpa import observe_frame_fused_sdpa
from tt_finetune.runtime.dense_state import collect_dense_state


@pytest.fixture
def loaded():
    config=FalconConfig(hidden_size=128,num_attention_heads=2,num_hidden_layers=2,vocab_size=32,
        alibi=True,multi_query=False,parallel_attn=False,bias=True,attention_dropout=0.,hidden_dropout=0.,
        attn_implementation="sdpa")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(732)
        model=get_peft_model(FalconForCausalLM(config),LoraConfig(r=4,target_modules="all-linear")).bfloat16()
    state=collect_dense_state(model)
    frame=(torch.arange(32)[None,:] < torch.tensor([32,27,19])[:,None]).long()
    return model,state,frame


def test_observe_both_frozen_edges_through_real_block(loaded):
    model,state,frame=loaded
    frozen,callers=observe_frame_fused_sdpa(model,state,frame)
    assert [c.layout.ordering for c in callers]==["kv_grouped_qkv"]*2
    for i,c in enumerate(callers):
        assert c.scale is None and c.frozen_argument_names==("alibi",)
        assert c.gradient_join=="disjoint_zero_filled_addition"
        assert frozen.argument(i,"alibi",attention_mask=frame).shape==(6,1,32)
        assert frozen.tables[c.mask_table][1] is frozen.argument(i,"attention_mask",attention_mask=frame)


@pytest.mark.parametrize("change",["double_bias","missing_mask"])
def test_changed_sdpa_mask_is_rejected(loaded,monkeypatch,change):
    model,state,frame=loaded
    layer=type(model.get_submodule(state.mapping.layers[0].attention_path))
    original=layer.forward

    @wraps(original)
    def modified(self,*args,**kwargs):
        mask=kwargs.get("attention_mask")
        if mask is not None:
            if change=="missing_mask":
                kwargs['attention_mask']=None
            else:
                kwargs['attention_mask']=mask+mask
        return original(self,*args,**kwargs)
    monkeypatch.setattr(layer,"forward",modified)
    with pytest.raises(ValueError,match="unchanged full head-specific|requires the explicit mask"):
        observe_frame_fused_sdpa(model,state,frame)


def test_missing_branch_argument_is_rejected_at_attention_input(loaded, monkeypatch):
    model, state, frame = loaded
    block = type(model.get_submodule(state.mapping.layers[0].path))
    original = block.forward

    @wraps(original)
    def modified(self, *args, **kwargs):
        bound = inspect.signature(original).bind(self, *args, **kwargs)
        if bound.arguments.get("attention_mask") is not None:
            bound.arguments["alibi"] = None
        return original(*bound.args, **bound.kwargs)

    monkeypatch.setattr(block, "forward", modified)
    with pytest.raises(ValueError, match="actual attention caller changes its frozen alibi"):
        observe_frame_fused_sdpa(model, state, frame)
