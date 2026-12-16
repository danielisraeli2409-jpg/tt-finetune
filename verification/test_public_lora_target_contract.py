import json
import subprocess

import pytest
import torch
from peft import PeftModel
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    AutoModelForCausalLM,
    GPT2Config,
    PreTrainedTokenizerFast,
    Qwen2Config,
)

from blacksmith.experiments.torch.qwen.configs import TrainingConfig
from blacksmith.models.torch.huggingface.hf_models import _apply_peft_adapter
from native_engine.direct_fit import direct_request
from native_engine.request import prepare_context_data
from native_engine.training import _export
from tt_finetune import DataConfig, FastTTModel, LoRAConfig, SFTTrainer, TrainingArguments


def _foundation(tmp_path, family):
    if family == "qwen":
        config = Qwen2Config(
            vocab_size=128, hidden_size=256, intermediate_size=512,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=256,
        )
    else:
        config = GPT2Config(
            vocab_size=128, n_embd=128, n_head=2, n_layer=2, n_positions=256,
        )
    model = AutoModelForCausalLM.from_config(config).bfloat16()
    path = tmp_path / family
    model.save_pretrained(path)
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "token": 2}, unk_token="[UNK]"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]",
                            pad_token="[PAD]").save_pretrained(path)
    return path


def _trainer(tmp_path, model, targets):
    return SFTTrainer(
        model=FastTTModel.from_pretrained(model, max_seq_length=128),
        train_dataset=[{"input_ids": [2] * 128}] * 5,
        adapter_config=LoRAConfig(r=8, lora_alpha=16, target_modules=targets),
        data_config=DataConfig(format="pretokenized", max_seq_length=128,
                               append_eos_token=False, packing=False),
        args=TrainingArguments(output_dir=tmp_path / "training", max_steps=5),
    )


def _trained_state(path, trainer, *, populate=False):
    request = direct_request(trainer, prepare_context_data(trainer), resume=False)
    assert request is not None
    config = TrainingConfig(**request[1])
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
    adapted = _apply_peft_adapter(model, config)
    trainable = {name: value for name, value in adapted.named_parameters() if value.requires_grad}
    if populate:
        with torch.no_grad():
            for index, parameter in enumerate(trainable.values(), start=1):
                parameter.fill_(index / 16)
                parameter.view(-1)[0] = -0.0
    return {name: value.detach().to(dtype=torch.bfloat16, copy=True) for name, value in trainable.items()}


def _trained_module_paths(state):
    modules = set()
    for name in state:
        path, separator, suffix = name.removeprefix("base_model.model.").rpartition(".lora_")
        assert separator and suffix in {"A.default.weight", "B.default.weight"}
        modules.add(path)
    assert len(state) == 2 * len(modules)
    return modules


@pytest.fixture(autouse=True)
def _offline_profile(tmp_path, monkeypatch):
    path = tmp_path / "runtime.json"
    path.write_text(json.dumps({"schema": "tt-finetune-native-launch-profile-v1"}))
    monkeypatch.setenv("TT_FINETUNE_NATIVE_RUNTIME_CONFIG", str(path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")


@pytest.mark.parametrize(("family", "targets", "expected_leaves"), [
    ("qwen", "auto", {"q_proj", "v_proj"}),
    ("qwen", ["auto"], {"q_proj", "v_proj"}),
    ("qwen", ["all-linear"], {"q_proj", "k_proj", "v_proj", "o_proj",
                               "gate_proj", "up_proj", "down_proj"}),
    ("gpt2", "auto", {"c_attn"}),
    ("gpt2", ["all-linear"], {"c_attn", "c_fc", "c_proj"}),
])
def test_public_training_and_export_use_the_same_lora_targets(tmp_path, family, targets, expected_leaves):
    path = _foundation(tmp_path, family)
    trainer = _trainer(tmp_path, path, targets)
    state = _trained_state(path, trainer, populate=True)
    modules = _trained_module_paths(state)
    assert {name.rsplit(".", 1)[-1] for name in modules} == expected_leaves
    support = SFTTrainer.supports(model=path, rank=8, sequence_length=128, target_modules=targets)
    assert set(support.lora_targets) == modules

    checkpoint = tmp_path / "completed.pth"
    torch.save({"model_state_dict": state}, checkpoint)
    exported = tmp_path / "exported"
    _export(trainer.model, trainer.tokenizer, checkpoint, exported, tmp_path / "export.log")
    tensors = load_file(exported / "adapter_model.safetensors")
    assert tensors.keys() == {name.replace(".default.weight", ".weight") for name in state}
    for name, reference in state.items():
        stored = tensors[name.replace(".default.weight", ".weight")]
        assert stored.dtype == torch.float32
        assert torch.equal(stored.contiguous().view(torch.uint8), reference.float().view(torch.uint8))

    original = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
    reloaded = PeftModel.from_pretrained(original, exported, is_trainable=True, autocast_adapter_dtype=False)
    reloaded_state = {name: value for name, value in reloaded.named_parameters() if value.requires_grad}
    assert reloaded_state.keys() == state.keys()
    for name, value in reloaded_state.items():
        assert torch.equal(value.float().view(torch.uint8), state[name].float().view(torch.uint8))


def test_public_auto_export_rejects_incompatible_or_incomplete_checkpoint(tmp_path):
    path = _foundation(tmp_path, "qwen")
    trainer = _trainer(tmp_path, path, "auto")
    explicit = _trainer(tmp_path, path, ["all-linear"])
    state = _trained_state(path, explicit)
    missing = dict(_trained_state(path, trainer))
    missing.pop(next(iter(missing)))
    for name, invalid, diagnostic in (
        ("broader", state, "Unsupported unexpected keys (20)"),
        ("missing", missing, "Missing trainable keys (1)"),
    ):
        checkpoint = tmp_path / f"{name}.pth"
        torch.save({"model_state_dict": invalid}, checkpoint)
        log = tmp_path / f"{name}.log"
        output = tmp_path / name
        with pytest.raises(subprocess.CalledProcessError):
            _export(trainer.model, trainer.tokenizer, checkpoint, output, log)
        assert diagnostic in log.read_text()
        assert not output.exists()
