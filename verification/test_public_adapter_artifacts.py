from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tt_finetune import FastTTModel, SFTTrainer


def test_public_saved_tokenizer_pathlike_and_explicit_dtype(tmp_path):
    tokenizer_path = tmp_path / "tokenizer"
    model = FastTTModel.from_pretrained("test/model", tokenizer=tokenizer_path)
    assert model.get_tokenizer().name_or_path == str(tokenizer_path)
    rows = [{"text": "prepared later"}]
    trainer = SFTTrainer(model=model, train_dataset=rows, tokenizer=tokenizer_path)
    assert trainer.tokenizer.worker_loading_settings() == model.get_tokenizer().worker_loading_settings()
    with pytest.raises(ValueError, match="conflicts"):
        SFTTrainer(model=model, train_dataset=rows, tokenizer=tmp_path / "other")
    with pytest.raises(ValueError, match="BF16"):
        FastTTModel.from_pretrained("test/model", dtype="")


def test_model_inspect_and_merge_share_pinned_hub_adapter_identity(tmp_path, monkeypatch):
    from huggingface_hub import constants

    from tt_finetune import adapters

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    repo_id, revision = "public-fixture/adapter", "2c" * 20
    repo = Path(constants.HF_HUB_CACHE) / "models--public-fixture--adapter"
    snapshot = repo / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(revision)
    (snapshot / "adapter_config.json").write_text(
        '{"peft_type":"LORA","r":2,"lora_alpha":4,"target_modules":["q_proj"]}')
    save_file({"adapter.fixture.weight": torch.ones(2)}, snapshot / "adapter_model.safetensors")
    base = FastTTModel.from_pretrained("public-fixture/base", revision="3d" * 20)
    bound = base.load_adapter(repo_id, revision=revision)
    assert bound.adapter_revision == revision
    explicit = base.inspect_adapter(repo_id)
    assert explicit == bound.inspect_adapter()
    assert explicit.path == snapshot and explicit.rank == 2
    assert base.inspect_adapter(snapshot / "adapter_config.json") == explicit

    def verify_merge(**kwargs):
        assert Path(kwargs["adapter"]) == snapshot
        assert kwargs["revision"] == base.revision
        return kwargs["output_dir"]

    monkeypatch.setattr(adapters, "merge_adapter", verify_merge)
    output = tmp_path / "merged"
    assert base.merge_adapter(output, path_or_id=repo_id) == output
    with pytest.raises(FileNotFoundError):
        base.inspect_adapter(tmp_path / "missing-local")
