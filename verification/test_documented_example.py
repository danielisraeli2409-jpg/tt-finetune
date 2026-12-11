"""Exercise the published example without compilation, hardware or downloads."""
import os
from pathlib import Path
import subprocess
import sys

import yaml

from tt_finetune import DataConfig, FastTTModel, LoRAConfig, SFTTrainer, TTTrainer, TrainingArguments


def test_public_api_contract():
    assert TTTrainer is SFTTrainer
    assert FastTTModel is not None
    assert TrainingArguments(output_dir="unused", max_steps=5).max_steps == 5
    assert DataConfig(format="text", loss="causal").loss == "causal"
    assert LoRAConfig(r=8, target_modules="all-linear").r == 8


def test_example_writes_cpu_only_config(tmp_path):
    example = (Path(__file__).resolve().parents[1]
               / "tools/wheel_release/release_bundle/examples/train.py")
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_DATASETS_OFFLINE="1")
    result = subprocess.run(
        [sys.executable, str(example), "--write-config-only"],
        cwd=tmp_path, env=env, text=True, capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    doc = yaml.safe_load((tmp_path / "training.yaml").read_text())
    targets = doc["adapter"]["target_modules"]
    assert targets in ("all-linear", ["all-linear"])
    assert doc["data"]["format"] == "text"
    assert doc["data"]["loss"] == "causal"
    assert doc["training"]["max_steps"] == 5
    assert not (tmp_path / "qwen-lora-run").exists()
    assert not (tmp_path / "qwen-adapter").exists()
