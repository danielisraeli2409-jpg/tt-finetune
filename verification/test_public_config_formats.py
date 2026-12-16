"""The trainer and CLI share a strict, lossless configuration reader."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import tt_finetune as tt
from tt_finetune.public_config import read_config


class PublicConfigFormats(unittest.TestCase):
    def test_public_roundtrip(self):
        with TemporaryDirectory() as folder:
            trainer = tt.SFTTrainer(
                model=tt.FastTTModel.from_pretrained("example/model", max_seq_length=128),
                train_dataset=[{"text": "on"}],
                args=tt.TrainingArguments(
                    output_dir=folder, max_steps=5, max_seq_length=128,
                    adam_epsilon=1e-6, learning_rate=1e-5,
                ),
            )
            yaml_path = trainer.save_config(Path(folder) / "trainer.yaml")
            json_path = trainer.save_config(Path(folder) / "trainer.JSON")
            self.assertEqual(json.loads(json_path.read_text()), read_config(yaml_path))
            for path in (json_path, yaml_path):
                restored = tt.SFTTrainer.from_yaml(path)
                self.assertEqual(restored.args.adam_epsilon, 1e-6)
                self.assertEqual(restored.args.learning_rate, 1e-5)
                self.assertEqual(restored.model.name_or_path, "example/model")

    def test_reject_invalid_json_before_trainer_construction(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trainer.json"
            for text, error in (
                ('{"args":{"a":0,"a":1}}', "Duplicate"),
                ("a: 1", "Expecting value"),
                ("[]", "must be a mapping"),
                ('{"args":{"x":NaN}}', "Non-finite"),
                ('{"args":{"x":Infinity}}', "Non-finite"),
                ('{"args":{"x":-Infinity}}', "Non-finite"),
                ('{"args":{"x":1e400}}', "Non-finite"),
            ):
                with self.subTest(text=text):
                    path.write_text(text)
                    with self.assertRaisesRegex((ValueError, TypeError), error):
                        tt.SFTTrainer.from_yaml(path)
