"""Public CLI reports use the selected adapter defaults and strict JSON."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from transformers import LlamaConfig


class PublicSupportCLI(unittest.TestCase):
    def test_adapter_defaults_and_rejected_scores(self):
        def strict_json(token):
            self.fail(f"Unexpected non-JSON number {token}")

        with TemporaryDirectory() as tmp:
            LlamaConfig(vocab_size=128, hidden_size=128, intermediate_size=256,
                        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
                        max_position_embeddings=256).save_pretrained(tmp)
            def query(*options, expected_code=0):
                command = [str(Path(sys.executable).parent / "tt-finetune"), "supports", tmp,
                           "--sequence-length", "128", *options]
                call = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(call.returncode, expected_code, call.stdout + call.stderr)
                return json.loads(call.stdout, parse_constant=strict_json)

            implicit = query("--adapter-type", "ia3")
            explicit = query("--adapter-type", "ia3", "--targets", "ia3")
            self.assertEqual(implicit, explicit)
            self.assertTrue(implicit["supported"])
            invalid = query("--adapter-type", "ia3", "--targets", "q_proj", "v_proj",
                            "--feedforward-targets", "down_proj", expected_code=2)
            self.assertIn("subset", invalid["reason"])
            report = query("--adapter-type", "rslora")
            self.assertTrue(report["supported"])
            unscored = [row for row in report["automatic_plan"]["candidate_audit"]
                        if row["analytical_score"] is None]
            self.assertTrue(unscored)
            self.assertTrue(all(not row["admitted"] and row["rejection_reasons"] for row in unscored))


if __name__ == "__main__":
    unittest.main()
