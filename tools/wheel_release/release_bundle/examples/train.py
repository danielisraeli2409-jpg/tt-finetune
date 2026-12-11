"""Train a small BF16 LoRA adapter through the ordinary public API."""

import argparse
import json

from tt_finetune import DataConfig, FastTTModel, LoRAConfig, SFTTrainer, TrainingArguments


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write-config-only", action="store_true")
    action.add_argument("--stop-after", type=int)
    action.add_argument("--resume", action="store_true")
    options = parser.parse_args()

    model = FastTTModel.from_pretrained(
        "Qwen/Qwen2.5-0.5B",
        revision="060db6499f32faf8b98477b0a26969ef7d8b9987",
        max_seq_length=128,
        dtype="bfloat16",
    )
    records = [
        {"prompt": "What is 2 + 2?", "response": "4."},
        {"prompt": "Name a planet in our solar system.", "response": "Mars."},
        {"prompt": "What is the capital of Japan?", "response": "Tokyo."},
        {"prompt": "Name a programming language.", "response": "Python."},
        {"prompt": "What day comes after Friday?", "response": "Saturday."},
    ]
    trainer = SFTTrainer(
        model=model,
        train_dataset=records,
        adapter_config=LoRAConfig(r=8, lora_alpha=16, target_modules="auto"),
        data_config=DataConfig(
            format="prompt_response",
            packing=False,
            sequence_bucketing=False,
            max_seq_length=128,
        ),
        args=TrainingArguments(
            output_dir="qwen-lora-run",
            max_steps=5,
            per_device_train_batch_size=1,
            learning_rate=2e-4,
            logging_steps=1,
            save_strategy="steps",
            save_steps=2,
            save_optimizer_state=True,
        ),
    )

    trainer.save_config("training.yaml")
    if options.write_config_only:
        return

    trainer.train(
        resume_from_checkpoint=options.resume,
        stop_after=options.stop_after,
    )
    print(json.dumps(trainer.execution_report(), indent=2, default=str))
    if options.stop_after is None:
        trainer.save_pretrained("qwen-adapter")


if __name__ == "__main__":
    main()
