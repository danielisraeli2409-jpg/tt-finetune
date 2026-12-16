"""Run an exact staged workload through the frozen installed public trainer."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys
import time


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, default=str)
        stream.write("\n")


def run(stage, output, *, construct_only):
    from importlib.metadata import version

    import native_engine
    import tt_finetune
    from tt_finetune import DataConfig, FastTTModel, LoRAConfig, SFTTrainer, TokenizerHandle, TrainingArguments

    request_path = stage / "REQUEST.json"
    input_path = stage / "INPUTS.json"
    request = json.loads(request_path.read_text())
    inputs = json.loads(input_path.read_text())
    if version("tt-finetune") != request["distribution_version"]:
        raise ValueError("Installed distribution differs from the frozen release")
    package_origins = {
        name: str(Path(module.__file__).resolve())
        for name, module in (("tt_finetune", tt_finetune), ("native_engine", native_engine))
    }
    if any(not Path(origin).is_relative_to(Path(sys.prefix).resolve()) for origin in package_origins.values()):
        raise ValueError("Public or Native code did not load from the installed venv")
    if not (digest(request_path) == inputs["request_sha256"]
            and digest(stage / request["dataset"]) == inputs["dataset_sha256"]):
        raise ValueError("Prepared public request or data bytes changed")
    snapshot = stage / inputs["snapshot"]
    if snapshot.name != request["revision"]:
        raise ValueError("Pinned model snapshot does not match the public request")
    for name, item in inputs["model_files"].items():
        path = snapshot / name
        if path.is_symlink() or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Staged model file changed: {name}")

    workers = []

    def audit(event, values):
        if event != "subprocess.Popen" or not isinstance(values[1], (list, tuple)):
            return
        command = values[1]
        if "-m" in command and command.index("-m") + 1 < len(command):
            worker = command[command.index("-m") + 1]
            if worker.startswith(("native_engine", "tt_finetune")):
                workers.append(worker)
            if worker == "tt_finetune.native_source_worker":
                raise RuntimeError("Public training attempted to run Source")

    sys.addaudithook(audit)
    output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    settings = request["args"]
    receipt = dict(
        case=request["case"], checkpoint=request["checkpoint"], revision=request["revision"],
        distribution_version=request["distribution_version"], expected_updates=settings["max_steps"],
        request_sha256=inputs["request_sha256"], dataset_sha256=inputs["dataset_sha256"],
        installed_imports=package_origins, frozen_commit=request["frozen_commit"],
        public_train_called=False,
    )
    if not construct_only:
        write(output / "FIRST_ATTEMPT_STARTED.json", receipt)
    try:
        tokenizer = request.get("tokenizer")
        if tokenizer is not None:
            tokenizer = dict(tokenizer)
            if tokenizer.pop("staged_local_path", False):
                tokenizer["name_or_path"] = str(stage / tokenizer["name_or_path"])
        training = dict(output_dir=str(output / "training"),
                        compile_cache_dir=str(output / "compile-cache"), **settings)
        dataset = str(stage / request["dataset"])
        if request.get("public_yaml"):
            path = output / "relocated.yaml"
            write(path, dict(model=dict(name_or_path=request["checkpoint"], revision=request["revision"],
                                        **request["model_options"]),
                             tokenizer=tokenizer, train_dataset=dataset, data=request["data_config"],
                             adapter=request["adapter_config"], training=training))
            receipt.update(entry_point="SFTTrainer.from_yaml", relocated_sha256=digest(path))
            trainer = SFTTrainer.from_yaml(path)
        else:
            model = FastTTModel.from_pretrained(
                request["checkpoint"], revision=request["revision"], **request["model_options"],
            )
            trainer = SFTTrainer(
                model=model, tokenizer=TokenizerHandle(**tokenizer) if tokenizer is not None else None,
                train_dataset=dataset, adapter_config=LoRAConfig(**request["adapter_config"]),
                data_config=DataConfig(**request["data_config"]), args=TrainingArguments(**training),
            )
        if construct_only:
            tokenizer = trainer.tokenizer.load()
            receipt.update(status="constructed", tokenizer_class=type(tokenizer).__name__,
                           architecture_support_is_static=True)
        else:
            fit_started = time.monotonic()
            receipt["public_train_called"] = True
            result = trainer.train()
            receipt.update(fit_elapsed_seconds=time.monotonic() - fit_started,
                           metrics=str(Path(result.metrics_path).resolve()),
                           execution=trainer.execution_report())
            receipt.update(status="returned", export=str(trainer.save_pretrained(output / "adapter")))
    except BaseException as error:
        receipt.update(status="error", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        receipt.update(total_elapsed_seconds=time.monotonic() - started, worker_modules=workers)
        output_name = "CONSTRUCTOR_RESULT.json" if construct_only else "PUBLIC_FIT_RESULT.json"
        write(output / output_name, receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--construct-only", action="store_true")
    options = parser.parse_args()
    run(options.stage.resolve(strict=True), options.output.resolve(), construct_only=options.construct_only)
