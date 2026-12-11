"""Regressions for malformed public inputs at their existing CPU boundaries."""

import bz2
import gzip
import lzma

import pytest

from tt_finetune import DataConfig, IA3Config, LoRAConfig, TrainingArguments
from tt_finetune.data import DatasetSource
from tt_finetune.text_data import DataError, SyntheticConfig, load_dataset


@pytest.mark.parametrize(
    ("filename", "compress"),
    [
        ("rows.jsonl", bytes),
        ("rows.jsonl.gz", gzip.compress),
        ("rows.ndjson.bz2", bz2.compress),
        ("rows.jsonl.xz", lzma.compress),
    ],
)
def test_jsonl_skip_keeps_records_after_decoding_error(tmp_path, filename, compress):
    raw = (
        '{"text":"café"}\r\n'.encode()
        + b'{"text":"\xff"}\n'
        + b'{"text":"next"}\r'
        + b'{broken json}\n'
        + b'{"text":"last"}'
    )
    path = tmp_path / filename
    path.write_bytes(compress(raw))
    records = load_dataset(DatasetSource(path, encoding="UTF8", on_error="skip"))
    assert [record["text"] for record in records] == ["café", "next", "last"]


def test_jsonl_record_and_raise_attribute_utf8_error_to_its_record(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_bytes(b'\xef\xbb\xbf{"text":"first"}\n{"text":"\xff"}\n{"text":"last"}')
    recorded = list(load_dataset(DatasetSource(path, encoding="utf-8-sig", on_error="record")))
    assert [record.get("text") for record in recorded] == ["first", None, "last"]
    assert recorded[1]["_ingestion_error"].endswith(":2: invalid UTF-8 text")
    assert recorded[1]["_raw"] == '{"text":"\ufffd"}\n'
    recorded[1]["_raw"].encode("utf-8")

    records = iter(load_dataset(DatasetSource(path, encoding="utf-8-sig")))
    assert next(records)["text"] == "first"
    with pytest.raises(DataError, match=":2: invalid UTF-8 text"):
        next(records)


def test_jsonl_preserves_alternative_encoding_and_size_limit(tmp_path):
    utf16 = tmp_path / "utf16.jsonl"
    utf16.write_text('{"text":"café"}\r{"text":"next"}\n', encoding="utf-16", newline="")
    records = load_dataset(DatasetSource(utf16, encoding="utf-16"))
    assert [row["text"] for row in records] == ["café", "next"]
    native_encoding = tmp_path / "native.jsonl"
    native_encoding.write_bytes(b'{"text":"first"}\n')
    for encoding in ("locale", None):
        records = load_dataset(DatasetSource(native_encoding, encoding=encoding))
        assert [row["text"] for row in records] == ["first"]

    oversize = tmp_path / "oversize.jsonl"
    oversize.write_bytes(b" " * (8 * 1024**2 + 1))
    with pytest.raises(DataError, match="record exceeds 8 MiB reader limit"):
        list(load_dataset(DatasetSource(oversize, on_error="skip")))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("gradient_checkpointing", "false"),
        ("auto_smoke", "false"),
        ("save_optimizer_state", "false"),
        ("per_device_train_batch_size", None),
    ],
)
def test_training_options_reject_wrong_types(field, value):
    with pytest.raises((TypeError, ValueError), match=field):
        TrainingArguments(output_dir="out", **{field: value})


def test_training_arguments_keep_legacy_whole_epochs_and_optional_limits():
    args = TrainingArguments.from_object(
        {"output_dir": "out", "num_train_epochs": 3.0, "max_steps": None,
         "max_seq_length": None, "max_grad_norm": None, "eval_strategy": "no"}
    )
    assert (args.num_train_epochs, args.max_steps, args.max_seq_length, args.max_grad_norm) == (
        3, None, None, None
    )
    assert type(args.num_train_epochs) is int
    assert args.eval_strategy == "none" and not args.eval_on_start and not args.eval_on_end


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"packing": 1}, "packing must"),
        ({"sequence_bucketing": 0}, "sequence_bucketing must"),
        ({"template_kwargs": {"enable_thinking": "false"}}, "enable_thinking must be boolean"),
        ({"column_mapping": {"text": 23}}, "column_mapping must have string values"),
        ({"formatting_func": str, "formatting_id": 23}, "formatting_id must be a string"),
    ],
)
def test_data_config_rejects_malformed_settings(settings, message):
    with pytest.raises((TypeError, ValueError), match=message):
        DataConfig(**settings)


def test_data_config_keeps_valid_enum_and_template_options():
    packed = DataConfig(packing=True, sequence_bucketing="auto",
                        template_kwargs={"enable_thinking": False, "custom_value": 7},
                        column_mapping={"text": "body"})
    assert packed.packing_strategy == "best_fit"
    assert packed.sequence_bucketing == "auto"
    assert packed.chat_template_enable_thinking is False
    assert packed.template_kwargs["custom_value"] == 7
    assert DataConfig(packing="auto", sequence_bucketing=False).sequence_bucketing is False


@pytest.mark.parametrize("adapter", [LoRAConfig, IA3Config])
def test_adapters_require_integer_decoder_layer_indexes(adapter):
    with pytest.raises(ValueError, match="layers_to_transform"):
        adapter(layers_to_transform=[True])
    assert adapter(layers_to_transform=[0, 2]).layers_to_transform == (0, 2)


def test_lora_rejects_nonfinite_group_multiplier():
    with pytest.raises(ValueError, match="lora_plus_lr_ratio"):
        LoRAConfig(lora_plus_lr_ratio=float("nan"))
    assert LoRAConfig(lora_plus_lr_ratio=1.5).lora_plus_lr_ratio == 1.5


@pytest.mark.parametrize(
    ("adapter", "field"), [(LoRAConfig, "use_rslora"), (IA3Config, "init_ia3_weights")]
)
def test_adapter_boolean_options_reject_strings(adapter, field):
    with pytest.raises(TypeError, match=field):
        adapter(**{field: "false"})
    assert getattr(adapter(**{field: False}), field) is False


def test_dataset_source_requires_boolean_streaming():
    with pytest.raises(TypeError, match="streaming must be boolean"):
        DatasetSource([], streaming="false")
    assert DatasetSource([], streaming=True).streaming is True


def test_synthetic_limits_reject_fractional_retries_and_nonfinite_rates():
    with pytest.raises(DataError, match="retries must be a non-negative integer"):
        SyntheticConfig(retries=0.5)
    with pytest.raises(DataError, match="requests_per_minute must be a finite number"):
        SyntheticConfig(requests_per_minute=float("nan"))
    with pytest.raises(DataError, match="retry_backoff must be a finite number"):
        SyntheticConfig(retry_backoff=float("inf"))
    assert SyntheticConfig(retries=0, retry_backoff=0, requests_per_minute=1.5).retries == 0
