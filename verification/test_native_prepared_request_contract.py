import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, PreTrainedTokenizerFast, Qwen2Config, Starcoder2Config

from native_engine.direct_fit import direct_request
from native_engine.request import RequestContext, TrainingRequest, prepare_context_data, selected_layerwise, training_checkpoint
from native_engine.training import verify_request_geometry
from tt_finetune.architecture import describe_config
from tt_finetune.runtime.dense_two_axis_affine_gated_attention import (
    CANDIDATE_POLICY, affine_gated_sequence_matches,
)
from tt_finetune.runtime.execution_planner import plan_execution
from tt_finetune.runtime.native_checkpoint_identity import pin_trainer_checkpoint
from tt_finetune.runtime.native_prepared_data import observed_fixed_padded_sequence, physical_native_batch
from tt_finetune.runtime.native_source_policy import padded_single_batch_loss_geometry
from tt_finetune.runtime.physical_geometry import SequenceGeometry
from tt_finetune.runtime.resident_training_ops import _validate_resident_logical_ceiling
from tt_finetune.runtime.streamed_executor import streamed_data_geometry
from tt_finetune.text_data import prepare_data


@pytest.fixture
def checkpoint(tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    model_path = hub / "models--fixture--checkpoint"
    revision = "12" * 20
    snapshot = model_path / "snapshots" / revision
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text('{"model_type":"gpt2"}')
    save_file({"fixture.weight": torch.zeros(1)}, snapshot / "model.safetensors")
    refs = model_path / "refs"
    refs.mkdir()
    (refs / "main").write_text(revision)
    tokenizer = Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1, "token": 2}, unk_token="[UNK]"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]",
                            pad_token="[PAD]").save_pretrained(snapshot)
    profile = tmp_path / "runtime.json"
    profile.write_text(json.dumps({"schema": "tt-finetune-native-launch-profile-v1",
                                   "model_cache_roots": [str(hub)]}))
    monkeypatch.setenv("TT_FINETUNE_NATIVE_RUNTIME_CONFIG", str(profile))
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    return snapshot, revision


def context_for(model, *, logical, multiple, batch=1, tokenizer=None, memory_mode="auto"):
    rows = [{"input_ids": [2] * logical, "labels": [2] * logical}] * batch
    return RequestContext(TrainingRequest(model=model, tokenizer=tokenizer, train_dataset=rows,
        args={"output_dir": "unused-host-output", "max_steps": 1, "per_device_train_batch_size": batch,
              "memory_mode": memory_mode},
        data_config={"max_seq_length": logical, "format": "pretokenized", "packing": False,
                     "pad_to_multiple_of": multiple, "append_eos_token": False,
                     "tokenization_workers": 0, "dataloader_workers": 0}))


@pytest.mark.parametrize("loader_input", ["name", "descriptor", "explicit_tokenizer"])
def test_checkpoint_resolution_preserves_default_and_explicit_tokenizer(checkpoint, loader_input):
    snapshot, revision = checkpoint
    model = "fixture/checkpoint"
    tokenizer = None
    if loader_input == "descriptor":
        model = {"name_or_path": model}
    elif loader_input == "explicit_tokenizer":
        tokenizer = {"name_or_path": str(snapshot)}
    context = context_for(model, logical=129, multiple=1, tokenizer=tokenizer)
    assert pin_trainer_checkpoint(context, resolve_snapshot=True) == (snapshot, revision)
    assert training_checkpoint(context, {"model_cache_roots": [str(snapshot.parents[2])]}) == (snapshot, revision)
    assert context.model.revision == revision
    assert context.tokenizer.revision == (None if tokenizer is not None else revision)
    assert (context._worker_tokenizer is None) == (tokenizer is None)


@pytest.mark.parametrize("weight_format", ["single", "sharded", "legacy_sharded"])
def test_training_resolves_missing_hub_weights(checkpoint, monkeypatch, weight_format):
    from huggingface_hub import HfApi

    snapshot, revision = checkpoint
    (snapshot / "model.safetensors").unlink()
    available = set()
    if weight_format == "single":
        missing = "model.safetensors"
    else:
        name = "model.safetensors" if weight_format == "sharded" else "pytorch_model.bin"
        stem, suffix = name.split(".")
        first = f"{stem}-00001-of-00002.{suffix}"
        missing = f"{stem}-00002-of-00002.{suffix}"
        index = f"{name}.index.json"
        (snapshot / index).write_text(json.dumps({"weight_map": {"a": first, "b": missing}}))
        (snapshot / first).touch()
        available.update((first, index))
    # An unrelated safetensors file in a repository with legacy base weights
    # does not determine which base model format gets downloaded.
    available.update((missing, "adapter_model.safetensors", "config.json"))
    metadata = SimpleNamespace(sha=revision, siblings=[
        SimpleNamespace(rfilename=name) for name in sorted(available)
    ])
    monkeypatch.setattr(HfApi, "model_info", lambda *args, **kwargs: metadata)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    downloads = []

    def download(name, *, revision, allow_patterns):
        assert name == "fixture/checkpoint"
        assert revision == metadata.sha
        assert ("*.safetensors" in allow_patterns) == (weight_format != "legacy_sharded")
        (snapshot / missing).touch()
        downloads.append(missing)
        return str(snapshot)

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    context = context_for("fixture/checkpoint", logical=128, multiple=1)
    assert pin_trainer_checkpoint(context, resolve_snapshot=True) == (snapshot, revision)
    assert pin_trainer_checkpoint(context, resolve_snapshot=True) == (snapshot, revision)
    assert downloads == [missing]


def test_offline_checkpoint_with_metadata_only_fails_as_dependency(checkpoint, monkeypatch):
    from tt_finetune.errors import TTDependencyError
    from tt_finetune.runtime.native_source_capture import pinned_checkpoint

    snapshot, revision = checkpoint
    (snapshot / "model.safetensors").unlink()
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda *a, **kw: str(snapshot))
    context = context_for("fixture/checkpoint", logical=128, multiple=1)
    profile = {"model_cache_roots": [str(snapshot.parents[2])]}
    assert pinned_checkpoint(context.model, profile, require_weights=False) == (snapshot, revision)
    with pytest.raises(TTDependencyError, match=r"Incomplete offline checkpoint cache.*missing model.safetensors"):
        pinned_checkpoint(context.model, profile)


def test_public_static_plan_does_not_prepare_training_data(checkpoint, monkeypatch):
    from tt_finetune import DataConfig, FastTTModel, LoRAConfig, SFTTrainer, TrainingArguments

    snapshot, revision = checkpoint
    (snapshot / "model.safetensors").unlink()
    model = FastTTModel.from_pretrained(snapshot, revision=revision, max_seq_length=128)
    trainer = SFTTrainer(model=model, adapter_config=LoRAConfig(),
        train_dataset=[{"text": "test"}], args=TrainingArguments(output_dir="unused-host-output", max_steps=5),
        data_config=DataConfig(packing=True))

    def require_training_data():
        pytest.fail("the static plan touched the training backend")

    monkeypatch.setattr(trainer, "_prepare_engine_data", require_training_data)
    assert trainer.plan()["automatic_plan"]
    assert trainer._backend is None


def test_public_static_plan_reports_the_rankless_token_row_contract(tmp_path):
    from tt_finetune import FastTTModel, SFTTrainer, token_row_training_model

    contract = tmp_path / "token_contract.json"
    contract.write_text(json.dumps({"base_vocab_size": 10, "foundation_vocab_size": 11}))
    model = token_row_training_model(FastTTModel.from_pretrained("fixture/checkpoint"),
                                     token_contract_path=contract)
    trainer = SFTTrainer(model=model, train_dataset=[{"input_ids": [1, 10], "labels": [1, 10]}])

    inspection = trainer.plan()
    assert inspection["adapter_type"] == "token_rows"
    assert inspection["rank"] is None
    assert inspection["supported"] is False
    assert "adapter_type='token_rows'" in inspection["reason"]
    assert inspection["evidence"] == "requires_loaded_numerical_contract"
    assert trainer._backend is None


@pytest.mark.parametrize("logical,multiple,physical", [
    (129, 1, 160), (129, 64, 192), (128, 96, 192), (137, 64, 192),
])
def test_exact_prepared_padding_matches_selection_loss_and_binding(checkpoint, logical, multiple, physical):
    snapshot, _ = checkpoint
    context = context_for(str(snapshot), logical=logical, multiple=multiple)
    plan = prepare_context_data(context)
    data = context.data_config
    requirements, cadence = data._native_input_requirements, data._native_geometry_cadence
    assert observed_fixed_padded_sequence(plan, requirements, cadence) == physical
    loss = padded_single_batch_loss_geometry(cadence["shapes"],
        SimpleNamespace(batch_size=1, max_length=logical, dtype="bf16"),
        {"input_requirements": requirements, "initial_optimizer_step": 0},
        pad_to_multiple_of=multiple)
    assert loss == {"logical_sequence": logical, "physical_sequence": physical}
    with plan.batches() as cursor:
        frame = physical_native_batch(next(cursor), pad_id=plan.tokenizer.pad_token_id,
                                      logical_ceiling=logical)
    assert frame.input_ids[0] == [2] * logical + [1] * (physical - logical)
    assert frame.labels[0][logical:] == [-100] * (physical - logical)
    assert frame.attention_mask[0][logical:] == [0] * (physical - logical)
    request = {"adapter": {"r": 8}, "training": {"per_device_train_batch_size": 1},
               "data": {"max_seq_length": logical, "pad_to_multiple_of": multiple}}
    program = {"geometry": {"R": 8, "B": 1, "S": physical},
               "input_geometry": {"logical_sequence_ceiling": logical,
                                  "physical_sequence_ceiling": physical,
                                  "actual_source_frames": cadence["shapes"],
                                  "padding_is_not_supervised_context": True}}
    verify_request_geometry(program, request)
    program["input_geometry"]["collation_padding_multiple"] = multiple + 1
    with pytest.raises(ValueError, match="different logical/physical geometry"):
        verify_request_geometry(program, request)
    program["input_geometry"]["collation_padding_multiple"] = multiple
    assert observed_fixed_padded_sequence(plan, requirements,
        {**cadence, "shapes": [[1, physical - 32]]}) is None
    assert observed_fixed_padded_sequence(plan, (*requirements, "dynamic_position_ids_v1"), cadence) is None
    program["geometry"]["S"] -= 32
    with pytest.raises(ValueError, match="different actual geometry"):
        verify_request_geometry(program, request)


@pytest.mark.parametrize("explicit_pad,fill", [(None, 3), ("[PAD]", 0)])
def test_padding_preserves_eos_labels_and_the_consumed_cursor(explicit_pad, fill):
    from tt_finetune.runtime.native_source_capture import _source_frame
    from tt_finetune.text_data.tokenization import tokenizer_identity

    backend = Tokenizer(WordLevel({"[PAD]": 0, "[UNK]": 1, "token": 2, "[EOS]": 3},
                                unk_token="[UNK]"))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                       eos_token="[EOS]", pad_token=explicit_pad)
    original = tokenizer_identity(tokenizer), tokenizer.get_vocab(), tokenizer.pad_token_id
    rows = [{"input_ids": [2, 3]}, {"input_ids": [2, 2, 3]}]

    def plan():
        return prepare_data(rows, tokenizer, dict(
            format="pretokenized", padding="fixed", pad_to_multiple_of=1,
            packing=False, append_eos_token=False,
        ), max_seq_length=33, gradient_accumulation_steps=2)

    prepared = plan()
    with prepared.batches() as cursor:
        batch = next(cursor)
        assert batch.input_ids == [[2, 3] + [fill] * 31]
        assert batch.labels == [[2, 3] + [-100] * 31]
        assert batch.attention_mask == [[1, 1] + [0] * 31]
        state = cursor.state_dict()
        frame = _source_frame(batch, prepared, requirements=())
        assert frame["input_ids"].tolist() == [[2, 3] + [fill] * 62]
        assert frame["labels"].tolist() == [[2, 3] + [-100] * 62]
        assert frame["attention_mask"].tolist() == [[1, 1] + [0] * 62]
        assert cursor.state_dict() == state
        expected_batch, expected_cursor = next(cursor), cursor.state_dict()
    with plan().batches(state=state) as resumed:
        assert next(resumed) == expected_batch
        assert resumed.state_dict() == expected_cursor
    assert (tokenizer_identity(tokenizer), tokenizer.get_vocab(), tokenizer.pad_token_id) == original


def test_external_default_mlp_resolves_to_the_normalized_topology():
    from transformers import Starcoder2Config

    config = Starcoder2Config()
    expected = describe_config(config, dtype="bfloat16")
    config.mlp_type = "default"
    assert expected.mlp_kind == "ordinary"
    assert describe_config(config, dtype="bfloat16") == expected
    config.mlp_type = "unknown_owner"
    with pytest.raises(ValueError, match="unsupported MLP kind: unknown_owner"):
        describe_config(config, dtype="bfloat16")


def test_explicit_embedding_multiplier_reaches_the_existing_descriptor():
    from transformers import GraniteConfig

    config = GraniteConfig(embedding_multiplier=12.0)
    descriptor = describe_config(config, dtype="bfloat16")
    assert descriptor.embedding_scale == 12.0
    assert descriptor.to_dict()["embedding_scale"] == 12.0


def test_host_binary_snapshot_failure_is_not_classified_as_device_oom():
    from tt_finetune.errors import TTRuntimeError, classify_runtime_error

    for detail in ("Cannot allocate Native binary snapshot",
                   "Native HOST binary snapshot memfd_create: Too many open files"):
        error = classify_runtime_error(detail)
        assert isinstance(error, TTRuntimeError)
        assert detail in str(error)


def test_compiler_and_resident_inputs_use_prepared_physical_ceiling():
    architecture = describe_config(LlamaConfig(
        hidden_size=256, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, vocab_size=256), dtype="bfloat16")
    original = plan_execution(architecture, rank=17, batch_size=2, sequence_length=129)
    plan = plan_execution(architecture, rank=17, batch_size=2, sequence_length=129,
                          sequence_padding_multiple=96)
    assert plan.sequence_length == original.sequence_length == 129
    assert plan.logical_tokens == original.logical_tokens == 258
    assert plan.physical_tokens == 384
    assert plan.sequence_geometry.physical_sequence_length == 192
    assert plan.estimated_device_bytes > original.estimated_device_bytes
    assert plan.to_dict()["sequence_padding_multiple"] == 96
    assert "sequence_padding_multiple" not in original.to_dict()
    report = {"bucketing": {"boundaries": [192], "planned_physical_sequence_buckets": [192]}}
    assert streamed_data_geometry(report, context_ceiling=plan.sequence_length,
                                 pad_to_multiple_of=plan.sequence_padding_multiple) == ((192,), 192)
    with pytest.raises(ValueError, match="context ceiling"):
        streamed_data_geometry(report, context_ceiling=original.sequence_length)

    batch = {"input_ids": torch.zeros((2, 192), dtype=torch.int64),
             "labels": torch.zeros((2, 192), dtype=torch.int64),
             "attention_mask": torch.ones((2, 192), dtype=torch.int64)}
    batch["labels"][:, 129:] = -100
    batch["attention_mask"][:, 129:] = 0
    contract = dict(logical_ceiling=129, physical_ceiling=192, ignored_index=-100, pad_to_multiple_of=96)
    assert _validate_resident_logical_ceiling(batch, **contract) == 129
    batch["labels"][0, -1] = 0
    with pytest.raises(ValueError, match="ignored labels"):
        _validate_resident_logical_ceiling(batch, **contract)
    batch["labels"][0, -1] = -100
    batch["attention_mask"][0, -1] = 1
    with pytest.raises(ValueError, match="must be masked"):
        _validate_resident_logical_ceiling(batch, **contract)


@pytest.fixture
def streamed_checkpoint(checkpoint):
    snapshot, _ = checkpoint
    Qwen2Config(vocab_size=151936, hidden_size=896, intermediate_size=4864, num_hidden_layers=24,
        num_attention_heads=14, num_key_value_heads=2, max_position_embeddings=512).save_pretrained(snapshot)
    return snapshot


@pytest.mark.parametrize("logical", [128, 256])
def test_layerwise_batched_tail_keeps_its_logical_attention_family(streamed_checkpoint, tmp_path, logical):
    from tt_finetune.runtime.public_bf16_nll_storage import BATCHED_WORD_HANDOFF_POLICY
    from tt_finetune.runtime.streamed_compiled_replay import SAFE_STREAMED_CONTRACT

    context = RequestContext(TrainingRequest(model=str(streamed_checkpoint),
        train_dataset=[{"input_ids": [2] * length} for length in (117, 119, 117)],
        args=dict(output_dir=str(tmp_path / "output"), compile_cache_dir=str(tmp_path / "cache"),
                  max_seq_length=logical, per_device_train_batch_size=2, max_steps=4, auto_smoke=False),
        data_config=dict(format="pretokenized", packing=False, padding="dynamic", pad_to_multiple_of=32,
                         append_eos_token=False, drop_last=False, tokenization_workers=0, dataloader_workers=0),
        adapter_config=dict(r=64, lora_alpha=64, target_modules=["all-linear"])))
    plan = prepare_context_data(context)
    assert context.data_config._native_physical_geometries == ((1, 128), (2, 128))
    backend = selected_layerwise(context, plan)
    if logical == 128:
        assert backend is None
        return

    assert backend._layerwise_physical_sequences == (128,)
    assert backend._layerwise_tail_geometries == ((1, 128),)
    memory = backend._memory_support().memory_breakdown
    assert memory["static_numerical_selection"]["contract"] == SAFE_STREAMED_CONTRACT
    assert memory["initial_geometry"]["sequence_length"] == 128
    assert memory["initial_geometry"]["batch_size"] == 2
    assert memory["geometry_cache_reserve_bytes"] > 0
    assert memory["selected_public_batched_loss_memory"]["policy"] == BATCHED_WORD_HANDOFF_POLICY
    assert memory["estimated_peak_bytes"] <= memory["guarded_dram_bytes"]


def test_dense_layerwise_candidate_keeps_observed_variable_buckets(checkpoint, tmp_path):
    from transformers import StableLmConfig

    snapshot, _ = checkpoint
    StableLmConfig(vocab_size=512, hidden_size=256, intermediate_size=512,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=512, partial_rotary_factor=0.5).save_pretrained(snapshot)
    context = RequestContext(TrainingRequest(model=str(snapshot), train_dataset=[
        {"input_ids": [2] * length} for length in (117, 145, 118, 203)],
        args=dict(output_dir=str(tmp_path / "output"), compile_cache_dir=str(tmp_path / "cache"),
                  max_seq_length=256, per_device_train_batch_size=1, max_steps=4, auto_smoke=False),
        data_config=dict(format="pretokenized", packing=False, sequence_bucketing=True,
                         sequence_buckets=[128, 256], padding="fixed", pad_to_multiple_of=32,
                         append_eos_token=False, tokenization_workers=0, dataloader_workers=0),
        adapter_config=dict(r=13, lora_alpha=13, target_modules=["all-linear"])))

    plan = prepare_context_data(context)
    assert context.data_config._native_physical_geometries == ((1, 128), (1, 256))
    candidate = selected_layerwise(context, plan)
    assert candidate._layerwise_loss == dict(policy="public_logits", batch=1, sequence=256, vocabulary=512)
    memory = candidate._memory_support().memory_breakdown
    assert memory["dense_layerwise"]["physical_sequences"] == [128, 256]
    assert "static_numerical_selection" not in memory
    assert memory["estimated_peak_bytes"] <= memory["guarded_dram_bytes"]


def test_streamed_prediction_preserves_and_validates_prepared_envelope(streamed_checkpoint):
    from tt_finetune.capabilities import query_support

    query = dict(model=str(streamed_checkpoint), rank=64, lora_alpha=64, target_modules=["all-linear"],
        sequence_length=256, batch_size=2, execution_memory_contract="streamed_v2",
        streamed_numerical_family="original_tt", streamed_reference_attention_backend="safe")
    legacy = query_support(**query, streamed_physical_sequences=(128,))
    assert "largest owner" in legacy.reason
    bounded = query_support(**query, streamed_physical_sequences=(128, 288),
                            streamed_prepared_geometry=SequenceGeometry(256, 32))
    assert "exceeds its prepared physical sequence envelope" in bounded.reason


def test_explicit_bf16_uses_same_direct_candidate_as_default(checkpoint):
    snapshot, _ = checkpoint
    contexts = [context_for(str(snapshot), logical=128, multiple=32, memory_mode=mode)
                for mode in ("auto", "bf16")]
    default, explicit = [direct_request(context, prepare_context_data(context), resume=False)
                         for context in contexts]
    assert default is not None
    assert explicit is not None
    assert explicit[1]["memory_mode"] == "bf16"
    assert {key: value for key, value in explicit[1].items() if key != "memory_mode"} == default[1]
    assert explicit[2:] == default[2:]


def test_ordinary_padded_grouped_dropout_reaches_loaded_direct_observation(checkpoint, tmp_path):
    snapshot, revision = checkpoint
    Starcoder2Config(hidden_size=512, intermediate_size=896, num_hidden_layers=3,
        num_attention_heads=8, num_key_value_heads=2, attention_dropout=0.1,
        residual_dropout=0.1, embedding_dropout=0.1).save_pretrained(snapshot)
    rows = [{"input_ids": [2] * length, "labels": [2] * length} for length in (183, 193)]
    arguments = dict(output_dir=str(tmp_path / "output"), max_steps=1, max_grad_norm=1.0,
        max_seq_length=193, per_device_train_batch_size=2, save_strategy="none")
    options = dict(model=str(snapshot), revision=revision, train_dataset=rows,
        adapter_config=dict(r=17, lora_alpha=17, target_modules=["all-linear"]),
        data_config=dict(format="pretokenized", pad_to_multiple_of=32, padding="fixed",
            append_eos_token=False, tokenization_workers=0, dataloader_workers=0))
    context = RequestContext(TrainingRequest(args=arguments, **options))
    selected = direct_request(context, prepare_context_data(context), resume=False)
    assert selected is not None
    assert selected[1]["lora_backend"] == "native_experimental"
    assert selected[2] == {"R": 17, "B": 2, "S": 224}
    assert selected[3] == revision

    context = RequestContext(TrainingRequest(args=dict(arguments, max_grad_norm=None), **options))
    assert direct_request(context, prepare_context_data(context), resume=False) is None


def test_public_ia3_default_uses_existing_native_candidate(streamed_checkpoint, tmp_path):
    from tt_finetune import DataConfig, FastTTModel, IA3Config, SFTTrainer, TrainingArguments

    model = FastTTModel.from_pretrained(streamed_checkpoint, max_seq_length=128)
    request = dict(args=TrainingArguments(output_dir=tmp_path / "output", max_steps=5),
                   train_dataset=[{"input_ids": [2] * 128}] * 5,
                   data_config=DataConfig(format="pretokenized", append_eos_token=False))
    trainers = [
        SFTTrainer(model=FastTTModel.with_ia3(model), **request),
        SFTTrainer(model=model, adapter_config=IA3Config(), **request),
        SFTTrainer(model=model, adapter_config=IA3Config(backend="auto"), **request),
        SFTTrainer(model=FastTTModel.with_ia3(model, backend="generic"), **request),
    ]
    selections = [direct_request(trainer, prepare_context_data(trainer), resume=False)
                  for trainer in trainers]
    expected = selections[2]
    assert expected is not None and expected[1]["adapter_type"] == "ia3"
    assert selections[:2] == [expected, expected]
    assert selections[3] is None


def test_paged_creator_numerics_allow_only_the_verified_leased_dram_endpoint(monkeypatch):
    from copy import deepcopy

    from native_engine import original_direct_paged as paged

    historical = {"system_desc": {"chip_descs": [{"dram_unreserved_base": 64,
        "dram_unreserved_end": 1024, "dram_channel_size": 2048}]},
        "programs": [{"operations": [{"value": 1.0}]}]}
    current = deepcopy(historical)
    current["system_desc"]["chip_descs"][0]["dram_unreserved_end"] = 960
    expected = {"complete_FlatBuffer": paged._digest(historical), "historical_dram_unreserved_end": 1024}
    descriptor = {"path": "leased", "sha256": "example"}
    monkeypatch.setattr(paged, "_decoded_payload", lambda *_: deepcopy(current))
    monkeypatch.setattr(paged, "_leased_system_descriptor", lambda *_: current["system_desc"])
    assert paged._check_creator_payload(None, None, None, expected, descriptor) == {
        "descriptor": descriptor, "dram_unreserved_end": 960}
    current["programs"][0]["operations"][0]["value"] = 2.0
    with pytest.raises(ValueError, match="complete raw numerical payload"):
        paged._check_creator_payload(None, None, None, expected, descriptor)
    monkeypatch.setattr(paged, "_leased_system_descriptor", lambda *_: historical["system_desc"])
    with pytest.raises(ValueError, match="disagrees with the leased compiler system descriptor"):
        paged._check_creator_payload(None, None, None, expected, descriptor)


def test_affine_gated_batch_uses_the_original_compact_bucket_contract():
    assert affine_gated_sequence_matches((128,), policy="legacy")
    assert not affine_gated_sequence_matches((128,), policy="legacy", batch_size=2)
    assert affine_gated_sequence_matches((192,), policy=CANDIDATE_POLICY, batch_size=2)
    assert not affine_gated_sequence_matches((128, 192), policy=CANDIDATE_POLICY, batch_size=2)
    assert not affine_gated_sequence_matches((129,), policy=CANDIDATE_POLICY, batch_size=2)
    assert not affine_gated_sequence_matches((192,), policy=CANDIDATE_POLICY, batch_size=True)


def test_repeated_math_metadata_keeps_distinct_image_literals_and_logical_ids(monkeypatch):
    import json
    from native_engine import outer_layout_proof

    reads = []
    helper_inputs = []

    def read(path):
        reads.append(path)
        return {"programs": [{"operations": [{"type_type": "MultiplyOp", "type": {}}]}]}

    def read_bits(command, *, text):
        assert text and command[0] == "literal-reader"
        helper_inputs.append(command[1])
        return json.dumps({"rows": [{"program": 0, "operation": 0, "kind": "MultiplyOp",
                                     "output": 9, "word": command[1]}]})

    monkeypatch.setattr(outer_layout_proof.subprocess, "check_output", read_bits)
    records = {index: dict(metadata=dict(path=metadata, sha256=metadata),
                          image=dict(path=image, sha256=image))
               for index, metadata, image in ((17, "meta", "one"), (21, "meta", "one"),
                                               (31, "meta", "two"), (47, "other-meta", "one"))}
    docs = outer_layout_proof.literal_module_metadata(records, read, {"helper": {"path": "literal-reader"}})
    assert list(docs) == list(records)
    assert docs[17] is docs[21]
    assert docs[17] is not docs[31] and docs[17] is not docs[47]
    assert reads == ["meta", "meta", "other-meta"]
    assert helper_inputs == ["one", "two"]
    assert [doc["programs"][0]["operations"][0]["type"]["_exact_scalar_bits"] for doc in docs.values()] == [
        {"word": "one"}, {"word": "one"}, {"word": "two"}, {"word": "one"}]


def test_exact_value_census_streams_original_report_bytes(tmp_path):
    import json
    from native_engine.outer_layout_proof import write_census_report

    report = {"pairs": [{"proposal": {"signed_zero": -0.0, "indices": (2, 1)}}], "seconds": 1.5}
    path = tmp_path / "CENSUS.json"
    write_census_report(path, report)
    assert path.read_text() == json.dumps(report, indent=2) + "\n"


def test_layout_proof_shares_only_sealed_metadata_with_equal_literals(tmp_path, monkeypatch):
    import json
    from native_engine import outer_layout_proof
    from native_engine.structural import pin, read

    first, second = (tmp_path / name for name in ("first.json", "second.json"))
    for path in (first, second):
        path.write_text('{"programs":[{"operations":[{"type_type":"MultiplyOp","type":{}}]}]}')

    def read_bits(command, *, text):
        assert text
        word = 0x80000000 if command[1] == "negative-zero" else 0
        return json.dumps({"rows": [{"program": 0, "operation": 0,
                                     "kind": "MultiplyOp", "word": word}]})

    monkeypatch.setattr(outer_layout_proof.subprocess, "check_output", read_bits)
    modules = {index: dict(metadata=pin(path), image=dict(path=image, sha256=image))
               for index, path, image in ((17, first, "one"), (21, second, "two"),
                                           (31, second, "negative-zero"))}
    helper = {"helper": {"path": "literal-reader"}}
    docs = outer_layout_proof.literal_module_metadata(modules, read, helper, share_identical=True)
    assert docs[17] is docs[21]
    assert docs[21] is not docs[31]
    assert docs[31]["programs"][0]["operations"][0]["type"]["_exact_scalar_bits"] == {"word": 0x80000000}
    second.write_text("{}")
    with pytest.raises(ValueError, match="metadata identity changed"):
        outer_layout_proof.literal_module_metadata(modules, read, helper, share_identical=True)


def test_callsite_index_preserves_original_selected_proposals(tmp_path):
    from native_engine.callsite_census import callsite_index, selected_callsite_pairs
    from native_engine.outer_layout_proof import write_census_report

    first = dict(block="first", producer_event=3, consumer_event=7,
                 proposal=dict(seams=[dict(descriptor=dict(shape=[32, 256]))]))
    last = dict(block="cycle", producer_event=5, consumer_event=13,
                proposal=dict(seams=[], consumer_drop_ops=[2, 4]))
    path = tmp_path / "CENSUS.json"
    write_census_report(path, dict(binding={"sha256": "pinned"}, pairs=[first, last], seconds=1.0))
    index, offsets = callsite_index(path)
    assert [pair["consumer_event"] for pair in index["pairs"]] == [7, 13]
    assert list(selected_callsite_pairs(path, reversed(index["pairs"]), offsets)) == [last, first]
    assert index["binding"] == {"sha256": "pinned"}
    empty = tmp_path / "empty.json"
    write_census_report(empty, dict(pairs=[]))
    assert callsite_index(empty) == (dict(pairs=[]), {})


def test_identical_link_metadata_still_verifies_every_resource_path(tmp_path):
    from native_engine.structural import module_documents, pin

    one = tmp_path / "one.json"
    two = tmp_path / "two.json"
    for path in (one, two):
        path.write_text('{"programs": []}')
    program = {"modules": [dict(image=dict(binary_id=logical_id), metadata=pin(path))
                           for logical_id, path in ((3, one), (5, two))]}
    standard = module_documents(program)
    shared = module_documents(program, share_identical=True)
    assert standard == shared and standard[3] is not standard[5] and shared[3] is shared[5]
    two.write_text('{"programs": [1]}')
    with pytest.raises(ValueError, match="metadata changed"):
        module_documents(program, share_identical=True)


@pytest.mark.parametrize("attention_scale", [0.125, 0.015625])
def test_streamed_admission_uses_the_loaded_attention_scale(tmp_path, attention_scale):
    from transformers import GraniteConfig
    from tt_finetune.capabilities import query_support

    GraniteConfig(hidden_size=256, intermediate_size=512, num_hidden_layers=1,
                  num_attention_heads=4, num_key_value_heads=2, vocab_size=128,
                  attention_multiplier=attention_scale, embedding_multiplier=1.0,
                  residual_multiplier=1.0, logits_scaling=1.0,
                  pad_token_id=0, bos_token_id=1, eos_token_id=2).save_pretrained(tmp_path)
    result = query_support(model=str(tmp_path), lora_alpha=8, target_modules="all-linear",
                           execution_memory_contract="streamed_v2", streamed_numerical_family="original_tt",
                           streamed_reference_attention_backend="safe")
    assert result.architecture_recognized
    if attention_scale == 0.125:
        assert result.memory_breakdown["static_numerical_selection"]["contract"]
    else:
        assert not result.memory_admitted
        assert f"observed attention scale {attention_scale}" in result.reason
