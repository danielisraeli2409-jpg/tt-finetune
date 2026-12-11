"""Portable host preparation of token-extended Hugging Face foundations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile


def _token_spec(path):
    import yaml

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    values = raw if isinstance(raw, list) else (
        raw.get("tokens", raw.get("new_tokens")) if isinstance(raw, dict) else None)
    if not isinstance(values, list) or not values or any(
        not isinstance(value, str) or not value for value in values
    ):
        raise ValueError("token_spec must contain a nonempty list of token strings")
    if len(set(values)) != len(values):
        raise ValueError("token_spec contains duplicate tokens")
    return values


def initialize_added_tokens(model, tokenizer, tokens, *, untie_embeddings=False):
    """Initialize added rows from ORIGINAL tokenizer pieces, on the host.

    Added tokens are ordinary text and survive skip_special_tokens decoding.
    Existing tokens keep their weights. Actual IDs, including pre-existing
    added tokens and unused model vocabulary rows, are recorded explicitly.
    """
    import torch
    from tokenizers import AddedToken

    if not tokens or len(set(tokens)) != len(tokens):
        raise ValueError("tokens must be a nonempty unique sequence")
    old_vocab = tokenizer.get_vocab()
    old_tokenizer_size = len(tokenizer)
    embedding, head = model.get_input_embeddings(), model.get_output_embeddings()
    old_rows = embedding.weight.shape[0]
    if head is None or head.weight.shape[0] != old_rows:
        raise ValueError("foundation requires matching input/output vocabulary rows")
    if old_tokenizer_size > old_rows:
        raise ValueError("the original tokenizer exceeds the model vocabulary")
    additions = [token for token in tokens if token not in old_vocab]
    # Compute small means before resizing; never clone full vocab matrices.
    means = {}
    with torch.no_grad():
        for token in additions:
            ids = tokenizer.encode(token, add_special_tokens=False)
            if not ids or any(index < 0 or index >= old_rows for index in ids):
                raise ValueError(f"token has no valid original decomposition: {token!r}")
            means[token] = (
                embedding.weight[ids].float().mean(0).to(embedding.weight.dtype),
                head.weight[ids].float().mean(0).to(head.weight.dtype), ids)
        if untie_embeddings and (getattr(model.config, "tie_word_embeddings", False)
                                  or embedding.weight is head.weight):
            head.weight = torch.nn.Parameter(head.weight.detach().clone())
            model.config.tie_word_embeddings = False
        tokenizer.add_tokens([AddedToken(token, normalized=False, special=False)
                              for token in tokens])
        model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
        embedding, head = model.get_input_embeddings(), model.get_output_embeddings()
        rows = []
        for token in additions:
            index = tokenizer.convert_tokens_to_ids(token)
            input_mean, output_mean, ids = means[token]
            embedding.weight[index].copy_(input_mean)
            head.weight[index].copy_(output_mean)
            rows.append(dict(token=token, token_id=index, original_piece_ids=ids))
    for token in tokens:
        ids = tokenizer.encode(token, add_special_tokens=False)
        if len(ids) != 1 or tokenizer.decode(ids, skip_special_tokens=True) != token:
            raise ValueError(f"added token did not round-trip as ordinary text: {token!r}")
    contract = dict(base_vocab_size=old_rows, base_tokenizer_size=old_tokenizer_size,
                foundation_vocab_size=len(tokenizer), new_token_count=len(additions),
                new_tokens=rows, tokens=list(tokens),
                initialization="mean_of_original_token_pieces_fp32_then_parameter_dtype",
                tie_word_embeddings=bool(model.config.tie_word_embeddings),
                token_rows_warmup_compatible=(old_rows == old_tokenizer_size and bool(additions)))
    if old_rows != old_tokenizer_size and additions:
        added_ids = [row['token_id'] for row in rows]
        if sorted(added_ids) != list(range(old_tokenizer_size, len(tokenizer))):
            raise ValueError('Tokenizer did not allocate one actual contiguous added-token interval')
        # Preserve the historical original-model-row field. The explicit V2
        # interval is the actual tokenizer boundary, including reused unused
        # model rows, and never a fabricated physical padding vocabulary.
        contract['added_token_interval'] = dict(contract='SOURCE_EXACT_ADDED_TOKEN_INTERVAL_V2',
            start=old_tokenizer_size, end=len(tokenizer), original_model_vocab_size=old_rows,
            token_ids=sorted(added_ids))
        contract['token_rows_warmup_compatible'] = True
    return contract


def build_token_foundation(*, base_model, token_spec, output_dir,
                           dtype="bfloat16", reuse_if_valid=True,
                           revision=None, untie_embeddings=False):
    """Save a standard HF base/tokenizer to any user-owned directory.

    The previous signature remains valid. Revision and optional embedding
    untying extend it without requiring a source checkout or writable package
    files. Existing outputs are reused only for identical preparation inputs.
    A failed build never publishes an incomplete output directory.
    """
    from .api_config import public_base_dtype

    dtype = public_base_dtype(dtype)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = Path(token_spec).expanduser().resolve(strict=True)
    tokens = _token_spec(spec)
    output = Path(output_dir).expanduser().resolve()
    identity = dict(base_model=str(base_model), revision=revision, dtype=dtype,
                    token_spec_sha256=hashlib.sha256(spec.read_bytes()).hexdigest(),
                    untie_embeddings=untie_embeddings)
    if output.exists():
        contract = output / "token_contract.json"
        if reuse_if_valid and contract.is_file() and (output / "config.json").is_file():
            saved = json.loads(contract.read_text()).get("preparation")
            if isinstance(saved, dict):
                saved = dict(saved)
                try:
                    saved["dtype"] = public_base_dtype(saved.get("dtype"))
                except ValueError:
                    saved = None
            if saved == identity:
                return output
        raise FileExistsError(f"foundation output already exists with another/incomplete contract: {output}")
    torch_dtype = torch.bfloat16
    tokenizer = AutoTokenizer.from_pretrained(base_model, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(base_model, revision=revision,
        dtype=torch_dtype, device_map="cpu", low_cpu_mem_usage=True)
    contract = initialize_added_tokens(model, tokenizer, tokens,
                                        untie_embeddings=untie_embeddings)
    contract["base_model"], contract["preparation"] = str(base_model), identity
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".tt-foundation-", dir=output.parent) as temporary:
        stage = Path(temporary) / "model"
        stage.mkdir()
        model.save_pretrained(stage, safe_serialization=True)
        tokenizer.save_pretrained(stage)
        (stage / "token_contract.json").write_text(json.dumps(contract, indent=2) + "\n")
        stage.rename(output)
    return output


from .token_rows import token_row_training_model  # Historical import compatibility.


def merge_token_row_foundation(adapter_path, output_dir):
    """Explicitly merge warmed compact rows to a NEW ordinary HF foundation.

    This legacy stage boundary changes base+delta evaluation into a single
    merged weight. It is not a bit-exact replacement of the compact callable.
    Subsequent stages qualify against the newly saved frozen foundation.
    """
    import torch
    from transformers import AutoTokenizer
    from .token_rows import load_token_row_model
    from .text_data.core import write_json

    adapter = Path(adapter_path).expanduser().resolve(strict=True)
    output = Path(output_dir).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f'Merged foundation already exists: {output}')
    metadata = json.loads((adapter / 'token_row_config.json').read_text())
    model = load_token_row_model(adapter)
    old_input, old_output = model.get_input_embeddings(), model.get_output_embeddings()
    boundary = old_input.base_vocab_size
    with torch.no_grad():
        input_weight = old_input.base_weight.detach().clone()
        input_weight[boundary:].add_(old_input.new_delta)
        output_weight = old_output.base_weight.detach().clone()
        output_weight[boundary:].add_(old_output.new_delta)
        input_module = torch.nn.Embedding.from_pretrained(input_weight, freeze=True,
                                                           padding_idx=old_input.padding_idx)
        output_module = torch.nn.Linear(output_weight.shape[1], output_weight.shape[0], bias=False,
                                         dtype=output_weight.dtype, device='meta')
        output_module.weight = torch.nn.Parameter(output_weight, requires_grad=False)
        # Independent row updates can untie originally shared input/output
        # matrices. Preserve both actual results instead of dropping one.
        model.config.tie_word_embeddings = False
        model.set_input_embeddings(input_module)
        model.set_output_embeddings(output_module)
    tokenizer_base = adapter if (adapter / 'tokenizer_config.json').is_file() else Path(metadata['base_model'])
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_base, local_files_only=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.tt-row-merge-', dir=output.parent) as temporary:
        stage = Path(temporary) / 'model'
        stage.mkdir()
        model.save_pretrained(stage, safe_serialization=True)
        tokenizer.save_pretrained(stage)
        (stage / 'token_contract.json').write_bytes((adapter / 'token_contract.json').read_bytes())
        write_json(stage / 'row_merge_contract.json', dict(schema='EXPLICIT_ROW_DELTA_MERGE_V1',
            source_adapter=str(adapter), source_row_weights_sha256=metadata['row_weights_sha256'],
            original_callables_bit_exact=False, next_training_source='NEW_SAVED_FROZEN_FOUNDATION',
            arithmetic='BASE_WEIGHT_PLUS_DELTA_ROUNDED_TO_ORIGINAL_PARAMETER_DTYPE',
            independent_input_output_rows_preserved=True))
        stage.rename(output)
    return output
