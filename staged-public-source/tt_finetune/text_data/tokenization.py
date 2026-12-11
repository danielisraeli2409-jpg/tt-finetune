"""Unshifted causal labels and loss masks, independent of any device backend."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field
import re
import operator
from typing import Any

from .core import DataError, identity
from .schema import normalize_record
from .templates import get_chat_template, supervision_spans


@dataclass
class TokenizedSample:
    input_ids: list[int]
    labels: list[int]
    attention_mask: list[int]
    position_ids: list[int] | None = None
    segment_ids: list[int] | None = None
    provenance: Any = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        result = {
            "input_ids": self.input_ids,
            "labels": self.labels,
            "attention_mask": self.attention_mask,
        }
        if self.position_ids is not None:
            result["position_ids"] = self.position_ids
        if self.segment_ids is not None:
            result["segment_ids"] = self.segment_ids
        return {**result, "_provenance": self.provenance, "_processing": self.metadata}

    def validate(self):
        for key in (
            "input_ids",
            "labels",
            "attention_mask",
            "position_ids",
            "segment_ids",
        ):
            values = getattr(self, key)
            if values is None:
                continue
            try:
                if any(type(v) is bool for v in values) and key != "attention_mask":
                    raise TypeError()
                setattr(self, key, [operator.index(v) for v in values])
            except (TypeError, ValueError) as error:
                raise DataError(f"{key} must contain integer values") from error
        n = len(self.input_ids)
        if not n or len(self.labels) != n or len(self.attention_mask) != n:
            raise DataError(
                "Token IDs, labels and attention masks must have equal nonzero length"
            )
        if any(type(x) is not int or x < 0 for x in self.input_ids):
            raise DataError("input_ids must contain nonnegative integer IDs")
        if any(type(x) is not int or (x < 0 and x != -100) for x in self.labels):
            raise DataError("Labels must be integer IDs or -100")
        if any(x not in (0, 1) for x in self.attention_mask):
            raise DataError("attention_mask must contain 0 or 1")
        for key in ("position_ids", "segment_ids"):
            value = getattr(self, key)
            if value is not None and (
                len(value) != n or any(type(x) is not int or x < 0 for x in value)
            ):
                raise DataError(f"Invalid {key}")
        for i, mask in enumerate(self.attention_mask):
            if not mask:
                self.labels[i] = -100
        return self


def padding_token_id(tokenizer):
    """Choose an existing fill ID for positions masked by the batch."""
    pad_id = getattr(tokenizer, "pad_token_id", None)
    return pad_id if pad_id is not None else getattr(tokenizer, "eos_token_id", None)


def tokenizer_identity(tokenizer):
    if hasattr(tokenizer, "load") and type(tokenizer).__name__ == "TokenizerHandle":
        tokenizer = tokenizer.load()
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if getattr(backend, "truncation", None) is not None or getattr(backend, "padding", None) is not None:
        # tokenize_record explicitly disables these per-call settings.
        # Fast tokenizers cache them in the backend, including after a prior
        # encode. Hash the same immutable pipeline on both sides of a call.
        backend = copy(backend)
        backend.no_truncation()
        backend.no_padding()
    # Backend serialization includes BPE merges, normalizer and pre-tokenizer;
    # vocab-only hashes would miss material tokenization changes.
    vocabulary = backend.to_str() if backend is not None else tokenizer.get_vocab()
    return identity(
        {
            "type": f"{type(tokenizer).__module__}.{type(tokenizer).__name__}",
            "backend_or_vocab": vocabulary,
            "special": {
                k: str(v)
                for k, v in getattr(tokenizer, "special_tokens_map", {}).items()
            },
            "template": getattr(tokenizer, "chat_template", None),
            "padding_side": getattr(tokenizer, "padding_side", "right"),
            "truncation_side": getattr(tokenizer, "truncation_side", "right"),
            "added": {
                str(k): str(v)
                for k, v in getattr(tokenizer, "added_tokens_decoder", {}).items()
            },
        }
    )


def tokenize_record(row, tokenizer, config):
    record = row if hasattr(row, "messages") else normalize_record(row, config)
    provenance = {
        **record.provenance,
        "source_record_sha256": identity(record.original),
    }
    if "id" in record.original:
        provenance["sample_id"] = record.original["id"]
    policy = config.loss or (
        "assistant" if config.assistant_only_loss and record.messages else "causal"
    )
    if record.tokens is not None:
        tokens = record.tokens
        ids = list(tokens["input_ids"])
        sample = TokenizedSample(
            ids,
            list(tokens.get("labels", ids)),
            list(tokens.get("attention_mask", [1] * len(ids))),
            tokens.get("position_ids"),
            tokens.get("segment_ids"),
            provenance,
            {"explicit_labels": "labels" in tokens},
        )
    else:
        spans, diagnostics = [], {}
        if record.text is not None:
            if policy != "causal":
                raise DataError(
                    "Completion/assistant masking requires a conversation, prompt/completion, or explicit labels"
                )
            text = record.text
        else:
            text, spans, diagnostics = supervision_spans(record, tokenizer, config)
        try:
            encoding = tokenizer(
                text,
                add_special_tokens=False,
                return_offsets_mapping=True,
                truncation=False,
                padding=False,
            )
            offsets = encoding.get("offset_mapping")
        except (NotImplementedError, TypeError):
            encoding = tokenizer(
                text, add_special_tokens=False, truncation=False, padding=False
            )
            offsets = None
        ids = list(encoding["input_ids"])
        labels = list(ids) if policy == "causal" else [-100] * len(ids)
        if policy != "causal" or config.exclude_roles or not config.reasoning_loss:
            if offsets is None:
                raise DataError(
                    "Precise role/channel masking requires a fast tokenizer with offset mapping or explicit labels"
                )
            last = max(
                (i for i, m in enumerate(record.messages) if m.role == "assistant"),
                default=-1,
            )
            if policy == "causal" and config.exclude_roles:
                labels = [-100] * len(ids)
            forbidden = []
            for a, b, index, role, channel in spans:
                if policy == "completion":
                    if record.completion_start is None:
                        raise DataError(
                            "Completion-only loss requires an explicit prompt/completion boundary; use assistant_turns='last' for final-response chat"
                        )
                    include = index >= record.completion_start
                else:
                    include = (policy == "causal" or role == "assistant") and (
                        config.assistant_turns != "last"
                        or index == last
                        or policy == "causal"
                    )
                excluded = role in config.exclude_roles or (
                    not config.reasoning_loss
                    and channel in {"analysis", "thinking", "reasoning"}
                )
                if excluded:
                    forbidden.append((a, b))
                include = (
                    include
                    and role not in config.exclude_roles
                    and (
                        config.reasoning_loss
                        or channel not in {"analysis", "thinking", "reasoning"}
                    )
                )
                for j, (start, end) in enumerate(offsets):
                    if end > start and start < b and end > a:
                        # A BPE token straddling a boundary is ignored, never
                        # assigned by approximate prefix lengths.
                        labels[j] = (
                            ids[j] if include and start >= a and end <= b else -100
                        )
                if include and role == "assistant" and config.supervise_end_of_message:
                    endings = {getattr(tokenizer, "eos_token_id", None)}
                    for token in (
                        "<|im_end|>",
                        "<|eot_id|>",
                        "<end_of_turn>",
                        "<|end|>",
                        "</s>",
                    ):
                        token_id = tokenizer.convert_tokens_to_ids(token)
                        if (
                            token_id is not None
                            and tokenizer.convert_ids_to_tokens(token_id) == token
                        ):
                            endings.add(token_id)
                    for j, (start, end) in enumerate(offsets):
                        if (
                            start >= b
                            and ids[j] in endings
                            and not text[b:start].strip()
                        ):
                            labels[j] = ids[j]
                            break
            for a, b in forbidden:
                for j, (start, end) in enumerate(offsets):
                    if end > start and start < b and end > a:
                        labels[j] = -100
            if not config.reasoning_loss:
                opening, closing = config.reasoning_delimiters
                depth, start, ranges = 0, None, []
                for match in re.finditer(
                    re.escape(opening) + "|" + re.escape(closing), text
                ):
                    # User/tool examples can quote the syntax literally.
                    if any(
                        a <= match.start() and b >= match.end() and role != "assistant"
                        for a, b, _, role, _ in spans
                    ):
                        continue
                    if match.group() == opening:
                        if depth == 0:
                            start = match.start()
                        depth += 1
                    else:
                        if depth == 0:
                            raise DataError(
                                "Unbalanced reasoning delimiters; provide explicit labels for literal syntax"
                            )
                        depth -= 1
                        if depth == 0:
                            ranges.append((start, match.end()))
                if depth:
                    raise DataError(
                        "Unbalanced reasoning delimiters cannot be masked unambiguously"
                    )
                for lower, upper in ranges:
                    for j, (a, b) in enumerate(offsets):
                        if b > a and a < upper and b > lower:
                            labels[j] = -100
        sample = TokenizedSample(
            ids,
            labels,
            list(encoding.get("attention_mask", [1] * len(ids))),
            provenance=provenance,
            metadata={**diagnostics, "rendered_text": text},
        )
        eos = getattr(tokenizer, "eos_token_id", None)
        if config.append_eos_token and eos is not None and (not ids or ids[-1] != eos):
            # Named templates have their own EOT. Never append the tokenizer's
            # different EOS to an already terminated conversation.
            terminated = False
            if record.messages:
                template = get_chat_template(
                    tokenizer,
                    config.chat_template,
                    override=config.template_override,
                    tools=record.original.get("tools"),
                )
                end = template.eos
                terminated = bool(
                    end and end != "eos_token" and text.rstrip().endswith(end)
                )
                terminated = terminated or bool(
                    getattr(tokenizer, "eos_token", None)
                    and text.rstrip().endswith(str(tokenizer.eos_token))
                )
                terminated = terminated or any(
                    text.rstrip().endswith(token)
                    for token in (
                        "<|im_end|>",
                        "<|eot_id|>",
                        "<end_of_turn>",
                        "<|end|>",
                        "</s>",
                    )
                    if tokenizer.convert_tokens_to_ids(token) is not None
                    and tokenizer.convert_ids_to_tokens(
                        tokenizer.convert_tokens_to_ids(token)
                    )
                    == token
                )
                terminated = terminated or bool(
                    ids and ids[-1] in getattr(tokenizer, "all_special_ids", [])
                )
            if not terminated:
                sample.input_ids.append(eos)
                sample.labels.append(
                    eos
                    if policy == "causal"
                    or (
                        record.messages
                        and config.supervise_end_of_message
                        and record.messages[-1].role == "assistant"
                        and record.messages[-1].role not in config.exclude_roles
                        and (
                            config.reasoning_loss
                            or record.messages[-1].channel
                            not in {"analysis", "thinking"}
                        )
                    )
                    else -100
                )
                sample.attention_mask.append(1)
    sample.validate()
    for sequence in config.exclude_token_sequences:
        size = len(sequence)
        for i in range(len(sample.input_ids) - size + 1):
            if sample.input_ids[i : i + size] == list(sequence):
                sample.labels[i : i + size] = [-100] * size
    if not any(value != -100 for value in sample.labels[1:]):
        if config.fully_masked == "drop":
            return None
        raise DataError(
            f"Fully masked sample has no causal targets: {record.provenance}"
        )
    sample.metadata["labels_contract"] = (
        "unshifted; model predicts labels[i+1] from input_ids[:i+1] exactly once"
    )
    return sample


def preview_tokens(sample, tokenizer):
    return [
        {
            "index": i,
            "id": token,
            "token": tokenizer.convert_ids_to_tokens(token),
            "label": label,
            "attention": mask,
            "supervised": label != -100 and i > 0,
        }
        for i, (token, label, mask) in enumerate(
            zip(sample.input_ids, sample.labels, sample.attention_mask)
        )
    ]
