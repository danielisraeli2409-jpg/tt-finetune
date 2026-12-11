"""Lossless canonical text conversations and explicit schema conversions."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import json
from typing import Mapping

from .core import DataError, dumps
from .transforms import transform_text

ROLES = {"system", "developer", "user", "assistant", "tool"}
ALIASES = {"human": "user", "gpt": "assistant", "bot": "assistant", "function": "tool"}


@dataclass(frozen=True)
class Message:
    role: str
    content: str
    channel: str | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self):
        result = {**deepcopy(self.metadata), "role": self.role, "content": self.content}
        if self.channel:
            result["channel"] = self.channel
        return result


@dataclass(frozen=True)
class TextRecord:
    messages: tuple[Message, ...] = ()
    text: str | None = None
    tokens: dict | None = None
    provenance: dict = field(default_factory=dict)
    original: dict = field(default_factory=dict)
    format: str = "text"
    completion_start: int | None = None

    def to_dict(self):
        result = {
            "_text_record_version": 1,
            "_provenance": deepcopy(self.provenance),
            "_original": deepcopy(self.original),
        }
        if self.completion_start is not None:
            result["_completion_message_start"] = self.completion_start
        if self.tokens is not None:
            result.update(deepcopy(self.tokens))
        elif self.text is not None:
            result["text"] = self.text
        else:
            result["messages"] = [m.to_dict() for m in self.messages]
        return result


def detect_format(
    row,
    *,
    messages_field="messages",
    text_field="text",
    prompt_field="prompt",
    response_field="response",
):
    if not isinstance(row, Mapping):
        raise DataError("Record must be a mapping")
    formats = []
    if "input_ids" in row:
        return "pretokenized"
    if messages_field in row:
        formats.append("chat")
    if "conversations" in row:
        formats.append("sharegpt")
    if "instruction" in row and "output" in row:
        formats.append("alpaca")
    if prompt_field in row and (response_field in row or "completion" in row):
        formats.append("prompt_response")
    if "user" in row and "assistant" in row:
        formats.append("structured")
    if text_field in row:
        formats.append("text")
    if len(formats) != 1:
        raise DataError(
            f"{'Ambiguous' if formats else 'Unknown'} dataset schema {list(row)}; choose DataConfig(format=...) explicitly"
        )
    return formats[0]


def _text(value, context):
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(
        isinstance(x, dict)
        and x.get("type") == "text"
        and isinstance(x.get("text"), str)
        for x in value
    ):
        return "".join(x["text"] for x in value)
    raise DataError(
        f"{context} must be text; non-text/multimodal content is unsupported. Serialize structured output explicitly."
    )


def normalize_record(row, config=None, *, provenance=None, schema=None):
    from ..config import DataConfig

    config = config or DataConfig()
    if "_ingestion_error" in row:
        raise DataError(row["_ingestion_error"])
    if len(dumps(row)) > config.max_record_chars:
        raise DataError(
            "Record exceeds configured character limit; chunk documents before tokenization"
        )
    original = deepcopy(
        dict(
            row["_original"]
            if row.get("_text_record_version") == 1
            and isinstance(row.get("_original"), dict)
            else row
        )
    )
    provenance = deepcopy(provenance or row.get("_provenance", {}))
    if schema:
        row = schema(deepcopy(row))
        if not isinstance(row, Mapping):
            raise DataError("Custom schema must return a mapping")
    row = dict(row)
    for canonical, source in config.column_mapping.items():
        if source not in row:
            raise DataError(f"Missing mapped column {source}")
        row[canonical] = row[source]
    fmt = (
        config.format
        if config.format != "auto"
        else detect_format(
            row,
            messages_field=config.messages_field,
            text_field=config.text_field,
            prompt_field=config.prompt_field,
            response_field=config.response_field,
        )
    )
    fmt = {
        "messages": "chat",
        "prompt_completion": "prompt_response",
        "raw": "text",
    }.get(fmt, fmt)
    if fmt == "pretokenized":
        return TextRecord(
            tokens={
                k: deepcopy(row[k])
                for k in (
                    "input_ids",
                    "labels",
                    "attention_mask",
                    "position_ids",
                    "segment_ids",
                )
                if k in row
            },
            original=original,
            provenance=provenance,
            format=fmt,
        )
    if fmt == "text":
        text = transform_text(
            _text(row[config.text_field], config.text_field), config.text_transform
        )
        if not text.strip():
            raise DataError("Empty text record")
        return TextRecord(
            text=text, original=original, provenance=provenance, format=fmt
        )
    completion_start = row.get("_completion_message_start")
    if fmt == "alpaca":
        completion_start = 1
        instruction = _text(row["instruction"], "instruction")
        prompt = instruction + (
            "\n\n" + _text(row["input"], "input") if row.get("input") else ""
        )
        raw = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": _text(row["output"], "output")},
        ]
    elif fmt == "prompt_response":
        prompt = row[config.prompt_field]
        completion_start = len(prompt) if isinstance(prompt, list) else 1
        response = (
            row[config.response_field]
            if config.response_field in row
            else row["completion"]
        )
        if isinstance(prompt, list):
            raw = list(prompt) + (
                list(response)
                if isinstance(response, list)
                else [{"role": "assistant", "content": _text(response, "completion")}]
            )
        else:
            raw = [
                {"role": "user", "content": _text(prompt, "prompt")},
                {"role": "assistant", "content": _text(response, "completion")},
            ]
    elif fmt == "structured":
        raw = (
            [{"role": "system", "content": row["system"]}] if row.get("system") else []
        ) + [
            {"role": "user", "content": row["user"]},
            {"role": "assistant", "content": row["assistant"]},
        ]
    elif fmt in {"chat", "sharegpt"}:
        raw = row["conversations" if fmt == "sharegpt" else config.messages_field]
    else:
        raise DataError(f"Unsupported schema {fmt}")
    if not isinstance(raw, list) or not raw:
        raise DataError("Conversation must be a non-empty message list")
    if len(raw) > config.max_messages:
        raise DataError("Conversation exceeds max_messages")
    messages = []
    for i, message in enumerate(raw):
        if not isinstance(message, Mapping):
            raise DataError(f"Message {i} must be an object")
        role = message.get("role", message.get("from"))
        role = {**ALIASES, **config.role_aliases}.get(role, role)
        if role not in ROLES:
            raise DataError(f"Message {i}: unknown role {role!r}")
        content = message.get("content", message.get("value"))
        if content is None and (
            message.get("tool_calls") or message.get("reasoning_content")
        ):
            content = ""
        content = transform_text(
            _text(content, f"message {i} content"), config.text_transform
        )
        metadata = {
            k: deepcopy(v)
            for k, v in message.items()
            if k not in {"role", "content", "channel"}
        }
        if "tool_calls" in message:
            calls = []
            for call in message["tool_calls"]:
                call = deepcopy(call)
                function = call.get("function", call)
                if not isinstance(function.get("name"), str):
                    raise DataError("Tool call requires function.name")
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except ValueError as error:
                        raise DataError(
                            "Tool arguments must be a JSON object"
                        ) from error
                if not isinstance(arguments, dict):
                    raise DataError("Tool arguments must be a JSON object")
                function["arguments"] = arguments
                calls.append(call)
            metadata["tool_calls"] = calls
        if "reasoning_content" in message:
            _text(message["reasoning_content"], "reasoning_content")
        channel = message.get("channel")
        channel = {
            "thinking": "analysis",
            "reasoning": "analysis",
            "answer": "final",
            **config.channel_aliases,
        }.get(channel, channel)
        messages.append(Message(role, content, channel, metadata))
    if config.system_prompt is not None:
        if messages[0].role in {"system", "developer"}:
            if messages[0].content != config.system_prompt:
                raise DataError(
                    "System insertion would overwrite an existing prompt; transform it explicitly"
                )
        else:
            messages.insert(0, Message("system", config.system_prompt))
            if completion_start is not None:
                completion_start += 1
    return TextRecord(
        messages=tuple(messages),
        original=original,
        provenance=provenance,
        format=fmt,
        completion_start=completion_start,
    )


def convert_record(record, target="messages", *, allow_lossy=False):
    """Return (row, conversion report); never flatten metadata silently."""
    if not isinstance(record, TextRecord):
        record = normalize_record(record)
    losses = []
    if target == "original":
        return deepcopy(record.original), {"lossless": True, "losses": []}
    if target in {"messages", "chat"}:
        return record.to_dict(), {"lossless": True, "losses": []}
    if target == "sharegpt":
        result = record.to_dict()
        result["conversations"] = [
            {
                **m.metadata,
                "from": {"user": "human", "assistant": "gpt"}.get(m.role, m.role),
                "value": m.content,
                **({"channel": m.channel} if m.channel else {}),
            }
            for m in record.messages
        ]
        result.pop("messages", None)
        return result, {"lossless": True, "losses": []}
    if target in {"alpaca", "prompt_completion"}:
        if target == "alpaca" and (
            record.format == "alpaca"
            or {"instruction", "output"} <= set(record.original)
        ):
            return deepcopy(record.original), {"lossless": True, "losses": []}
        messages = list(record.messages)
        if (
            len(messages) != 2
            or [m.role for m in messages] != ["user", "assistant"]
            or any(m.channel or m.metadata for m in messages)
        ):
            losses.append(
                "Target cannot represent multi-turn, system, channels, or tool metadata"
            )
        if not messages:
            raise DataError("Target requires a conversation")
        if losses and not allow_lossy:
            raise DataError("Lossy conversion refused: " + "; ".join(losses))
        prompt = "\n".join(m.content for m in messages[:-1])
        response = messages[-1].content
        result = (
            {"instruction": prompt, "input": "", "output": response}
            if target == "alpaca"
            else {"prompt": prompt, "completion": response}
        )
        return {
            **result,
            "_provenance": record.provenance,
            "_original": record.original,
        }, {"lossless": not losses, "losses": losses}
    raise DataError(f"Unsupported target {target}")


def combine_conversations(records, *, max_turns=None):
    """Explicit extension; reject incompatible system prompts. No randomness."""
    messages, originals, provenance = [], [], []
    system = None
    tools = {}
    for record in records:
        if not isinstance(record, TextRecord):
            record = normalize_record(record)
        if not record.messages:
            raise DataError("Conversation extension requires conversations")
        for message in record.messages:
            if message.role == "system":
                if system is not None:
                    if system != message.content:
                        raise DataError("Cannot combine conflicting system prompts")
                    continue
                system = message.content
            messages.append(message)
        originals.append(record.original)
        provenance.append(record.provenance)
        for tool in record.original.get("tools", []):
            name = tool.get("function", tool).get("name")
            if not name:
                raise DataError("Tool schema requires a name")
            if name in tools and tools[name] != tool:
                raise DataError(f"Conflicting tool schemas for {name}")
            tools[name] = deepcopy(tool)
    if max_turns is not None and len(messages) > max_turns:
        raise DataError(
            "Extension exceeds max_turns; no messages were silently discarded"
        )
    return TextRecord(
        messages=tuple(messages),
        original={
            "combined": originals,
            **({"tools": list(tools.values())} if tools else {}),
        },
        provenance={"sources": provenance},
        format="chat",
    )
