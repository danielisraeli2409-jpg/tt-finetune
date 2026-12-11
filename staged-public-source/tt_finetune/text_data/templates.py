"""Tokenizer-first, explicit-override text templates with auditable spans."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
import json
from pathlib import Path
import re

from .core import DataError, identity, optional


@lru_cache(maxsize=1)
def template_registry():
    return json.loads(Path(__file__).with_name("templates.json").read_text())


def list_chat_templates():
    return sorted(template_registry())


@dataclass(frozen=True)
class ChatTemplate:
    source: str
    name: str
    eos: str | None = None
    max_output_chars: int = 2_000_000

    @property
    def fingerprint(self):
        return identity(
            {
                "source": self.source,
                "name": self.name,
                "eos": self.eos,
                "limit": self.max_output_chars,
            }
        )

    def render(
        self,
        messages,
        tokenizer,
        *,
        tools=None,
        add_generation_prompt=False,
        continue_final_message=False,
        **kwargs,
    ):
        if add_generation_prompt and continue_final_message:
            raise DataError("Generation prompt and continuation are mutually exclusive")
        for message in messages:
            content = message.get("content")
            if isinstance(content, list) and any(
                not isinstance(p, dict) or p.get("type") != "text" for p in content
            ):
                raise DataError("Only text content is supported in chat templates")
        # Use Transformers' own immutable sandbox, tojson filter and generation
        # extension, so rendering has the exact tokenizer contract.
        module = optional("transformers.utils.chat_template_utils", "templates")
        jinja = optional("jinja2", "templates")
        try:
            template = module._compile_jinja_template(self.source)
        except jinja.TemplateError as error:
            raise DataError(f"Invalid {self.name} chat template: {error}") from error
        values = dict(getattr(tokenizer, "special_tokens_map", {}))
        values = {
            k: str(v) if not isinstance(v, list) else [str(x) for x in v]
            for k, v in values.items()
        }
        values.setdefault("bos_token", getattr(tokenizer, "bos_token", None) or "")
        values.setdefault("eos_token", getattr(tokenizer, "eos_token", None) or "")
        if self.eos and self.eos != "eos_token":
            values["eos_token"] = self.eos
        # Templates with date defaults must use an explicit frozen date for
        # reproducible training; caller can override it as part of the plan.
        values.update({"date_string": "01 Jan 2025", "enable_thinking": False})
        values.update(kwargs)
        try:
            reference = datetime.fromisoformat(
                values.pop("reference_datetime", "2025-01-01T00:00:00+00:00")
            )
        except ValueError as error:
            raise DataError("reference_datetime must be ISO-8601") from error
        values["strftime_now"] = lambda format: reference.strftime(format)
        values.update(
            messages=messages, tools=tools, add_generation_prompt=add_generation_prompt
        )
        length, chunks = 0, []
        try:
            for part in template.generate(**values):
                length += len(part)
                if length > self.max_output_chars:
                    raise DataError("Template output exceeds bounded render limit")
                chunks.append(part)
        except jinja.TemplateError as error:
            raise DataError(
                f"{self.name} template rejected the conversation: {error}"
            ) from error
        text = "".join(chunks)
        if continue_final_message:
            if not messages:
                raise DataError("Continuation requires a final message")
            final = messages[-1].get("content", "")
            if not final:
                raise DataError("Continuation requires nonempty final content")
            # Check against HF's own continuation implementation instead of
            # guessing which trailing EOT belongs to the final turn.
            return tokenizer.apply_chat_template(
                messages,
                chat_template=self.source,
                tokenize=False,
                continue_final_message=True,
                tools=tools,
                **{
                    k: v
                    for k, v in values.items()
                    if k not in {"messages", "tools", "add_generation_prompt"}
                },
            )
        return text


def validate_jinja(source):
    jinja = optional("jinja2", "templates")
    # HF uses a sandbox; reject file access constructs and unbounded range
    # before compiling. This is a template facility, not a Python evaluator.
    try:
        tree = jinja.Environment(extensions=["jinja2.ext.loopcontrols"]).parse(
            re.sub(r"{%\s*(?:end)?generation\s*%}", "", source)
        )
    except jinja.TemplateError as error:
        raise DataError(f"Invalid custom Jinja template: {error}") from error
    for node in tree.find_all(
        (
            jinja.nodes.Include,
            jinja.nodes.Import,
            jinja.nodes.FromImport,
            jinja.nodes.Extends,
        )
    ):
        raise DataError(f"Unsafe Jinja construct: {type(node).__name__}")
    for node in tree.find_all(jinja.nodes.Getattr):
        if node.attr.startswith("_"):
            raise DataError("Private attributes are forbidden in data templates")
    for node in tree.find_all(jinja.nodes.Call):
        if isinstance(node.node, jinja.nodes.Name) and node.node.name in {
            "range",
            "cycler",
            "joiner",
            "namespace",
        }:
            # namespace is used by trusted frozen templates; user templates
            # need no such object allocation facility.
            raise DataError(f"Unsupported custom template callable {node.node.name}")
    if any(True for _ in tree.find_all((jinja.nodes.Mul, jinja.nodes.Pow))):
        raise DataError(
            "Unbounded multiplication/exponentiation is forbidden in custom templates"
        )
    # Custom recursive macros can consume CPU without yielding bounded output.
    macros = {n.name: n for n in tree.find_all(jinja.nodes.Macro)}
    edges = {
        name: {
            c.node.name
            for c in node.find_all(jinja.nodes.Call)
            if isinstance(c.node, jinja.nodes.Name) and c.node.name in macros
        }
        for name, node in macros.items()
    }

    def cycle(name, stack):
        if name in stack:
            raise DataError("Recursive custom template macros are forbidden")
        for child in edges[name]:
            cycle(child, stack | {name})

    for name in macros:
        cycle(name, set())
    if len(source) > 100_000:
        raise DataError("Custom template is too large")
    return source


def get_chat_template(tokenizer, name=None, *, override=False, tools=None):
    existing = getattr(tokenizer, "chat_template", None)
    if name is not None and existing and not override:
        raise DataError(
            "Tokenizer already has a chat_template; set template_override=True to replace it explicitly"
        )
    if name is None:
        if not existing:
            raise DataError(
                "Tokenizer has no chat template; select an explicit named or custom template"
            )
        if isinstance(existing, dict):
            key = "tool_use" if tools and "tool_use" in existing else "default"
            if key not in existing:
                raise DataError(
                    f"Tokenizer template dictionary needs {key!r} selection"
                )
            existing = existing[key]
        return ChatTemplate(existing, "tokenizer")
    registry = template_registry()
    if name in registry:
        item = registry[name]
        return ChatTemplate(item["template"], name, item.get("eos"))
    if "{{" in name or "{%" in name:
        return ChatTemplate(validate_jinja(name), "custom")
    raise DataError(
        f"Unknown chat template {name!r}; choose from list_chat_templates()"
    )


def render_record(
    record, tokenizer, config, *, inference=False, continue_final_message=False
):
    if record.text is not None:
        return record.text
    tools = record.original.get("tools")
    template = get_chat_template(
        tokenizer, config.chat_template, override=config.template_override, tools=tools
    )
    render_kwargs = {
        "enable_thinking": config.chat_template_enable_thinking,
        "documents": record.original.get("documents"),
        **dict(config.template_kwargs),
    }
    return template.render(
        [m.to_dict() for m in record.messages],
        tokenizer,
        tools=tools,
        add_generation_prompt=inference and not continue_final_message,
        continue_final_message=continue_final_message,
        **render_kwargs,
    )


def supervision_spans(record, tokenizer, config):
    """Annotate fields, render, strip annotations and prove identical output.

    This is not delimiter substring matching. Unique per-field annotations
    locate source content through the actual template, followed by verified
    tokenizer offset boundaries. Templates which transform or discard content
    ambiguously are rejected, rather than guessed.
    """
    template = get_chat_template(
        tokenizer,
        config.chat_template,
        override=config.template_override,
        tools=record.original.get("tools"),
    )
    messages = [m.to_dict() for m in record.messages]
    kwargs = {
        "enable_thinking": config.chat_template_enable_thinking,
        "documents": record.original.get("documents"),
        **dict(config.template_kwargs),
    }
    text = template.render(
        messages, tokenizer, tools=record.original.get("tools"), **kwargs
    )
    # Qwen-style templates parse embedded thinking blocks before rendering.
    # Move those fields only when the template itself proves the structured
    # representation produces byte-identical text; never assume equivalence.
    for index, message in enumerate(messages):
        content = message.get("content", "")
        match = re.fullmatch(r"\s*<think>(.*?)</think>(.*)", content, re.DOTALL)
        if (
            message["role"] == "assistant"
            and match
            and not message.get("reasoning_content")
        ):
            for stripped in (True, False):
                candidate = deepcopy(messages)
                candidate[index]["reasoning_content"] = (
                    match[1].strip() if stripped else match[1]
                )
                candidate[index]["content"] = (
                    match[2].lstrip("\n") if stripped else match[2]
                )
                if (
                    template.render(
                        candidate,
                        tokenizer,
                        tools=record.original.get("tools"),
                        **kwargs,
                    )
                    == text
                ):
                    messages = candidate
                    break
    prefix = "TTSPAN" + identity(record.to_dict())[:20]
    if prefix in text:
        raise DataError("Span annotation collision")
    fields = []
    for index, m in enumerate(messages):
        for key in ("content", "reasoning_content"):
            if isinstance(m.get(key), str) and m[key]:
                fields.append(
                    (
                        index,
                        (key,),
                        m[key],
                        m.get(
                            "channel",
                            "analysis" if key == "reasoning_content" else "final",
                        ),
                    )
                )
        # Tool-only assistant turns must supervise the serialized tool name and
        # argument values as well; their original metadata remains intact.
        for j, call in enumerate(m.get("tool_calls", [])):
            function = call.get("function", call)
            if isinstance(function.get("name"), str):
                fields.append(
                    (
                        index,
                        ("tool_calls", j, "function", "name")
                        if "function" in call
                        else ("tool_calls", j, "name"),
                        function["name"],
                        "final",
                    )
                )
            # Instrument strings recursively, not numeric JSON values whose
            # type must remain unchanged. Numeric-only calls still include name.
            value = function.get("arguments", {})
            # JSON-capable templates commonly accept either an object or its
            # serialized text. Instrument the entire value (including numeric
            # arguments/punctuation), and prove equivalence after rendering.
            value = (
                value
                if isinstance(value, str)
                else json.dumps(value, ensure_ascii=False)
            )
            fields.append(
                (
                    index,
                    (
                        ("tool_calls", j, "function", "arguments")
                        if "function" in call
                        else ("tool_calls", j, "arguments")
                    ),
                    value,
                    "final",
                )
            )
    # Some standard templates strip content. Try raw and stripped values and
    # accept only a render that is byte-identical after removing annotations.
    for strip in (False, True):
        marked = deepcopy(messages)
        tags = {}
        for number, (index, path, value, channel) in enumerate(fields):
            begin, end = f"{prefix}B{number}X", f"{prefix}E{number}X"
            owner = marked[index]
            for key in path[:-1]:
                owner = owner[key]
            owner[path[-1]] = begin + (value.strip() if strip else value) + end
            tags[begin] = (number, True)
            tags[end] = (number, False)
        try:
            rendered = template.render(
                marked, tokenizer, tools=record.original.get("tools"), **kwargs
            )
        except Exception as error:
            raise DataError(
                f"Template cannot preserve supervised field annotations: {error}"
            ) from error
        pattern = re.compile("|".join(re.escape(t) for t in tags)) if tags else None
        output, previous, positions, spans, covered = [], 0, {}, [], set()
        if pattern:
            length = 0
            for match in pattern.finditer(rendered):
                part = rendered[previous : match.start()]
                output.append(part)
                length += len(part)
                number, begin = tags[match.group()]
                if begin:
                    positions[number] = length
                elif number in positions:
                    index, path, value, channel = fields[number]
                    spans.append(
                        (
                            positions.pop(number),
                            length,
                            index,
                            messages[index]["role"],
                            channel,
                        )
                    )
                    covered.add(number)
                previous = match.end()
        output.append(rendered[previous:])
        if "".join(output) == text:
            for index, message in enumerate(messages):
                if not message.get("tool_calls"):
                    continue
                # Source field offsets alone cannot supervise JSON punctuation
                # and numeric arguments. Qualify the complete rendered turn.
                regions = []
                for match in re.finditer(
                    r"<tool_call>.*?</tool_call>", text, re.DOTALL
                ):
                    if any(
                        a >= match.start() and b <= match.end() and i == index
                        for a, b, i, _, _ in spans
                    ):
                        regions.append(
                            (
                                match.start(),
                                match.end(),
                                index,
                                message["role"],
                                message.get("channel", "final"),
                            )
                        )
                if len(regions) == len(message["tool_calls"]):
                    spans.extend(regions)
                    continue
                try:
                    before = template.render(
                        messages[:index],
                        tokenizer,
                        tools=record.original.get("tools"),
                        **kwargs,
                    )
                    through = template.render(
                        messages[: index + 1],
                        tokenizer,
                        tools=record.original.get("tools"),
                        **kwargs,
                    )
                    prompt = template.render(
                        messages[:index],
                        tokenizer,
                        tools=record.original.get("tools"),
                        add_generation_prompt=True,
                        **kwargs,
                    )
                except Exception as error:
                    raise DataError(
                        "Tool-call supervision needs a prefix-stable or generation-aware template"
                    ) from error
                if not text.startswith(through) or not through.startswith(before):
                    raise DataError(
                        "Tool-call template changes earlier turns; provide explicit token labels"
                    )
                start = len(prompt) if through.startswith(prompt) else len(before)
                spans.append(
                    (
                        start,
                        len(through),
                        index,
                        message["role"],
                        message.get("channel", "final"),
                    )
                )
            omitted = [
                {
                    "message": fields[i][0],
                    "path": list(fields[i][1]),
                    "channel": fields[i][3],
                }
                for i in range(len(fields))
                if i not in covered
            ]
            return (
                text,
                spans,
                {
                    "template": template.fingerprint,
                    "omitted_fields": omitted,
                    "boundary_method": "verified_field_spans_and_token_offsets",
                },
            )
    raise DataError(
        "Template transforms content ambiguously; use a generation-aware custom template or explicit pretokenized labels"
    )
