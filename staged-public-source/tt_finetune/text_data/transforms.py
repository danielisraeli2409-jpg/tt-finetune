"""Shared historical text transformations; no accelerator dependencies."""

import re


def transform_text(text, name="none"):
    text = str(text or "")
    if name == "none":
        return text
    if name != "router_moa_tokens":
        raise ValueError(f"Unknown text_transform={name!r}")

    replacements = [
        ("Conversation state:", "<|conversation_state|>"),
        ("ASSISTANT_PIPE:", "<|assistant_pipe|>"),
        ("TOOL_RESULT:", "<|tool_result|>"),
        ("UPSTREAM_DECISION_SOURCE:", "<|upstream_decision_source|>"),
        ("UPSTREAM_MODE_ACTION:", "<|upstream_mode_action|>"),
        ("UPSTREAM_PARAMS:", "<|upstream_params|>"),
    ]
    for raw, token in replacements:
        text = text.replace(raw, token)

    mode_tokens = {
        "s": "<|ma_s|>",
        "m": "<|ma_m|>",
        "ts": "<|ma_ts|>",
        "tm": "<|ma_tm|>",
        "f": "<|ma_f|>",
        "c": "<|ma_c|>",
        "q": "<|ma_q|>",
    }

    def encode_mode_action(match):
        mode = match.group(1)
        payload = match.group(2)
        if payload == "<NONE>":
            return mode_tokens[mode] + "<|none|>"
        actions = [action.strip() for action in payload.split(",") if action.strip()]
        return mode_tokens[mode] + "".join(f"{action}|" for action in actions)

    text = re.sub(
        r"MA\|(ts|tm|s|m|f|c|q)\|([^\s\r\n]+)",
        encode_mode_action,
        text,
    )
    text = text.replace("PV|", "<|pv|>")
    text = text.replace("SP|", "<|sp|>")
    text = text.replace("<NONE>", "<|none|>")
    text = text.replace("<EMPTY>", "<|empty|>")
    for raw, token in {
        "|I": "<|emo_i|>",
        "|H": "<|emo_h|>",
        "|J": "<|emo_j|>",
        "|S": "<|emo_s|>",
    }.items():
        text = text.replace(raw, token)
    return text
