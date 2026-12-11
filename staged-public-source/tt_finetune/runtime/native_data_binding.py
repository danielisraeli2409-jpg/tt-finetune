"""Separate CPU preparation identity from the existing numerical input ABI.

These fields change the bytes supplied at the declared input ports, not the
numerical program. Geometry, attention/position/packing contracts, model,
adapter and optimizer settings remain exact. The full request and data cursor
keep their own identities; reuse never acknowledges an update or a cursor.
"""

from copy import deepcopy


CPU_DATA_FIELDS = frozenset({
    "format", "messages_field", "prompt_field", "response_field", "text_field",
    "system_prompt", "assistant_only_loss", "chat_template_enable_thinking",
    "text_transform", "truncation", "append_eos_token", "tokenization_workers",
    "dataloader_workers", "prefetch_batches", "chat_template", "template_override",
    "template_kwargs", "column_mapping", "role_aliases", "channel_aliases", "loss",
    "assistant_turns", "reasoning_loss", "reasoning_delimiters",
    "supervise_end_of_message", "exclude_roles", "exclude_token_sequences",
    "fully_masked", "truncation_side", "long_documents", "window_stride",
    "shuffle_buffer_size", "seed", "max_record_chars", "max_messages",
    "sample_limit", "eval_sample_limit", "invalid_records", "formatting_id",
    "drop_last",
})


def numerical_request(request):
    result = deepcopy(request)
    # Historical API approval ancestry is not part of the numerical program.
    result.pop('reviewed_native_public_policy',None)
    result["data"] = {key: value for key, value in result["data"].items()
                      if key not in CPU_DATA_FIELDS}
    data = result["data"]
    isolated = bool(data.get("packing_strategy")) and data.get("packing_boundary") == "isolated"
    if not isolated:
        # Unpacked and explicitly continuous packing both consume the same
        # causal ports. Actual positions/physical shapes remain validated.
        for key in ("packing", "packing_strategy", "packing_buffer_size", "packing_boundary"):
            data.pop(key, None)
        data["native_attention_boundary"] = "causal"
    return result


def rebind_data(manifest, expected, *, origin):
    """Return a new exact request binding without changing numerical artifacts.

    The caller verifies the original artifact before using this function, and
    verifies the result before publishing. Actual frames are still validated
    against every typed input and mask/position contract before device launch.
    """
    original = manifest["request"]
    if numerical_request(original) != numerical_request(expected):
        return None
    semantics = manifest.get("input_semantics", {})
    if semantics.get("attention_mask") not in {"all_tokens", "right_padding_causal", "explicit"}:
        return None
    result = deepcopy(manifest)
    result["request"] = deepcopy(expected)
    result["data_preparation_reuse"] = dict(
        contract="UNCHANGED_NUMERICAL_PROGRAM_WITH_TYPED_DYNAMIC_DATA_V1",
        origin=origin,
        changed_CPU_fields=sorted(key for key in CPU_DATA_FIELDS
                                 if original["data"].get(key) != expected["data"].get(key)),
        numerical_images_or_optimizer_or_geometry_changed=False,
        actual_input_contract_validation_required=True,
        original_data_cursor_or_training_state_reused=False,
    )
    return result
