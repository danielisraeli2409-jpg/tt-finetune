"""Trace the existing causal training and held-out loss expressions."""

import torch

from .direct_regions import trace_region


def causal_loss_region(model, descriptor, mapping, *, batch_size, sequence_length, flat_hidden=False,
                       inference_only=False, loss_divisor=1):
    from tt_finetune.runtime.causal_lm import CausalLMDeviceEdges, causal_evaluation_loss
    from tt_finetune.runtime.loss_backward import loss_divisor_options

    norm = model.get_submodule(mapping.final_norm_path)
    head = model.get_submodule(mapping.lm_head_path)
    if getattr(head, "bias", None) is not None:
        raise ValueError("The causal loss owner requires a bias-free head")
    epsilon = norm.variance_epsilon if descriptor.norm_kind == "rms_norm" else norm.eps
    bias = getattr(norm, "bias", None)
    hidden_shape = (batch_size, sequence_length, descriptor.hidden_size)
    input_shape = (batch_size * sequence_length, descriptor.hidden_size) if flat_hidden else hidden_shape
    inputs = {
        "hidden": (input_shape, torch.bfloat16),
        "labels": ((batch_size, sequence_length), torch.int64),
        "norm_weight": (tuple(norm.weight.shape), torch.bfloat16),
        "lm_head_weight": (tuple(head.weight.shape), torch.bfloat16),
    }
    if bias is not None:
        inputs["norm_bias"] = (tuple(bias.shape), torch.bfloat16)

    def edges_for(values):
        return CausalLMDeviceEdges(
            embedding_weight=None, embedding_weight_host=None,
            final_norm_weight=values["norm_weight"], lm_head_weight=values["lm_head_weight"],
            lm_head_weight_t=None, final_norm_epsilon=epsilon,
            final_norm_kind=descriptor.norm_kind, final_norm_bias=values.get("norm_bias"),
        )

    def causal_loss(values, *, replay=None, edges=None):
        if edges is None:
            edges = edges_for(values)
        hidden = values["hidden"].reshape(hidden_shape)
        if inference_only:
            if replay is not None:
                raise ValueError("Evaluation cannot use training rematerialization")
            with torch.no_grad():
                loss = causal_evaluation_loss(edges, hidden, values["labels"])
            return {"loss": loss}
        loss, gradient = edges.loss_and_top_gradient(
            hidden, values["labels"], loss_contract="public_logits", **loss_divisor_options(loss_divisor),
            **(dict(backward_hidden=replay.reshape(hidden_shape), compiled_backward_math=True)
               if replay is not None else {}),
        )
        return {"loss": loss, "decoder_gradient": gradient.reshape(input_shape)}

    return inputs, causal_loss, edges_for


def trace_causal_loss(model, descriptor, mapping, *, batch_size, sequence_length, flat_hidden=False,
                      inference_only=False):
    inputs, causal_loss, _ = causal_loss_region(
        model, descriptor, mapping, batch_size=batch_size, sequence_length=sequence_length, flat_hidden=flat_hidden,
        inference_only=inference_only,
    )
    graph, report = trace_region(inputs, causal_loss)
    report.update(norm_kind=descriptor.norm_kind, norm_path=mapping.final_norm_path, head_path=mapping.lm_head_path)
    return graph, report
