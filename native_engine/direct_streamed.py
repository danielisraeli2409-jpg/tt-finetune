"""Build a fresh graph from the original streamed decoder owners."""

from dataclasses import replace

import torch

from .direct_regions import DirectRegionTrace


def trace_streamed_layer_forward(packed, *, layer, numerical_contract):
    """Compile-time forward of one packed decoder layer.

    The caller supplies the original packed layout and selected numerical
    contract. Frozen tensors belong to preparation and are used as placed
    inputs. Trainable pages are read from the current optimizer generation.
    """
    from tt_finetune.runtime.streamed_layer import StreamedLayerForward

    trace = DirectRegionTrace()
    initializers = {}

    def seed(name, shape, dtype, prefix):
        role = f"seed.{name}"
        initializers[role] = {"shape": list(shape), "dtype": str(dtype), "prefix": list(prefix)}
        return trace.input(role, shape, dtype)

    def operand(name, tensor):
        return trace.input(name, tensor.shape, tensor.dtype)

    shape = packed.shape
    hidden = trace.input("hidden", (shape.batch_size * shape.sequence_length, shape.hidden_features),
                         torch.bfloat16)
    frozen = {name: operand(f"frozen.{name}", tensor)
              for name, tensor in zip(packed.frozen_slot_names, packed.block_template, strict=True)}
    if shape.position_mode(layer) != "none":
        packed = replace(packed, rotary_pages=operand("rotary_pages", packed.rotary_pages))
    owner = StreamedLayerForward(packed, layer=layer, device=hidden.device, shared_frozen=frozen,
                                 numerical_contract=numerical_contract, seed_input=seed)
    owner.state.refresh_trainables(operand("parameter_pages", packed.trainable_pages))
    result = owner.forward(hidden)
    optional = set(initializers)
    if not shape.has_bias:
        optional.update(f"frozen.{role}_bias" for role in ("q", "k", "v"))
    graph, interface = trace.finish({"hidden": result}, optional_inputs=optional)
    interface["seed_initializers"] = {role: initializers[role] for role in initializers
                                      if role not in interface["unused_inputs"]}
    interface["numerical_contract"] = numerical_contract
    interface["layer"] = layer
    return graph, interface
