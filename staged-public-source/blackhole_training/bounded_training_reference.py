"""Diagnostic layer recomputation with host checkpoints, never a timed executor.

Preserve the existing per-layer forward submission boundaries, but retain only
host hidden checkpoints between layers. Replay one reference autograd layer at
a time in backward. Silicon equivalence to the unbounded reference must be
qualified separately before this can supply long-sequence evidence.
"""
from contextlib import contextmanager

import torch
import torch.nn.functional as F


@contextmanager
def _parameters(owner, values):
    original = owner.state.trainable
    owner.state.trainable = values
    try:
        yield
    finally:
        owner.state.trainable = original


def bounded_reference_backward(*, layers, initial, parameters, regions, edges,
                               labels, reference, synchronize,
                               observe_output=None):
    """Populate the same logical parameter .grad fields using bounded replay."""
    groups = [tuple(r for r in regions if r.layer == i and r.parameter_name is not None)
              for i in range(len(layers))]
    names = [r.parameter_name for group in groups for r in group]
    if len(names) != len(set(names)) or set(names) != set(parameters):
        raise ValueError("bounded reference requires unique per-layer trainables")
    local_parameters = [{r.short_name:parameters[r.parameter_name] for r in group}
                        for group in groups]
    device = initial.device
    batch, sequence, width = initial.shape
    if batch != 1:
        raise ValueError("reference layer ABI currently requires batch one")
    checkpoints = [initial.detach().cpu().reshape(sequence, width).clone()]
    for i, owner in enumerate(layers):
        leaf = checkpoints[-1].to(device).requires_grad_(True)
        with _parameters(owner, local_parameters[i]):
            output = reference(owner, leaf)
        synchronize()
        saved = output.detach().cpu().clone()
        if observe_output is not None:
            observe_output(i, saved)
        checkpoints.append(saved)
        del leaf, output

    leaf = checkpoints.pop().to(device).requires_grad_(True)
    logits = F.linear(edges.final_norm(leaf.reshape(batch, sequence, width)),
                      edges.lm_head_weight)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, edges.vocabulary_size),
                           labels[:, 1:].reshape(-1), ignore_index=-100)
    loss.backward()
    synchronize()
    loss_host = loss.detach().cpu()
    gradient = leaf.grad.detach().cpu().clone()
    del leaf, logits, loss

    for i in reversed(range(len(layers))):
        leaf = checkpoints.pop().to(device).requires_grad_(True)
        with _parameters(layers[i], local_parameters[i]):
            output = reference(layers[i], leaf)
        synchronize()
        output.backward(gradient.to(device))
        synchronize()
        gradient = leaf.grad.detach().cpu().clone()
        del leaf, output
    return loss_host
