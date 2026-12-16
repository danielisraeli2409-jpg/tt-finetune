"""Experimental streamed layers under the existing segmented device scheduler.

This is a forward/backward stack component, not public admission or an
optimizer. It reuses the established device-data boundary and native layer
owners. No host activation/gradient transfer or new attention math is added.
"""
from __future__ import annotations

import torch
from dataclasses import replace

from .segmented_resident_engine import _device_data_leaves
from .streamed_layer import StreamedLayerForward
from .streamed_layer_backward import StreamedLayerBackward


def rebind_streamed_layer(owner, boundary, extra=(), *, live_roots=None):
    """Retire historical lazy graphs while retaining every saved operand.

    The attention context includes rotated Q/K/V that are not ordinary layer
    checkpoints. Omitting them leaves a hidden forward graph in backward.
    Resolve all handles atomically, including persistent DPS destinations.
    """
    dictionaries = [owner.state.frozen, owner.state.trainable]
    if live_roots is None:
        dictionaries.append(owner._buffers)
    context = None
    if owner._backward_state is not None:
        checkpoints, context, generation = owner._backward_state
        if live_roots is None:
            dictionaries.append(checkpoints)
        else:
            replay = owner.compiled_replay_active
            bank = owner._compiled_replay_buffers if replay else owner._compiled_reported_buffers
            pending = getattr(owner.compiled_attention, "pending", None)
            if (context is None or generation != owner.state.trainable_generation
                    or owner._buffers is not bank or (replay and pending is not context)
                    or (not replay and pending is not None)
                    or any(key.startswith("backward.") for key in bank)):
                raise RuntimeError("Live decoder roots require the original current checkpoint lease")
            kept = {key: checkpoints[key] for key in live_roots}
            dictionaries.append(kept)
    elif live_roots is not None:
        raise RuntimeError("Live decoder roots require a saved training checkpoint")
    # NoPE has no rotary operands. Preserve the exact historical RoPE order,
    # but do not send absent tables through the device-data ownership boundary.
    names = tuple(name for name in ("bf16_seed", "fp32_seed", "cosine", "sine")
        if getattr(owner, name) is not None)
    sources = [getattr(owner, name) for name in names]
    for values in dictionaries:
        sources.extend(values.values())
    if context is not None and (live_roots is None or owner.compiled_replay_active):
        sources.extend(context.saved_tensors)
    sources.extend(extra)
    unique = tuple({id(value): value for value in sources}.values())
    leaves = boundary(unique)
    if len(leaves) != len(unique):
        raise RuntimeError("streamed device boundary returned the wrong tensor count")
    replacements = dict(zip((id(value) for value in unique), leaves, strict=True))
    for name in names:
        setattr(owner, name, replacements[id(getattr(owner, name))])
    for values in dictionaries:
        values.update({key: replacements[id(value)] for key, value in values.items()})
    if context is not None and (live_roots is None or owner.compiled_replay_active):
        context.saved_tensors = tuple(replacements[id(value)] for value in context.saved_tensors)
    if live_roots is not None:
        # Saved aliases own the materialized handles after the original
        # synchronous completion. Until then, the entire bank stays alive.
        owner._buffers.clear()
        owner._backward_state = (kept, context if owner.compiled_replay_active else None, generation)
    return tuple(replacements[id(value)] for value in extra)


def _retire_completed_backward_destinations(owner):
    """Drop completed-layer scratch roots, never returned gradient storage.

    Called only AFTER the chain's synchronous materialization/rebind boundary.
    The next layer does not consume this layer's temporary projection/norm/
    activation destinations. Keeping their dictionary roots retains a whole
    backward workspace for every sequential layer and physical bucket.

    Gradients, optional captures and the carried dHidden already have their
    own references; deleting a destination-cache entry does not mutate them.
    Forward checkpoints, attention state, frozen/trainable operands and the
    monotonically increasing destination identity namespace are untouched.
    Fresh destinations are constructed by the existing _buffer implementation
    on the next backward, with the same geometry and disjoint seed identities.
    """
    if owner._backward_state is not None:
        raise RuntimeError("cannot retire destinations while streamed backward is pending")
    names = tuple(name for name in owner._buffers if name.startswith("backward."))
    for name in names:
        del owner._buffers[name]
    return names


def _retire_completed_forward_destinations(owner):
    """Release completed FW cache roots, not tensors owned by live consumers.

    The caller has ALREADY synchronously materialized the layer and handed
    off any reported inputs/final hidden, returned gradients or captures.
    A saved checkpoint/attention lease forbids retirement. Clearing cache
    roots does not overwrite those consumers or touch frozen/trainable state,
    rotary tables, seeds or the monotonically increasing destination identity.
    """
    if (owner._backward_state is not None
            or getattr(getattr(owner, 'compiled_attention', None), 'pending', None) is not None):
        raise RuntimeError("cannot retire forward destinations while a checkpoint is pending")
    names = tuple(name for name in owner._buffers if not name.startswith("backward."))
    for name in names:
        del owner._buffers[name]
    return names


def _compact_completed_reported_checkpoint(owner, output):
    """After materialization, keep only the local replay's reported roots.

    This is NOT ordinary checkpoint retirement. Only the explicitly selected
    bounded local-replay owner may discard its other reported intermediates:
    its backward rematerializes each layer from the retained input. Preserve
    the generation and output reference, without a new fence or tensor read.
    Validate the whole lease before changing any dictionary or checkpoint.
    """
    saved = owner._backward_state
    if (not getattr(owner, '_compact_reported_forward', False)
            or owner.compiled_replay_active or saved is None
            or owner._buffers is not owner._compiled_reported_buffers
            or owner._buffers is owner._compiled_replay_buffers
            or any(n.startswith('backward.') for n in owner._buffers)
            or getattr(getattr(owner, 'compiled_attention', None), 'pending', None) is not None):
        raise RuntimeError('reported compaction requires the completed bounded local-replay bank')
    checkpoints, _context, generation = saved
    source = checkpoints.get('input')
    if (generation != owner.state.trainable_generation
            or getattr(owner, '_reported_compacted_generation', None) == generation
            or not isinstance(source, torch.Tensor) or not isinstance(output, torch.Tensor)
            or checkpoints.get('output') is not output
            or source.shape != output.shape or source.dtype != output.dtype
            or source.device != output.device):
        raise RuntimeError('reported compaction lost its materialized output or parameter generation')
    names = tuple(owner._buffers)
    from .streamed_checkpoint_retention import checkpoint_for_retention, retain_reported_layer
    if retain_reported_layer(owner.state.layer):
        saved, attention = checkpoint_for_retention(owner, checkpoints, _context, source, output)
        owner._backward_state = (saved, attention, generation)
    else:
        owner._backward_state = ({'input': source, 'output': output}, None, generation)
    owner._buffers.clear()
    owner._reported_compacted_generation = generation
    owner._reported_forward_retirements = getattr(owner, '_reported_forward_retirements', 0) + 1
    return names


class StreamedLayerChain:
    """Schedule native layers with bounded compilation and explicit lifetimes."""

    def __init__(self, packed, *, device, tensor_power_norms=("q","k"),
                 shared_frozen_from=None, seed_namespace=0, numerical_contract=None,
                 placed_frozen=None, seed_input=None, placed_rotary=None, share_bucket_trainables=False):
        if packed.abi_version != "streamed_v2":
            raise ValueError("streamed layer chain requires streamed_v2 state")
        self.packed = packed
        self.device = torch.device(device)
        if placed_frozen is not None and (shared_frozen_from is not None or len(placed_frozen) != packed.shape.layers):
            raise ValueError("Placed frozen operands must cover the complete streamed decoder")
        if packed.row_major_frozen and placed_frozen is None:
            raise ValueError("Borrowed CPU frozen matrices require explicitly placed operands")
        if placed_rotary is not None:
            from .segmented_resident_engine import building_symbolic_streamed_graph

            if not building_symbolic_streamed_graph() or len(placed_rotary) != packed.shape.layers:
                raise ValueError("Placed rotary inputs must cover the isolated symbolic decoder")
        if share_bucket_trainables and shared_frozen_from is None:
            raise ValueError("A shared trainable bank requires its canonical frozen chain")
        if shared_frozen_from is not None:
            other = shared_frozen_from
            if (other.device != self.device or other._failed or other._pending or
                other.packed.frozen_pages is not packed.frozen_pages or
                other.packed.trainable_pages is not packed.trainable_pages or
                other.packed.gradient_plan is not packed.gradient_plan or
                replace(other.packed.shape,sequence_length=packed.shape.sequence_length,
                        batch_size=packed.shape.batch_size) != packed.shape):
                raise ValueError("shared frozen chain must be idle and use the same model state")
        self._pending = False
        self._failed = False
        # The unobserved compiled token/head normalization derivative uses
        # tensor-valued exponent one; captured per-edge graphs can instead
        # scalarize it. Preserve the chosen execution contract explicitly.
        from .streamed_compiled_replay import is_original_compiled_contract,original_contract_norms
        if numerical_contract is not None and not is_original_compiled_contract(numerical_contract):
            raise ValueError('unknown streamed numerical contract')
        self.tensor_power_norms = (original_contract_norms(numerical_contract)
            if numerical_contract is not None else tuple(tensor_power_norms))
        selection=({'numerical_contract':numerical_contract} if numerical_contract is not None else {})
        self.layers = []
        frozen = packed.frozen_pages.to(device) if shared_frozen_from is None and placed_frozen is None else None
        for index in range(packed.shape.layers):
            shared = None if shared_frozen_from is None else shared_frozen_from.layers[index].state.frozen
            if placed_frozen is not None:
                shared = placed_frozen[index]
            seed = None if seed_input is None else (
                lambda name, shape, dtype, prefix, layer=index: seed_input(layer, name, shape, dtype, prefix)
            )
            bank = ({'trainable_bank_owner':shared_frozen_from.layers[index].state}
                    if share_bucket_trainables else {})
            owner = StreamedLayerForward(packed, layer=index, device=device,
                shared_frozen=shared,seed_namespace=seed_namespace,seed_input=seed,
                placed_rotary=None if placed_rotary is None else placed_rotary[index], **selection, **bank)
            if shared is None:
                owner.state.load_frozen(frozen)
            rebind_streamed_layer(owner, self._boundary)
            self.layers.append(owner)
        self.layers = tuple(self.layers)

    def _boundary(self, values):
        return _device_data_leaves(tuple(values),allow_materialized_aliases=True) if self.device.type == "xla" else tuple(values)

    @torch.no_grad()
    def forward_hidden(self, hidden, current_parameters, *, save_backward=True):
        if self._failed:
            raise RuntimeError("streamed chain failed; construct a fresh chain before reuse")
        if self._pending:
            raise RuntimeError("consume streamed chain backward before another forward")
        if tuple(current_parameters.shape) != tuple(self.packed.trainable_pages.shape):
            raise ValueError("current parameter pages do not match the canonical state")
        self._pending = save_backward
        try:
            hidden, current_parameters = self._boundary((hidden, current_parameters))
            for owner in self.layers:
                owner.state.refresh_trainables(current_parameters)
                rebind_streamed_layer(owner, self._boundary)
                hidden = owner.forward(hidden, save_backward=save_backward)
                compact = save_backward and getattr(owner, '_compact_reported_forward', False)
                live_roots = None
                if compact:
                    from .streamed_checkpoint_retention import PROJECTION_PREFIX, retained_groups, retained_leaves

                    index = owner.state.layer
                    if PROJECTION_PREFIX in retained_groups(index):
                        live_roots = ("input", "output", *retained_leaves(index))
                hidden, = rebind_streamed_layer(owner, self._boundary, (hidden,), live_roots=live_roots)
                if compact:
                    _compact_completed_reported_checkpoint(owner, hidden)
                elif not save_backward:
                    # The returned hidden has its own materialized reference;
                    # validation has no saved backward/checkpoint consumer.
                    # Retire only AFTER the unchanged synchronous boundary.
                    _retire_completed_forward_destinations(owner)
            return hidden
        except Exception:
            self._failed = True
            raise

    @torch.no_grad()
    def backward_raw(self, top_gradient, *, capture_input_gradients=False, capture_layer=None,
                     recompute_layer=None, original_loss_projection=False):
        from .streamed_phase_attribution import phase_clock

        if self._failed:
            raise RuntimeError("streamed chain failed; construct a fresh chain before reuse")
        if not self._pending:
            raise RuntimeError("streamed chain backward requires a preceding forward")
        if recompute_layer is not None and not callable(recompute_layer):
            raise TypeError("streamed local replay must be a layer callback")
        try:
            self.last_input_gradients = {} if capture_input_gradients else None
            self.last_backward_edges = None
            gradient, = self._boundary((top_gradient,))
            named = {}
            for index in reversed(range(len(self.layers))):
                owner = self.layers[index]
                if recompute_layer is not None:
                    # top_gradient has ALREADY crossed the unchanged boundary;
                    # no loss executable overlaps this local rematerialization.
                    recompute_layer(index)
                phase = phase_clock("layer_adjoint")
                backward = StreamedLayerBackward(owner, tensor_power_norms=self.tensor_power_norms,
                                                 original_loss_projection=original_loss_projection)
                if capture_layer == index:
                    gradient, values, edges = backward.backward(gradient, capture=True)
                else:
                    gradient, values = backward.backward(gradient)
                    edges = {}
                phase("operator_submission_and_nested_completions")
                leaves = rebind_streamed_layer(owner, self._boundary,
                                               (gradient, *values.values(), *edges.values()))
                phase("completion_and_ownership")
                gradient = leaves[0]
                if self.last_input_gradients is not None:
                    self.last_input_gradients[index] = gradient
                local = dict(zip(values, leaves[1:1+len(values)], strict=True))
                if edges:
                    self.last_backward_edges = dict(zip(edges,leaves[1+len(values):],strict=True))
                _retire_completed_backward_destinations(owner)
                _retire_completed_forward_destinations(owner)
                for region in self.packed.regions:
                    if region.layer == index and region.parameter_name is not None:
                        named[region.parameter_name] = local[region.short_name]
            packing = phase_clock("layer_adjoint")
            arena, gradient = self._boundary((self.packed.pack_logical_gradients(named), gradient))
            packing("gradient_pack_and_completion")
            self._pending = False
            return arena, gradient
        except Exception:
            self._failed = True
            raise
