"""One packed-state authority through actual typed mixed sequential blocks.

Blocks/phase plans are admitted by their semantic factory, never model labels.
All adapter values refresh from current DEVICE pages each step. No reference
frames, host gradients, decoder autograd or second optimizer authority.
"""
import torch
from .dense_mixed_sequential_block import MixedSequentialBlock
from .dense_projection import retire_attention_boundary_scratch, retire_completed_layer_destinations

ROLE = {'mlp_up': 'up', 'mlp_down': 'down'}
ROLES = ('q', 'k', 'v', 'o', 'mlp_up', 'mlp_down')


class PhasedSequentialLayerChain:
    def __init__(self, packed, blocks, *, boundary):
        if (packed.abi_version != 'dense_adapters_v1'
                or not isinstance(blocks, tuple) or len(blocks) != len(packed.canonical.layers) or not blocks
                or any(not isinstance(b, MixedSequentialBlock) for b in blocks) or not callable(boundary)):
            raise ValueError('phased chain needs actual variable-role packed state and all typed blocks')
        self.device = blocks[0].device
        if (any(b.device != self.device or b.tokens != packed.shape.sequence_length
                or b.batch_size != packed.shape.batch_size or b.hidden != packed.shape.hidden_features for b in blocks)
                or any(b.contract.input_dtype != torch.float32 or b.contract.frozen_input for b in blocks[1:])):
            raise ValueError('phased chain block dtype/physical geometry/lifetime handoff differs')
        names = []
        for layer, block in zip(packed.canonical.layers, blocks, strict=True):
            if {p.role for p in layer.projections} != set(ROLES):
                raise ValueError('phased chain requires its actual separate-QKV ordinary projection roles')
            for role in ROLES:
                p, owner = layer.projection(role), block.projections[ROLE.get(role, role)]
                if p.weight_out_in.shape != (owner.outputs, owner.inputs):
                    raise ValueError('phased chain projection geometry differs from canonical state')
                names.extend((p.a_parameter_name, p.b_parameter_name))
        if len(names) != len(set(names)) or set(names) != set(packed.canonical.parameter_order):
            raise ValueError('phased chain parameter identity/order coverage is incomplete or duplicated')
        self.packed, self.layers, self._boundary = packed, blocks, boundary
        self._pending = self._failed = False
        self.retire_completed_layer_destinations = False
        self.released_layer_destination_buffers = 0

    def _complete_layer_boundary(self, block, extra):
        if not self.retire_completed_layer_destinations:
            return retire_attention_boundary_scratch((block.attention,), boundary=self._boundary, extra=extra)
        leaves, released = retire_completed_layer_destinations(
            block.destinations, block.attention, boundary=self._boundary, extra=extra)
        self.released_layer_destination_buffers += released
        return leaves

    @torch.no_grad()
    def forward_hidden(self, hidden, current_parameters, frame, *, save_backward=True):
        if self._pending or self._failed:
            raise RuntimeError('phased chain requires a healthy idle generation')
        if type(save_backward) is not bool:
            raise ValueError('phased chain saved ownership must be an explicit Boolean')
        try:
            logical = self.packed.logical_state(current_parameters)
            for layer, block in zip(self.packed.canonical.layers, self.layers, strict=True):
                for role in ROLES:
                    p = layer.projection(role)
                    a, b = self._boundary((logical[p.a_parameter_name], logical[p.b_parameter_name]))
                    block.projections[ROLE.get(role, role)].refresh(a, b)
                hidden = block.forward(hidden, frame, save_backward=save_backward)
                hidden, = self._complete_layer_boundary(block, (hidden,))
            self._pending = save_backward
            return hidden
        except Exception:
            self._failed = True
            raise

    @torch.no_grad()
    def backward_raw(self, top):
        if self._failed or not self._pending:
            raise RuntimeError('phased chain backward requires its exact healthy generation')
        try:
            gradient, named = top, {}
            for layer, block in reversed(tuple(zip(self.packed.canonical.layers, self.layers, strict=True))):
                if gradient is None:
                    raise RuntimeError('a non-initial block dropped its required input adjoint')
                gradient, values = block.backward(gradient)
                names = tuple(values)
                extra = (() if gradient is None else (gradient,))+tuple(t for name in names for t in values[name])
                leaves = self._complete_layer_boundary(block, extra)
                if gradient is not None:
                    gradient, *leaves = leaves
                values = {name: tuple(leaves[2*i:2*i+2]) for i, name in enumerate(names)}
                for role in ROLES:
                    p = layer.projection(role)
                    da, db = values[ROLE.get(role, role)]
                    named[p.a_parameter_name], named[p.b_parameter_name] = da, db
            arena, = self._boundary((self.packed.pack_logical_gradients(named),))
            self._pending = False
            return arena, None if gradient is None else gradient.reshape(-1, gradient.shape[-1])
        except Exception:
            self._failed = True
            raise

    def provenance(self):
        return dict(contract='one_packed_authority_typed_phased_sequential_chain_v1',
            actual_blocks=[b.provenance() for b in self.layers], frozen_initial_input=self.layers[0].contract.frozen_input,
            parameter_order=list(self.packed.canonical.parameter_order), decoder_autograd=False,
            completed_layer_destination_lifetime=self.retire_completed_layer_destinations,
            released_layer_destination_buffers=self.released_layer_destination_buffers,
            host_evolving_arithmetic=self.device.type == 'cpu',
            CPU_diagnostic_NOT_native=self.device.type == 'cpu',
            native_model_accuracy_or_lifecycle_NOT_accepted=True)

    @property
    def owner_ids(self):
        """Actual constructed IDs, never evidence that a program executed."""
        result = set()
        for block in self.layers:
            result.update(block.operation_ids)
            for projection in block.projections.values():
                owner = getattr(projection, 'owner', projection)
                result.update(getattr(owner, 'operation_ids', ()))
                for name in ('forward_program', 'backward_program'):
                    operation = getattr(owner, name, None)
                    entry = getattr(operation, '_tt_lang_operation_entry', None)
                    if entry is not None:
                        result.add(entry.operation_id)
        return result
