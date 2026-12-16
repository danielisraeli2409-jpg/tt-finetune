"""Actual trainable Source norms on the existing original-ordinal blocks.

Frozen norms retain their literal separate centered/mean residual arrivals.
Only a real trainable high-level Source owner consumes the joint residual VJP.
No extra optimizer, parameter copy, alternate decoder or arithmetic substitute.
"""
import torch
from .dense_promoted_affine_block import affine_adjoint_pieces
from .dense_trainable_layer_norm import SourceTTTrainableLayerNormBinding


class OriginalOrdinalSourceNorms:
    source_joint_norm_slots = frozenset(('input', 'post'))

    def _initialize_source_norm_ports(self):
        self.native_norms = {}
        self.generation = 0

    def _retire_source_norm(self, owner, extra=()):
        values = tuple({id(value): value for value in (*owner.boundary_tensors(), *extra)}.values())
        if not values:
            return ()
        leaves = tuple(self.boundary(values))
        if (len(leaves) != len(values) or any(a.shape != b.shape or a.dtype != b.dtype
                or a.device != b.device or a.stride() != b.stride()
                for a,b in zip(values,leaves,strict=True))):
            raise ValueError('Ordinal Source norm boundary changed an actual typed lifetime')
        mapping = dict(zip(map(id,values),leaves,strict=True))
        owner.rebind_leaves(mapping)
        return tuple(mapping[id(value)] for value in extra)

    def _norm_forward(self, role, value, *, save_backward=True):
        owner = self.native_norms.get(role)
        if owner is None:
            if role in getattr(self,'required_source_norm_slots',()):
                raise RuntimeError('Actual trainable ordinal norm source owner has not been bound; no frozen snapshot fallback')
            return super()._norm_forward(role,value)
        if (not isinstance(owner,SourceTTTrainableLayerNormBinding)
                or owner.input_dtype != torch.float32 or not (owner.parameter_names or owner.allow_frozen)
                or not callable(getattr(owner,'backward_with_residual',None))):
            raise ValueError('Ordinal trainable norm needs the actual high-level joint Source VJP owner')
        output,saved = owner.forward(value,save_backward=save_backward)
        output, = self._retire_source_norm(owner,(output,))
        return output,owner.pending if save_backward else None

    def _norm_backward_with_residual(self,role,saved,gradient,residual):
        owner = self.native_norms.get(role)
        if owner is None:
            # The accepted frozen owner and exact original arrival order stay
            # literal. Never replace this with an isolated completed dX.
            centered,mean = affine_adjoint_pieces(saved,gradient,self.norms[role][0])
            result, = self._retire((residual+centered)+mean)
            return result
        if owner.parameter_names:
            result=owner.backward_with_residual(saved,gradient,residual)
        else:
            # Frozen high-level affine norm in the original program completes
            # batch_norm_grad before adding the residual gradient on the left.
            result=residual+owner.backward(saved,gradient)
        result, = self._retire_source_norm(owner,(result,))
        return result

    def refresh_source_norms(self,logical,*,save_backward):
        for owner in self.native_norms.values():
            owner.refresh(logical)
            owner._source_save_backward=save_backward
            self._retire_source_norm(owner)

    def take_source_norm_gradients(self):
        result = {}
        for owner in self.native_norms.values():
            gradients=owner.take_gradients()
            if result.keys() & gradients.keys():
                raise ValueError('Ordinal norm roots require their actual shared-gradient arrival owner')
            result.update(gradients)
        return result

    def suspend_source_norm_checkpoints(self,*,completed_boundary):
        if completed_boundary is not True:
            raise RuntimeError('Ordinal norm suspension requires actual completed forward boundary')
        for owner in self.native_norms.values():
            saved=owner.pending
            if saved is None or owner._gradients is not None:
                raise RuntimeError('Ordinal norm suspension lost an unconsumed same-generation checkpoint')
            saved.require_unchanged_runtime_inputs()
            if saved.generation!=owner.generation or saved.authority is not owner.authority:
                raise RuntimeError('Ordinal norm suspension cannot substitute a packed generation')
            # All dropped intermediates are complete. Only original layer
            # input+current affine are leased; rematerialization keeps the
            # SAME owner/generation and does not refresh or retain an autograd graph.
            owner.pending=None
