"""Observed two-BF16-branch RMS matrix context for explicit compiled TT replay.

Existing norm kernels/defaults are unchanged; construction is not acceptance.
"""
from dataclasses import dataclass, replace
import torch
import torch.nn.functional as F
from .dense_literal_norm import DenseLiteralNorm, DenseLiteralNormCheckpoint
from .dense_rms_norm_caller import DenseRMSNormCaller, _OPS, _decode

CONTRACT = 'original_compiled_tt_scaled_sequential_rms_gqa_v1'
FRONTEND = dict(tt_legacy_compile=True, tt_use_aot_autograd=False,
                tt_enable_torch_fx_fusion_pass=False)

def require_branch_rounded_rms(caller):
    """Require the actual BF16-normalized-before-gamma RMS/adjoint graph."""
    if not isinstance(caller, DenseRMSNormCaller):
        raise ValueError('scaled RMS profile requires an observed RMS caller')
    fw, bw = caller.forward_nodes, caller.backward_nodes
    final = bw[-1]
    nodes = {n.output: n for n in bw}
    if (final.output != caller.gradient_index or final.operator != 'aten.add.Tensor'
            or final.dtype != torch.bfloat16 or len(final.args) != 2 or final.kwargs):
        raise ValueError('scaled RMS requires separately rounded BF16 adjoint branches')
    for arg in final.args:
        n = nodes.get(arg[1]) if arg[0] == 'tensor' else None
        if n is None or n.operator != 'aten._to_copy.default' or n.dtype != torch.bfloat16:
            raise ValueError('scaled RMS branches must be individually BF16 rounded')
    end = fw[-1]
    forward = {n.output: n for n in fw}
    if (end.output != caller.output_index or end.operator != 'aten.mul.Tensor'
            or end.dtype != torch.bfloat16 or len(end.args) != 2 or end.kwargs
            or ('tensor', 1) not in end.args):
        raise ValueError('scaled RMS requires raw BF16 gamma AFTER normalized BF16 cast')
    normalized = next(arg for arg in end.args if arg != ('tensor', 1))
    node = forward.get(normalized[1]) if normalized[0] == 'tensor' else None
    if node is None or node.operator != 'aten._to_copy.default' or node.dtype != torch.bfloat16:
        raise ValueError('scaled RMS must retain its normalized BF16 boundary before gamma')
    power = [n for n in bw if n.operator == 'aten.pow.Tensor_Scalar'
        and len(n.args) == 2 and n.args[0][0] == 'tensor'
        and n.args[1] == ('literal', 1.) and n.dtype == torch.float32 and not n.kwargs]
    if len(power) != 1 or forward.get(power[0].args[0][1], None) is None:
        raise ValueError('scaled RMS needs its recorded FP32 source power-one adjoint')
    if forward[power[0].args[0][1]].dtype != torch.float32:
        raise ValueError('matrix power must consume the actual saved FP32 source')
    # A 2D numerical context may remap ONLY the recorded normalized last axis.
    for n in (*fw, *bw):
        if n.operator in ('aten.mean.dim', 'aten.sum.dim_IntList'):
            if n.args[1] not in (('sequence', (('literal', -1),)),
                                 ('sequence', (('literal', 2),))):
                raise ValueError('scaled RMS context cannot move another reduction axis')
    return power[0]


@dataclass(frozen=True)
class MatrixRMSCheckpoint:
    original: DenseLiteralNormCheckpoint
    owner: object
    generation: int

    @property
    def tensors(self):
        return self.original.tensors

    def rebind(self, boundary):
        return replace(self, original=self.original.rebind(boundary))


class _SDKRMS(torch.nn.Module):
    def __init__(self, epsilon):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, source, gamma):
        from tt_torch.composite_ops import composite_rms_norm
        return composite_rms_norm(source, (source.shape[-1],), gamma, self.epsilon)


class MatrixScaledRMS(DenseLiteralNorm):
    """Explicit SDK primal / actual 2D literal two-BF16-branch adjoint.

    Final norm decomposes in the JOINT primal. Decoder norms remain SDK primals
    with independently recorded FP32 statistics. This differs deliberately from
    the rejected standalone 3D tensor-power probe and Gemma's raw-FP32 handoff.
    """
    def __init__(self, caller, weight, *, profile, final=False, **kwargs):
        self.power_node = require_branch_rounded_rms(caller)
        super().__init__(caller, weight, adjoint_boundary='consumer', **kwargs)
        self.profile, self.final = profile, final
        self.tensor_one, = self._boundary((torch.ones((1, 1), dtype=torch.float32, device=self.device),))
        self.generation, self.consumed = 0, 0
        self.sdk_forward = None

    def _literal_replay(self, nodes, values):
        shape = (self.rows, self.width)
        for node in nodes:
            if node is self.power_node:
                source = values[node.args[0][1]]
                if source.shape != shape or source.dtype != torch.float32:
                    raise ValueError('matrix tensor-power adjoint changed its saved FP32 ABI')
                value = torch.ops.aten.pow.Tensor_Tensor(source, self.tensor_one)
            else:
                args = tuple(_decode(v, values, shape) for v in node.args)
                if node.operator in ('aten.mean.dim', 'aten.sum.dim_IntList'):
                    args = (args[0], (-1,), *args[2:])
                value = _OPS[node.operator](*args,
                    **{key: _decode(v, values, shape) for key, v in node.kwargs})
            if value.dtype != node.dtype or value.device != self.device:
                raise ValueError('matrix RMS changed the recorded dtype or device')
            values[node.output] = value

    def _sdk(self, source):
        if self.device.type == 'cpu':
            # HOST structural diagnostics only; never an elected TT byte oracle.
            return F.rms_norm(source, (self.width,), self.raw_gamma, self.caller.epsilon)
        from .segmented_resident_engine import building_symbolic_streamed_graph

        if building_symbolic_streamed_graph():
            # Emit the exact SDK primal as its own region. The original compiled
            # call is already a completion boundary before literal statistics.
            output = _SDKRMS(self.caller.epsilon)(source, self.raw_gamma)
            output, = self._boundary((output,))
            return output
        if self.sdk_forward is None:
            self.sdk_forward = torch.compile(_SDKRMS(self.caller.epsilon), backend='tt', options=FRONTEND)
        return self.sdk_forward(source, self.raw_gamma)

    @torch.no_grad()
    def forward(self, source):
        self._check(source)
        if self.profile.phase not in ('reported', 'joint'):
            raise RuntimeError('matrix RMS needs its explicit reported or joint phase')
        values = {0: source, 1: self.raw_gamma}
        self._literal_replay(self.caller.forward_nodes, values)
        literal = self.final and self.profile.phase == 'joint'
        output = values[self.caller.output_index] if literal else self._sdk(source)
        # Retire ONLY the consumed primal and required adjoint roots. An unused
        # literal normalized output must not become an extra observation root.
        roots = tuple({id(v): v for v in (output, *(values[i] for i in self.saved_indices))}.values())
        leaves = self._boundary(roots)
        mapping = dict(zip(map(id, roots), leaves, strict=True))
        saved = DenseLiteralNormCheckpoint(tuple((i, mapping[id(values[i])]) for i in self.saved_indices),
            self.caller.sha256, (self.rows, self.width))
        self.generation += 1
        self.profile.record('norm_forward', prefix=self.prefix, final=self.final,
            phase=self.profile.phase, primal='literal_matrix' if literal else 'SDK_RMS_matrix')
        return mapping[id(output)], MatrixRMSCheckpoint(saved, self, self.generation)

    @torch.no_grad()
    def backward(self, saved, gradient):
        if (not isinstance(saved, MatrixRMSCheckpoint) or saved.owner is not self
                or saved.generation != self.generation or saved.generation <= self.consumed):
            raise RuntimeError('matrix RMS needs its same-owner unconsumed forward generation')
        self._check(gradient)
        if (saved.original.caller_sha256 != self.caller.sha256
                or saved.original.physical_shape != (self.rows, self.width)
                or tuple(i for i, _ in saved.original.bindings) != self.saved_indices):
            raise ValueError('matrix RMS checkpoint caller/geometry/indices changed')
        values = {**dict(saved.original.bindings), 2: gradient}
        self._literal_replay(self.caller.backward_nodes, values)
        result, = self._boundary((values[self.caller.gradient_index],))
        self.consumed = saved.generation
        self.profile.record('norm_backward', prefix=self.prefix, final=self.final,
            matrix_tensor_power=True, two_BF16_branches=True)
        return result

    def boundary_tensors(self):
        return (*super().boundary_tensors(), self.tensor_one)

    def rebind_leaves(self, mapping):
        super().rebind_leaves(mapping)
        self.tensor_one = mapping[id(self.tensor_one)]

    def provenance(self):
        return dict(super().provenance(), contract=CONTRACT, final=self.final,
            forward_root='2D consumed primal plus actual saved statistics',
            backward_root='2D tensor-power and two separately rounded BF16 branches',
            no_raw_FP32_final_handoff=True, numerical_accepted=False)



class _FinalMatrixNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, owner):
        ctx.shape,ctx.owner = hidden.shape,owner
        value,ctx.saved = owner.forward(hidden.reshape(owner.rows,owner.width))
        return value.reshape_as(hidden)

    @staticmethod
    def backward(ctx, gradient):
        value = ctx.owner.backward(ctx.saved,gradient.reshape(ctx.owner.rows,ctx.owner.width))
        ctx.saved = None
        return value.reshape(ctx.shape),None



