"""Explicit Original-TT compound primitives for the four-norm execution profile.

These are NOT replacements for observed CPU semantics or historical staged
GELU/Qwen owners. Keep BF16 constants, operation order, 3D arithmetic phases
and both forward/adjoint outputs from the qualified external composition.
"""
import math
import torch
import torch.nn.functional as F

FRONTEND = dict(tt_legacy_compile=True, tt_use_aot_autograd=False,
                tt_enable_torch_fx_fusion_pass=False)


def require_fused_tanh(expression):
    if len(expression.forward_nodes) != 1 or len(expression.backward_nodes) != 1:
        raise ValueError('compiled fused GELU needs one actual unary and adjoint')
    fw, bw = expression.forward_nodes[0], expression.backward_nodes[0]
    if (fw.operator != 'aten.gelu.default' or bw.operator != 'aten.gelu_backward.default'
            or fw.dtype != torch.bfloat16 or bw.dtype != torch.bfloat16
            or dict(fw.kwargs).get('approximate') != ('literal', 'tanh')
            or dict(bw.kwargs).get('approximate') != ('literal', 'tanh')):
        raise ValueError('compiled profile requires actual fused BF16 tanh GELU')


def classify_expression(expression):
    from .dense_activation_expression import observe_dense_activation_expression
    from .dense_softcap_attention import _ScoreSteps
    try:
        require_fused_tanh(expression)
        return 'fused_gelu_tanh', None
    except ValueError:
        pass
    nodes = [n for n in expression.forward_nodes if n.operator not in ('aten.detach.default', 'aten.clone.default')]
    if (len(nodes) != 3 or tuple(n.operator for n in nodes) != ('aten.div.Tensor', 'aten.tanh.default', 'aten.mul.Tensor')
            or any(n.dtype != torch.bfloat16 for n in nodes)
            or len(nodes[0].args) != 2 or nodes[0].args[1][0] != 'literal'):
        return None
    cap = nodes[0].args[1][1]
    if type(cap) not in (int, float) or cap <= 0 or nodes[-1].args[-1] != ('literal', cap):
        return None
    steps = (('div', cap, torch.bfloat16), ('tanh', None, torch.bfloat16), ('mul', cap, torch.bfloat16))
    return ('actual_output_softcap', steps) if expression == observe_dense_activation_expression(_ScoreSteps(steps)) else None


class FusedForward(torch.nn.Module):
    def forward(self, source):
        return F.gelu(source.reshape(1, *source.shape), approximate='tanh').reshape_as(source)


class FusedAdjoint(torch.nn.Module):
    def __init__(self, expression):
        super().__init__()
        require_fused_tanh(expression)
        for name, value in (('bf16_one', 1.), ('bf16_half', .5), ('cubic', .044715),
                            ('scale', math.sqrt(2. / math.pi)), ('cubic_derivative', 3 * .044715)):
            self.register_buffer(name, torch.tensor(value, dtype=torch.bfloat16).reshape(1, 1, 1))

    def forward(self, source, gradient):
        shape = source.shape
        x, dy = source.reshape(1, *shape), gradient.reshape(1, *shape)
        tangent = torch.tanh((x + torch.pow(x, 3.) * self.cubic) * self.scale)
        direct = (tangent + self.bf16_one) * self.bf16_half
        half = x * self.bf16_half
        correction = half * (self.bf16_one - tangent * tangent)
        inner = (torch.pow(x, 2.) * self.cubic_derivative + self.bf16_one) * self.scale
        correction = correction * inner
        derivative = dy * (direct + correction)
        output = F.gelu(x, approximate='tanh')
        if derivative.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
            raise ValueError('compiled fused GELU lost a BF16 boundary')
        return output.reshape(shape), derivative.reshape(shape)


class SoftcapAdjoint(torch.nn.Module):
    def __init__(self, expression):
        super().__init__()
        from .dense_activation_expression import DenseActivationExpression
        if not isinstance(expression, DenseActivationExpression):
            raise ValueError('compiled adjoint requires an actual observed expression')
        matches = [n for n in expression.backward_nodes if n.operator == 'aten.tanh_backward.default']
        if len(matches) != 1 or matches[0].dtype != torch.bfloat16:
            raise ValueError('compiled softcap needs one observed BF16 tanh adjoint')
        self.expression = expression

    def forward(self, source, gradient):
        from .dense_activation_expression import _OPERATORS
        bindings = {0: source, 1: gradient}
        def decode(pair):
            kind, value = pair
            return bindings[value] if kind == 'tensor' else value
        for node in (*self.expression.forward_nodes, *self.expression.backward_nodes):
            args = tuple(decode(pair) for pair in node.args)
            kwargs = {key: decode(pair) for key, pair in node.kwargs}
            if node.operator == 'aten.tanh_backward.default':
                upstream, output = args
                result = upstream * (1 - output.pow(2))
            else:
                result = _OPERATORS[node.operator](*args, **kwargs)
            if result.dtype != node.dtype:
                raise ValueError('compiled literal adjoint changed observed dtype')
            bindings[node.index] = result
        return bindings[self.expression.forward_output], bindings[self.expression.backward_output]


class LiteralProduct(torch.nn.Module):
    def forward(self, left, right):
        return (left.reshape(1, *left.shape) * right.reshape(1, *right.shape)).reshape_as(left)


class LiteralPosition(torch.nn.Module):
    def __init__(self, plan, *, adjoint=False):
        super().__init__()
        self.heads, self.tokens, self.dimension = plan.heads, plan.tokens, plan.dimension
        self.adjoint = adjoint

    def forward(self, value, cosine, sine):
        value = value.reshape(1, self.heads, self.tokens, self.dimension)
        cosine = cosine[:self.tokens].reshape(1, 1, self.tokens, self.dimension)
        sine = sine[:self.tokens].reshape(1, 1, self.tokens, self.dimension)
        if self.adjoint:
            from .dense_bf16_split_position_observation import bf16_split_helper_adjoint
            result = bf16_split_helper_adjoint(value, cosine, sine)
        else:
            half = self.dimension // 2
            rotated = torch.cat((-value[..., half:], value[..., :half]), dim=-1)
            result = value * cosine + rotated * sine
        return result.reshape(self.heads * self.tokens, self.dimension)
