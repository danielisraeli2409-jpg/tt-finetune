"""Explicit recorded BF16 TT DAG candidate; default CPU-word owner unchanged.

No model callable, name dispatch, device autograd, CPU evolving arithmetic or
reference modification. Preserve the actual custom adjoint, scalar literals,
operation order and B1/T/I geometry under the TT compiler's own boundaries.
"""
from dataclasses import dataclass,replace
import hashlib
import torch
from tt_finetune.runtime.dense_activation_expression import DenseActivationExpression,_OPERATORS

CONTRACT='explicit_original_TT_literal_BF16_unary_DAG_and_recorded_adjoint_v1'
ALLOWED={'aten.mul.Tensor','aten.mul.Scalar','aten.add.Tensor','aten.sub.Tensor',
    'aten.rsub.Scalar','aten.div.Tensor','aten.neg.default','aten.pow.Tensor_Scalar',
    'aten.tanh.default','aten.tanh_backward.default','aten.exp.default','aten.erf.default',
    'aten.detach.default','aten.clone.default'}


def represents_compiled_expression(expression):
    return (type(expression) is DenseActivationExpression and bool(expression.forward_nodes)
        and bool(expression.backward_nodes) and all(n.dtype==torch.bfloat16 and n.operator in ALLOWED
            for n in (*expression.forward_nodes,*expression.backward_nodes)))


@dataclass(frozen=True)
class DenseCompiledActivationExpression(DenseActivationExpression):
    source_expression_sha256:str=''

    def provenance(self):
        value=super().provenance()
        value.update(contract=CONTRACT,source_expression_sha256=self.source_expression_sha256,
            native_product_zero_sign_owner=None,native_operand_widen_owner=None,
            scalar_and_intermediate_owner='literal_original_TT_BF16_not_CPU_opmath',
            actual_caller_geometry='B1_T_I',default_CPU_word_owner_unchanged=True,
            scope='explicit experimental Original-TT unary contract; model/lifecycle qualification separate')
        return value

    def _execute(self,nodes,bindings,*,output,keep,destinations=None):
        shape=bindings[0].shape
        if len(shape)!=2 or any(v.dtype!=torch.bfloat16 or v.shape!=shape for v in bindings.values()):
            raise ValueError('literal TT expression needs unchanged BF16 matrix bindings')
        values={i:v.reshape(1,*shape) for i,v in bindings.items()}
        def decode(pair):
            kind,value=pair
            return values[value] if kind=='tensor' else value
        for node in nodes:
            if node.dtype!=torch.bfloat16 or node.operator not in ALLOWED:
                raise ValueError('literal TT expression cannot change its observed primitive contract')
            args=tuple(decode(v) for v in node.args)
            kwargs={k:decode(v) for k,v in node.kwargs}
            result=_OPERATORS[node.operator](*args,**kwargs)
            if result.dtype!=node.dtype or result.shape!=(1,*shape):
                raise ValueError('literal TT expression changed observed dtype/caller geometry')
            values[node.index]=result
        indices=tuple(sorted(set(keep)|{output}))
        result=tuple(values[i].reshape(shape) for i in indices)
        if bindings[0].device.type=='xla':
            from tt_finetune.runtime.segmented_resident_engine import _device_data_leaves
            result=_device_data_leaves(result,allow_materialized_aliases=True)
        retained=dict(zip(indices,result,strict=True))
        return retained[output],retained


def compiled_activation_expression(expression):
    if not represents_compiled_expression(expression):
        raise ValueError('explicit TT literal expression needs its complete observed BF16 primitive/adjoint DAG')
    value=DenseCompiledActivationExpression(**vars(expression),source_expression_sha256=expression.sha256)
    return replace(value,sha256=hashlib.sha256((CONTRACT+':'+expression.sha256).encode()).hexdigest())


def select_compiled_activation_expression(expression, *, requested_family, device):
    """Only explicit Original-TT source-only custom adjoints, never model names.

    Existing fused/rectifier/profile subclasses and ordinary saved-intermediate
    autodiff expressions retain their selected numerical owner. The complete
    actual forward AND custom backward DAG defines this distinct primitive.
    """
    if (requested_family != 'original_tt' or torch.device(device).type != 'xla'
            or not represents_compiled_expression(expression) or expression.saved_indices != (0,)):
        return expression
    # The Original TT frontend differentiates the observed forward graph.
    # Eager custom backward remains a distinct, explicitly callable contract.
    from .dense_compiled_forward_autodiff_expression import compiled_forward_autodiff_expression
    return compiled_forward_autodiff_expression(expression)
