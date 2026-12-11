"""Explicit compiled-forward autodiff DAG candidate, NOT an eager custom oracle.

Tiny CPU differentiation discovers operator/order metadata only. Actual forward,
rematerialization and gradients execute on TT; no evolving host arithmetic.
"""
from dataclasses import dataclass,replace
import hashlib
import json
import torch
from tt_finetune.runtime.dense_activation_expression import (
    DenseActivationExpression,DenseActivationExpressionCheckpoint,_Record,_references,_OPERATORS)
from tt_finetune.runtime.dense_compiled_activation_expression import DenseCompiledActivationExpression

CONTRACT='explicit_original_TT_compiled_forward_autodiff_unary_v1'


def observed_forward_autodiff(expression):
    plans=[]
    for rows,cols in ((2,32),(3,64)):
        x=torch.linspace(-4.25,4.25,rows*cols).reshape(1,rows,cols).bfloat16().requires_grad_()
        g=torch.linspace(.875,-1.125,x.numel()).reshape_as(x).bfloat16()
        record=_Record(x,g)
        with torch.random.fork_rng(devices=[]),torch.enable_grad(),record:
            bindings={0:x}
            def decode(pair):
                kind,value=pair
                return bindings[value] if kind=='tensor' else value
            for node in expression.forward_nodes:
                value=_OPERATORS[node.operator](*(decode(v) for v in node.args),
                    **{k:decode(v) for k,v in node.kwargs})
                bindings[node.index]=value
            y=bindings[expression.forward_output]
            end=len(record.nodes);fw=record.tags[id(y)]
            dx,=torch.autograd.grad(y,x,g);bw=record.tags[id(dx)]
        forward,backward=tuple(record.nodes[:end]),tuple(record.nodes[end:])
        saved=tuple(sorted({i for node in backward for i in _references(node) if i<end+2 and i!=1}))
        plan=DenseActivationExpression(forward,backward,fw,bw,saved,'')
        digest=hashlib.sha256(json.dumps(plan.provenance(),sort_keys=True).encode()).hexdigest()
        plans.append(replace(plan,sha256=digest))
    if plans[0]!=plans[1]:raise ValueError('forward autodiff operator metadata depends on probe geometry')
    return plans[0]


@dataclass(frozen=True)
class DenseCompiledForwardAutodiffExpression(DenseCompiledActivationExpression):
    forward_autodiff_tape_sha256:str=''

    def provenance(self):
        value=super().provenance()
        value.update(contract=CONTRACT,forward_autodiff_tape_sha256=self.forward_autodiff_tape_sha256,
            backward_contract='compiled_forward_autodiff_NOT_eager_custom_backward',
            checkpoint_storage='source_only_forward_DAG_rematerialized_in_backward',
            no_CPU_training_byte_oracle=True)
        return value

    @torch.no_grad()
    def backward(self,checkpoint,gradient):
        if (not isinstance(checkpoint,DenseActivationExpressionCheckpoint) or checkpoint.plan_sha256!=self.sha256
                or gradient.shape!=checkpoint.source.shape or gradient.dtype!=checkpoint.source.dtype
                or gradient.device!=checkpoint.source.device):
            raise ValueError('compiled forward-autodiff needs its actual same-source BF16 checkpoint')
        result,_=self._execute((*self.forward_nodes,*self.backward_nodes),
            {0:checkpoint.source,1:gradient},output=self.backward_output,keep=(),destinations=checkpoint.destinations)
        return result


def compiled_forward_autodiff_expression(expression):
    tape=observed_forward_autodiff(expression)
    value=DenseCompiledForwardAutodiffExpression(**dict(vars(tape),saved_indices=(0,)),
        source_expression_sha256=expression.sha256,forward_autodiff_tape_sha256=tape.sha256)
    return replace(value,sha256=hashlib.sha256((CONTRACT+':'+expression.sha256+':'+tape.sha256).encode()).hexdigest())

