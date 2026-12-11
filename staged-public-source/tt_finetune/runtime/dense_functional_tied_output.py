"""Actual absent-module, tied F.linear head and shifted BF16 CE observation.

No fake Linear/getter. Execute only the real OUTER callable on independent
decoder/logit leaves; the real frozen embedding parameter identifies the head.
Projection/norm numerics and native model qualification remain separate.
"""
from dataclasses import dataclass
import hashlib
import inspect

import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode

from .dense_attention_return_observation import _Readonly
from .dense_input_edges import _isolated_modules
from .dense_softcap_causal_edges import _Decoder


@dataclass(frozen=True)
class DenseFunctionalTiedOutputContract:
    hidden_features: int
    vocabulary_size: int
    physical_tokens: int
    embedding_path: str
    caller_sha256: str
    ignored_index: int = -100
    batch_size: int = 1

    def __post_init__(self):
        if (type(self.physical_tokens) is not int or self.physical_tokens < 2
                or type(self.batch_size) is not int or self.batch_size <= 0
                or self.hidden_features <= 0 or self.vocabulary_size <= 0
                or not self.embedding_path or len(self.caller_sha256) != 64
                or self.ignored_index != -100):
            raise ValueError('functional tied output requires actual complete physical head/shifted CE authority')

    def provenance(self):
        result = dict(contract='actual_absent_module_tied_f_linear_bf16_shifted_ce_v1',
            hidden_features=self.hidden_features,vocabulary_size=self.vocabulary_size,
            actual_physical_sequence_length=self.physical_tokens,embedding_path=self.embedding_path,
            caller_sha256=self.caller_sha256,head_module_actually_absent=True,
            actual_frozen_embedding_identity_consumed=True,logits_dtype='torch.bfloat16',
            loss_contract='public_logits',ignored_index=self.ignored_index,
            outer_head_shift_and_cpu_logit_adjoint_observed=True,decoder_projection_numerics_observed=False,
            native_numerical_accepted=False,full_model_accepted=False,lifecycle_accepted=False)
        if self.batch_size != 1:
            result['actual_physical_batch_size'] = self.batch_size
        return result


class _OutputFlow(TorchDispatchMode):
    def __init__(self, hidden, logits):
        super().__init__()
        self.tags,self.retained = {id(hidden): 'hidden'},[hidden]
        self.logits = logits

    def tag(self,value,kind):
        self.tags[id(value)] = kind
        self.retained.append(value)
        return value

    def __torch_dispatch__(self,op,types,args=(),kwargs=None):
        kwargs = kwargs or {}
        tagged = [value for value in args if isinstance(value,torch.Tensor) and id(value) in self.tags]
        if not tagged:
            return op(*args,**kwargs)
        if len(tagged)!=1 or args[0] is not tagged[0]:
            raise ValueError('functional output consumes unowned multiple lineages')
        source,kind = tagged[0],self.tags[id(tagged[0])]
        name = str(op)
        if name in ('aten.alias.default','aten.detach.default') and len(args)==1 and not kwargs:
            return self.tag(op(*args),kind)
        if name == 'aten.clone.default' and len(args)==1 and (
                not kwargs or kwargs=={'memory_format':torch.contiguous_format}):
            return self.tag(op(*args,**kwargs),kind)
        if name == 'aten.slice.Tensor' and not kwargs and kind in ('head','shifted'):
            axis,start,stop = args[1:4]
            step = args[4] if len(args)==5 else 1
            axis %= source.ndim
            if step != 1 or start != 0:
                raise ValueError('functional output slice has unowned token/word order')
            length = source.shape[axis]
            normalized_stop = stop if stop>=0 else length+stop
            if normalized_stop >= length:
                target = kind
            elif kind=='head' and axis==1 and normalized_stop==length-1:
                target = 'shifted'
            else:
                raise ValueError('functional output crop changes the actual full head or causal shift')
            return self.tag(op(*args),target)
        if name in ('aten.view.default','aten.reshape.default','aten._unsafe_view.default') and not kwargs:
            if kind=='shifted' and tuple(args[1])==(-1,self.logits.shape[-1]):
                return self.tag(op(*args),'loss_logits')
        raise ValueError('unrepresented functional output operation: '+name)


class _OuterTerminals(TorchFunctionMode):
    def __init__(self,flow,hidden,logits,weight,loss):
        super().__init__()
        self.flow,self.hidden,self.logits,self.weight,self.loss=flow,hidden,logits,weight,loss
        self.head_calls,self.loss_calls=0,[]

    def __torch_function__(self,op,types,args=(),kwargs=None):
        kwargs=kwargs or {}
        if op is F.linear:
            source=kwargs.get('input',args[0] if args else None)
            weight=kwargs.get('weight',args[1] if len(args)>1 else None)
            bias=kwargs.get('bias',args[2] if len(args)>2 else None)
            if (set(kwargs)-{'input','weight','bias'} or len(args)>3 or self.head_calls
                    or source is not self.hidden or weight is not self.weight or bias is not None):
                raise ValueError('actual functional head must consume unchanged decoder and actual tied frozen weight')
            self.head_calls+=1
            return self.flow.tag(self.logits,'head')
        if op is F.cross_entropy:
            source=kwargs.get('input',args[0] if args else None)
            target=kwargs.get('target',args[1] if len(args)>1 else None)
            # Positional legacy CE options are intentionally unrepresented.
            if (len(args)>2 or set(kwargs)-{'input','target','weight','size_average','ignore_index','reduce','reduction','label_smoothing'}
                    or self.loss_calls or self.loss is None or self.flow.tags.get(id(source))!='loss_logits'
                    or kwargs.get('weight') is not None or kwargs.get('size_average') is not None
                    or kwargs.get('reduce') is not None or kwargs.get('ignore_index',-100)!=-100
                    or kwargs.get('reduction','mean')!='mean' or kwargs.get('label_smoothing',0.)!=0.):
                raise ValueError('actual functional output requires its ordinary shifted BF16 mean CE')
            self.loss_calls.append((source,target))
            # Actual terminal arithmetic/adjoint is evaluated AFTER read-only
            # structural observation. It retains the REAL shift/view lineage.
            return self.loss
        return op(*args,**kwargs)


def observe_functional_tied_output(model,canonical,*,tokens,batch_size=1):
    base=model.get_base_model() if hasattr(model,'get_base_model') else model
    mapping=canonical.mapping
    prefix=getattr(base,'base_model_prefix',None)
    decoder=getattr(base,prefix,None) if isinstance(prefix,str) and prefix else None
    embedding=base.get_input_embeddings()
    function=inspect.unwrap(getattr(base.forward,'__func__',base.forward))
    checksum=hashlib.sha256(inspect.getsource(function).encode()).hexdigest()
    weight=getattr(embedding,'weight',None)
    if (base.get_output_embeddings() is not None or not isinstance(decoder,nn.Module) or decoder is base
            or not isinstance(embedding,nn.Embedding) or weight.requires_grad or weight.dtype!=torch.bfloat16
            or weight.device.type not in ('cpu','meta') or mapping.embedding_path!=mapping.lm_head_path
            or checksum!=mapping.functional_tied_head_source_sha256
            or weight.shape!=(canonical.architecture.vocabulary_size,canonical.architecture.hidden_size)
            or type(tokens) is not int or tokens<2 or canonical.global_projections
            or type(batch_size) is not int or batch_size <= 0):
        raise ValueError('functional tied output requires its actual absent head/source/mapped embedding geometry')
    for rows in sorted(set((2,3,tokens))):
        hidden=torch.linspace(-4,3,batch_size*rows*weight.shape[1]).reshape(batch_size,rows,-1).bfloat16().requires_grad_()
        logits=torch.linspace(-7,5,batch_size*rows*weight.shape[0]).reshape(batch_size,rows,-1).bfloat16().requires_grad_()
        with torch.no_grad():
            logits.reshape(-1)[0]=-0.
        labels=torch.arange(batch_size*rows).reshape(batch_size,rows)%weight.shape[0]
        if rows>2:
            labels[:,1]=-100
        for with_labels in (False,True):
            view=_isolated_modules(base)
            view.train()
            stub=_Decoder(hidden)
            # Preserve real children ONLY for the outer embedding-weight read;
            # no decoder module is executed and no fake head is installed.
            stub._modules=dict(view._modules[prefix]._modules)
            view._modules[prefix]=stub
            flow=_OutputFlow(hidden,logits)
            terminal=_OuterTerminals(flow,hidden,logits,weight,
                torch.zeros((),dtype=torch.bfloat16) if with_labels else None)
            ids=torch.arange(batch_size*rows).reshape(batch_size,rows)%weight.shape[0]
            with torch.random.fork_rng(devices=[]),torch.enable_grad(),_Readonly(view),flow,terminal:
                output=view(input_ids=ids,labels=labels if with_labels else None,use_cache=False,return_dict=True)
            result=getattr(output,'logits',None)
            bits=lambda value:value.detach().contiguous().reshape(-1).view(torch.uint8)
            if (stub.calls!=1 or terminal.head_calls!=1 or flow.tags.get(id(result))!='head'
                    or result.shape!=logits.shape or not torch.equal(bits(result),bits(logits))):
                raise ValueError('actual functional outer caller changes/truncates complete BF16 head words')
            gradient=torch.linspace(1.125,-.875,logits.numel()).reshape_as(logits).bfloat16()
            actual,=torch.autograd.grad(result,logits,gradient,retain_graph=True)
            if not torch.equal(bits(actual),bits(gradient)):
                raise ValueError('actual functional output has a detached/nonidentity head adjoint')
            if not with_labels:
                if terminal.loss_calls or getattr(output,'loss',None) is not None:
                    raise ValueError('functional outer caller invents an unlabeled loss')
                continue
            if len(terminal.loss_calls)!=1 or getattr(output,'loss',None) is not terminal.loss:
                raise ValueError('actual functional outer caller must return its one unaltered CE terminal')
            actual_logits,actual_labels=terminal.loss_calls[0]
            expected_logits=logits[...,:-1,:].contiguous().reshape(-1,weight.shape[0])
            expected_labels=labels[...,1:].contiguous().reshape(-1)
            if (actual_logits.dtype!=torch.bfloat16 or actual_labels.dtype!=torch.long
                    or actual_labels.device.type!='cpu' or actual_logits.shape!=expected_logits.shape
                    or actual_labels.shape!=expected_labels.shape
                    or not torch.equal(bits(actual_logits),bits(expected_logits))
                    or not torch.equal(actual_labels,expected_labels)):
                raise ValueError('actual functional CE does not consume exact shifted logits/labels')
            with torch.enable_grad():
                loss=F.cross_entropy(actual_logits,actual_labels)
                expected_loss=F.cross_entropy(expected_logits,expected_labels)
                actual_dx,=torch.autograd.grad(loss,logits,retain_graph=True)
                expected_dx,=torch.autograd.grad(expected_loss,logits)
            if not torch.equal(bits(loss),bits(expected_loss)) or not torch.equal(bits(actual_dx),bits(expected_dx)):
                raise ValueError('actual functional CE shift/input adjoint differs from the public-logits contract')
    return DenseFunctionalTiedOutputContract(weight.shape[1],weight.shape[0],tokens,mapping.embedding_path,checksum,
                                            batch_size=batch_size)
