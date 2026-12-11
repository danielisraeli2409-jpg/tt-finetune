"""Original HF logging-only diagnostic at an isolated abstract metadata boundary.

Never supplies tensor/scalar values, changes masks/configs or suppresses a
numerical source branch. Only the exact upstream padding-warning method on the
throwaway model view is handled; real tensors/custom overrides remain untouched.
"""
from contextlib import contextmanager
from types import MethodType
import hashlib,inspect
import torch


@contextmanager
def abstract_padding_diagnostics(view):
    from transformers.modeling_utils import PreTrainedModel
    from torch._subclasses.fake_tensor import FakeTensor
    original=PreTrainedModel.warn_if_padding_and_no_attention_mask
    source_sha256=hashlib.sha256(inspect.getsource(original).encode()).hexdigest()
    restored=[];observed=[]
    for path,module in view.named_modules():
        method=getattr(module,'warn_if_padding_and_no_attention_mask',None)
        if getattr(method,'__func__',None)is not original:continue
        had_local='warn_if_padding_and_no_attention_mask'in module.__dict__
        old_local=module.__dict__.get('warn_if_padding_and_no_attention_mask')
        def diagnostic(self,input_ids,attention_mask,*,callsite=path):
            abstract=(isinstance(input_ids,torch.Tensor)and
                (input_ids.device.type=='meta'or isinstance(input_ids,FakeTensor)))
            if (abstract and attention_mask is None and self.config.pad_token_id is not None):
                observed.append(dict(callsite=callsite,
                    method='transformers.PreTrainedModel.warn_if_padding_and_no_attention_mask',
                    source_method_sha256=source_sha256,purpose='WARNING_ONLY_NO_NUMERICAL_OR_MASK_RESULT',
                    tensor_values_or_boolean_decisions_fabricated=False))
                return None
            return original(self,input_ids,attention_mask)
        module.warn_if_padding_and_no_attention_mask=MethodType(diagnostic,module)
        restored.append((module,had_local,old_local))
    try:yield observed
    finally:
        for module,had_local,old_local in reversed(restored):
            if had_local:module.warn_if_padding_and_no_attention_mask=old_local
            else:delattr(module,'warn_if_padding_and_no_attention_mask')
