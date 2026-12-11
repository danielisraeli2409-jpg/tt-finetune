"""Actual CPU batch/lookup preparation for explicit compiled-program ports.

No model instantiation, tokenizer, XLA client, device transfer, or position math.
The profile supplies the frozen lookup tensor key; no model-name dispatch.
"""
from pathlib import Path
import torch
from safetensors import safe_open
from tt_finetune.runtime.resident_training_ops import _normalize_resident_batch

ROLES=('token_lookup_rows','input_ids','attention_mask','labels')

class FrozenLookupProvider:
    def __init__(self,weights_path,lookup_key,batch_paths,*,batch_size,sequence_length,ignored_index):
        with safe_open(str(weights_path),framework='pt',device='cpu') as f:
            self.lookup=f.get_tensor(lookup_key).to(torch.bfloat16).contiguous()
        assert self.lookup.device.type=='cpu' and self.lookup.ndim==2
        self.batches=[torch.load(Path(p),map_location='cpu',weights_only=True) for p in batch_paths]
        assert all(list(b)==['input_ids','attention_mask','labels'] for b in self.batches)
        self.batch_size=batch_size;self.sequence_length=sequence_length;self.ignored_index=ignored_index
        self.keepalive=None
    def prepare(self,index):
        batch=self.batches[index]
        normalized,_=_normalize_resident_batch(batch,physical_batch=self.batch_size,
            physical_sequence=self.sequence_length,ignored_index=self.ignored_index)
        rows=torch.nn.functional.embedding(normalized['input_ids'],self.lookup).contiguous()
        values=[rows]+[normalized[k].contiguous() for k in ROLES[1:]]
        assert all(v.device.type=='cpu' and v.is_contiguous() for v in values)
        assert values[0].dtype==torch.bfloat16 and all(v.dtype==torch.int64 for v in values[1:])
        self.keepalive=values
        return values
