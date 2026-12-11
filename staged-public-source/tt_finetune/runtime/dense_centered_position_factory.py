"""Per-selection immutable interleaved sources, shared BEFORE decoder uploads."""
from .physical_memory_policy import allocator_driven_public_training,estimated_memory_rejected
import json
import torch

from .dense_centered_frozen_position import FrozenCenteredPosition,_sha


class CenteredFrozenPositionFactory:
    def __init__(self,selection,*,device,attention_buckets):
        from .dense_centered_compiled_replay import CenteredReplaySelection
        from .dense_centered_replay_memory import SHARED_INPUT_CONTRACT
        from .execution_planner import HardwareCapabilities
        from .public_bf16_nll_centered_memory import require_selected_centered_budget
        if not isinstance(selection,CenteredReplaySelection):
            raise ValueError('shared centered positions require their actual selected authority')
        self.selection=selection;self.device=torch.device(device)
        self.canonical=selection.canonical;self.frozen=selection.frozen_position
        if (self.device.type not in ('cpu','xla') or not isinstance(self.frozen,FrozenCenteredPosition)
                or selection.physical_memory is None
                or type(selection.budget_bytes) is not int
                or selection.budget_bytes<=0
                or set(attention_buckets)!=set(selection.sequence_buckets)):
            raise ValueError('shared centered positions require unchanged-budget compact admission/frozen sources')
        if selection.public_loss_policy is None:
            if (selection.physical_memory.get('contract')!=SHARED_INPUT_CONTRACT
                    or estimated_memory_rejected(selection.budget_bytes,HardwareCapabilities().dram_bytes)):
                raise ValueError('shared centered positions require unchanged-budget compact admission/frozen sources')
        else:
            # This explicit resource contract uses the existing public guard,
            # not the legacy default. Validate its complete selected authority;
            # accepting the policy name alone would bypass actual admission.
            require_selected_centered_budget(selection.physical_memory,selection)
        self.buckets={s:dict(rows) for s,rows in attention_buckets.items()}
        for s in selection.sequence_buckets:
            selection.validate(self.canonical,s)
            if set(self.buckets[s])!=set(range(len(self.canonical.layers))):
                raise ValueError('shared centered positions require every actual layer observation')
        self.identity=json.dumps(self.frozen.checkpoint_identity(),sort_keys=True)
        self.pool={}

    def validate_layer(self,canonical,index,bucket,device):
        from .dense_centered_parallel_layer import DenseCausalBucketContract
        if (canonical is not self.canonical or torch.device(device)!=self.device
                or not isinstance(bucket,DenseCausalBucketContract)
                or self.buckets.get(bucket.tokens,{}).get(index) is not bucket
                or self.selection.frozen_position is not self.frozen
                or json.dumps(self.frozen.checkpoint_identity(),sort_keys=True)!=self.identity):
            raise ValueError('shared centered positions lost actual layer/bucket/frozen authority')
        self.selection.validate(canonical,bucket.tokens)
        if bucket.batch_size!=self.selection.batch_size:
            raise ValueError('shared centered positions changed actual batch authority')
        d=canonical.architecture.for_layer(index)
        self.frozen.validate(tokens=bucket.tokens,dimension=d.head_dimension)
        if (self.selection.batch_size!=1
                and self.frozen.identity.get('actual_training_batch_size')!=self.selection.batch_size):
            raise ValueError('shared centered positions changed frozen training batch authority')
        if bucket.position is not None and (bucket.table_dtype!=torch.bfloat16
                or tuple(bucket.table_sha256)!=tuple(self.frozen.identity['actual_BF16_table_sha256'])):
            raise ValueError('shared centered positions changed actual source table words')

    def build(self,*,canonical,index,bucket,role,**kwargs):
        from .dense_promoted_interleaved_position import DensePromotedInterleavedRowPosition
        self.validate_layer(canonical,index,bucket,kwargs['device'])
        d=canonical.architecture.for_layer(index)
        heads={'q':d.attention_heads,'k':d.kv_heads}.get(role)
        if (heads is None or bucket.position is None or kwargs['heads']!=heads
                or kwargs['tokens']!=bucket.tokens or kwargs['dimension']!=d.head_dimension
                or kwargs.get('batch_size',1)!=self.selection.batch_size
                or kwargs['contract']!=bucket.position
                or tuple(_sha(kwargs[n]) for n in ('cosine','sine'))!=tuple(bucket.table_sha256)):
            raise ValueError('shared centered positions changed actual rotary role/geometry/helper')
        key=(heads,bucket.tokens,d.head_dimension,repr(bucket.position.provenance()),self.selection.batch_size)
        previous=self.pool.get(key)
        owner=DensePromotedInterleavedRowPosition(**kwargs,compiled_frozen_position=self.frozen,
            shared_frozen_from=previous)
        if previous is None:self.pool[key]=owner
        return owner

    def provenance(self):
        return dict(contract='actual_centered_immutable_five_source_construction_pool_v1',
            frozen_identity=json.loads(self.identity),immutable_groups=[dict(heads=k[0],tokens=k[1],dimension=k[2],
                shapes=[list(t.shape) for t in owner.tensors]) for k,owner in self.pool.items()],
            mutable_destinations_shared=False,NoPE_tables_injected=False,
            numerical_accepted=False,physical_peak='UNKNOWN')
