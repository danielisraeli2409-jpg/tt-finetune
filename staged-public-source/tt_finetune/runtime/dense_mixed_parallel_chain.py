"""Explicit BF16-first/FP32-later parallel stack, with one packed authority.

Reuses component-qualified owners. This is an opt-in numerical family, not
model-name routing or a claim of whole-model qualification. Frozen operands may
be shared between physical buckets; checkpoints and DPS destinations may not.
"""
import torch

from .dense_projection import (DenseDestinations, retire_attention_boundary_scratch,
                               retire_completed_layer_destinations)
from .dense_promoted_chain import PromotedLayerChain, ROLE
from .dense_promoted_lora_projection import PromotedLoRAProjection
from .dense_first_bf16_parallel_block import FirstBF16Projection, FirstBF16ParallelBlock, CONTRACT as FIRST_CONTRACT
from .dense_typed_parallel_block import DenseTypedParallelBlock, TYPED_PARALLEL_BLOCK_CONTRACT
from .dense_typed_parallel_math import (DenseTypedPartialSplitPosition, TYPED_PARTIAL_SPLIT_CONTRACT,
    FP32_TABLE_PARTIAL_SPLIT_CONTRACT)
from .dense_typed_logical_attention import TYPED_LOGICAL_ATTENTION_CONTRACT


class MixedParallelLayerChain(PromotedLayerChain):
    projection_roles = ('q','k','v','o','mlp_up','mlp_down')

    def __init__(self, packed, profile, *, device, boundary, namespace=0, shared_frozen_from=None):
        from .segmented_resident_engine import stream_initialized_input
        from tt_finetune.kernels.interleaved_matmul_contract import interleaved_matmul_k_phase
        from tt_finetune.kernels.tt_lang_native_lora_o_path import build_tt_lang_native_lora_o_path
        from tt_finetune.kernels.tt_lang_native_frozen_lora_backward import build_tt_lang_native_frozen_lora_backward
        if (torch.device(device).type!='xla' or packed.canonical is not profile.canonical
                or packed.abi_version!='dense_adapters_v1'):
            raise ValueError('mixed chain requires XLA and its actual canonical packed authority')
        if shared_frozen_from is not None and (type(shared_frozen_from) is not type(self)
                or shared_frozen_from.packed.canonical is not packed.canonical
                or shared_frozen_from.device!=torch.device(device)):
            raise ValueError('mixed buckets may share only their same canonical frozen owner')
        self.packed,self.profile,self.device=packed,profile,torch.device(device)
        self._boundary,self.owner_ids=boundary,set()
        self._pending=self._failed=False
        batch_size,tokens=packed.shape.batch_size,packed.shape.sequence_length
        # Linear adapter gradients reduce the original batch-major projection rows.
        # Attention keeps each sequence in its own batch plane.
        rows=batch_size*tokens
        self.hidden_shape=(batch_size,tokens,packed.shape.hidden_features)
        if batch_size!=profile.batch_size or tokens not in profile.sites_by_sequence:
            raise ValueError('mixed physical batch or sequence bucket was not observed')
        self.sites=tuple({r['role']:r['path'] for r in profile.sites_by_sequence[tokens] if r['layer']==i}
            for i in range(len(packed.canonical.layers)))
        from .dense_two_axis_typed_logical_attention import typed_attention_memory_inputs
        self.attention_memory_policy=profile.memory.get('selected_attention_memory_policy','legacy')
        attention_owner,self.additive,attention_memory=typed_attention_memory_inputs(
            profile.masks_by_sequence[tokens],tokens=tokens,device=device,boundary=boundary,batch_size=batch_size,
            policy=self.attention_memory_policy)
        if profile.memory.get('layerwise_parallel_attention_heads'):
            attention_memory['parallel_heads'] = True
        attention_batch={'batch_size': batch_size} if batch_size!=1 else {}
        from .promoted_activation_storage import SOURCE_REPLAY
        source_only_activation=profile.memory.get('selected_activation_storage')==SOURCE_REPLAY
        self.layers=[]
        self._destinations=[]
        self.released_layer_destination_buffers = 0
        for index,layer in enumerate(packed.canonical.layers):
            d=packed.canonical.architecture.for_layer(index)
            destinations=DenseDestinations(device,namespace=98300000+namespace*2**24+index)
            self._destinations.append(destinations)
            projections={}
            prior=None if shared_frozen_from is None else shared_frozen_from.layers[index]
            for role in self.projection_roles:
                p=layer.projection(role);name=ROLE.get(role,role)
                if index==0:
                    projection=FirstBF16Projection(p,tokens=rows,device=device,
                        destinations=destinations.scoped(role),boundary=boundary,
                        shared_frozen_from=None if prior is None else prior.projections[name])
                else:
                    if prior is None:
                        weight, bias = boundary((
                            stream_initialized_input(f'{p.path}.weight', p.weight_out_in.T, device),
                            stream_initialized_input(f'{p.path}.bias', p.bias, device)))
                    else:
                        weight, bias = prior.projections[name].weight, prior.projections[name].bias
                    inputs,outputs=weight.shape;rank=p.logical_rank
                    forward=build_tt_lang_native_lora_o_path(tokens=rows,hidden_features=inputs,
                        output_features=outputs,logical_rank=rank,scale=p.lora_scale,debug_stage='scaled',
                        memory_mode='all_dram',rank_k_tiles_per_phase=interleaved_matmul_k_phase(
                            rows=rows,reduction=inputs,columns=rank))
                    backward=build_tt_lang_native_frozen_lora_backward(tokens=rows,input_features=inputs,
                        output_features=outputs,physical_rank=(rank+31)//32*32,logical_rank=rank,
                        scale=p.lora_scale,include_base_gradient=False,private_memory='clone')
                    projection=PromotedLoRAProjection(weight,bias,tokens=rows,rank=rank,scale=p.lora_scale,
                        destinations=destinations.scoped(role),forward_lora=forward,backward_lora=backward,boundary=boundary)
                    self.owner_ids.update((forward._tt_lang_operation_entry.operation_id,backward._tt_lang_operation_entry.operation_id))
                projections[name]=projection
            if prior is None:
                source_norm = layer.input_norm
                norm = boundary((
                    stream_initialized_input(f'{source_norm.path}.weight', source_norm.weight, device),
                    stream_initialized_input(f'{source_norm.path}.bias', source_norm.bias, device)))
            else:
                norm = prior.weight, prior.bias
            raw_tables=profile.tables_by_sequence[tokens]
            if any(v.dtype!=torch.float32 for v in raw_tables):
                raise ValueError('mixed chain requires unrounded compiled FP32 rotary constants')
            tables=tuple(v.bfloat16() for v in raw_tables) if index==0 else raw_tables
            position=DenseTypedPartialSplitPosition(*tables,dimension=d.head_dimension,
                device=device,boundary=boundary,batch_size=batch_size,contract=(TYPED_PARTIAL_SPLIT_CONTRACT
                    if index==0 else FP32_TABLE_PARTIAL_SPLIT_CONTRACT))
            attention=attention_owner(tokens=tokens,heads=d.attention_heads,dimension=d.head_dimension,
                scale=profile.layer_observations[index]['attention']['score_scale'],device=device,
                destinations=destinations.scoped('attention'),boundary=boundary,**attention_memory,
                contract=TYPED_LOGICAL_ATTENTION_CONTRACT,**attention_batch)
            # Retain actual logical-matmul identities as they are selected.
            multiply=attention._matmul
            def tracked(lhs,rhs,*,role,transpose_a=False,transpose_b=False,_multiply=multiply):
                from tt_finetune.kernels.tt_lang_compiled_batched_matmul import build_compiled_batched_matmul
                op=build_compiled_batched_matmul(lhs_shape=tuple(lhs.shape),rhs_shape=tuple(rhs.shape),dtype=lhs.dtype,
                    transpose_a=transpose_a,transpose_b=transpose_b,allow_partial_tiles=True,
                    **({'allow_batch': True} if batch_size!=1 else {}))
                self.owner_ids.add(op._tt_lang_operation_entry.operation_id)
                return _multiply(lhs,rhs,role=role,transpose_a=transpose_a,transpose_b=transpose_b)
            attention._matmul=tracked
            owner=FirstBF16ParallelBlock if index==0 else DenseTypedParallelBlock
            block=owner(projections,*norm,epsilon=layer.input_norm.epsilon,position=position,
                attention=attention,boundary=boundary,
                contract=FIRST_CONTRACT if index==0 else TYPED_PARALLEL_BLOCK_CONTRACT,
                **({'activation_source_replay':True} if index!=0 and source_only_activation else {}))
            self.layers.append(block)
        self.layers=tuple(self.layers)

    def _collect_ids(self):
        for projection in self.layers[0].projections.values():self.owner_ids.update(projection.owner_ids)
        for block in self.layers:self.owner_ids.update(getattr(block.attention,'owner_ids',()))

    def typed_attention_memory_provenance(self):
        if getattr(self,'attention_memory_policy','legacy')=='legacy':return None
        return dict(policy=self.attention_memory_policy,device_full_mask_absent=self.additive is None,
            layers=[dict(layer=index,**block.attention.provenance()) for index,block in enumerate(self.layers)],
            completed_layer_cache_releases=self.released_layer_destination_buffers,
            physical_peak='UNKNOWN',whole_engine_memory_accepted=False)

    def _complete_layer(self, owner, block, values):
        if not self.profile.memory.get('layerwise_completed_layer_destinations'):
            return retire_attention_boundary_scratch((block.attention,), boundary=self._boundary, extra=values)
        leaves, released = retire_completed_layer_destinations(
            owner, block.attention, boundary=self._boundary, extra=values)
        self.released_layer_destination_buffers += released
        return leaves

    @torch.no_grad()
    def forward_hidden(self,hidden,current_parameters,masks,*,save_backward=True,execution_phase='component'):
        if self._failed or self._pending:raise RuntimeError('mixed chain requires healthy idle state')
        if (type(save_backward) is not bool or execution_phase not in ('component','reported','replay')
                or (execution_phase=='component' and not save_backward)
                or save_backward!=(execution_phase!='reported')):
            raise ValueError('mixed chain needs explicit reported-loss or backward-replay ownership; not inference')
        if (hidden.shape!=self.hidden_shape
                or hidden.dtype!=torch.bfloat16 or hidden.device!=self.device or hidden.requires_grad):
            raise ValueError('mixed chain needs its actual frozen BF16 initial hidden geometry')
        self._pending=save_backward
        try:
            if self.profile.memory.get('layerwise_optimizer_plane_views'):
                logical=self.packed.logical_optimizer_parameters(current_parameters)
            else:
                logical=self.packed.logical_state(current_parameters)
            for layer,block,slots,owner in zip(self.packed.canonical.layers,self.layers,self.sites,
                                              self._destinations,strict=True):
                for role in self.projection_roles:
                    p=layer.projection(role)
                    a,b=self._boundary((logical[p.a_parameter_name],logical[p.b_parameter_name]))
                    block.projections[ROLE.get(role,role)].refresh(a,b)
                hidden=block.forward(hidden,{role:masks[path] for role,path in slots.items()},
                    save_backward=save_backward,logical_attention=execution_phase=='replay')
                hidden,=self._complete_layer(owner,block,(hidden,))
            if not save_backward and any(block.pending is not None or block.attention.pending is not None
                    or any(p.pending is not None for p in block.projections.values()) for block in self.layers):
                raise RuntimeError('reported loss forward retained a backward checkpoint')
            self._collect_ids()
            return hidden
        except Exception:
            self._failed=True
            raise

    @torch.no_grad()
    def backward_raw(self,top):
        if self._failed or not self._pending:raise RuntimeError('mixed backward needs its healthy saved forward')
        try:
            gradient=top.reshape(self.hidden_shape)
            named={}
            for layer,block,owner in reversed(tuple(zip(self.packed.canonical.layers,self.layers,self._destinations,strict=True))):
                gradient,values=block.backward(gradient)
                names=tuple(values);extra=(() if gradient is None else (gradient,))+tuple(t for name in names for t in values[name])
                leaves=self._complete_layer(owner,block,extra)
                if gradient is not None:gradient,*leaves=leaves
                values={name:tuple(leaves[2*i:2*i+2]) for i,name in enumerate(names)}
                for role in self.projection_roles:
                    p=layer.projection(role);da,db=values[ROLE.get(role,role)]
                    named[p.a_parameter_name],named[p.b_parameter_name]=da,db
            if gradient is not None:raise RuntimeError('mixed first frozen input must not expose a fabricated derivative')
            arena,=self._boundary((self.packed.pack_logical_gradients(named),))
            self._collect_ids();self._pending=False
            return arena,None
        except Exception:
            self._failed=True
            raise
