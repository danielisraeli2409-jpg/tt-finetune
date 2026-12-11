"""Distinct installed-TT safe-streamed contract for branch-normalized blocks.

Keep reported norm/attention checkpoints. Rematerialize MLP arithmetic locally
from its reported input, never propagate a raw-replay decoder trajectory. The
query128 FP32 adjoint is the existing qualified TWO-AXIS implementation, not a
new softmax or an S-by-S fallback. Short compiled-SDPA replay is unchanged.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
import torch
from copy import copy
from dataclasses import dataclass
import math

from .dense_compiled_replay import DenseCompiledReplay, forward_replay_mlp
from .dense_projection import DenseDestinations
from .dense_two_axis_resident_replay_attention import DenseTwoAxisResidentReplayAttention,SAFE_BRANCH_CONTRACT
from .streamed_two_axis_safe_attention import TwoAxisSafeStreamedFP32Adjoint, TwoAxisSafeStreamedFP32QKAdjoint, TwoAxisSafeStreamedWorkspace
from .dense_compiled_attention import split_position_replay_forward, split_position_replay_backward
from .dense_resident_replay_memory import ResidentReplayWorkspace
from .dense_frozen_score_memory import tiled_interleaved_dram_bytes

CONTRACT=SAFE_BRANCH_CONTRACT


def physical_tensor_bytes(shape,dtype):
    shape=tuple(shape)
    shape=(1,)*(max(0,2-len(shape)))+shape
    return tiled_interleaved_dram_bytes(shape,dtype,bank_count=8,alignment_bytes=64)


@dataclass(frozen=True)
class SafeBranchWorkspace(ResidentReplayWorkspace):
    @property
    def persistent_bytes(self):
        return sum(physical_tensor_bytes(shape,dtype) for shape,dtype in self.destination_specs().values())

    @property
    def frozen_position_bytes(self):
        g=self.geometry
        return (4*physical_tensor_bytes((1,g.tokens,g.dimension),torch.float32)
            +2*physical_tensor_bytes((1,1,1,g.dimension),torch.float32))

    def destination_specs(self):
        g=self.geometry
        w=TwoAxisSafeStreamedWorkspace(g.tokens,g.heads,g.heads,g.dimension,batch_size=g.batch_size)
        result={'backward.safe_streamed.'+n:(shape,torch.float32) for n,shape in w.destination_shapes().items()}
        for role in ('q','k','dq','dk'):
            result['fp32_split.head_position.'+role]=(self.vector_shape,torch.float32)
            suffix=role+'.rotated' if role in ('q','k') else role+'.sine'
            result['fp32_split.permute.head_position.'+suffix]=(self.vector_shape,torch.bfloat16)
            if role in ('q','k'):
                result['fp32_split.head_position.'+role+'.rotated']=(self.vector_shape,torch.float32)
        return result

    @property
    def checkpoint_bytes(self):
        return 3*physical_tensor_bytes(self.vector_shape,torch.bfloat16)

    def conversion_bytes_by_phase(self):
        g=self.geometry;w=TwoAxisSafeStreamedWorkspace(g.tokens,g.heads,g.heads,g.dimension,batch_size=g.batch_size)
        f32=physical_tensor_bytes(self.vector_shape,torch.float32)
        bf16=physical_tensor_bytes(self.vector_shape,torch.bfloat16)
        return dict(reported_SDK_forward=6*f32+6*bf16,
            safe_query128_backward=w.transient_bytes+4*f32+4*bf16)

    def provenance(self):
        return dict(contract='safe_branch_reported_checkpoint_two_axis_workspace_v1',
            physical_sequence=self.geometry.tokens,heads=self.geometry.heads,head_dimension=self.geometry.dimension,
            physical_batch_size=self.geometry.batch_size,attention_tile=[32,32],query_chunk_tokens=128,
            destinations={n:dict(shape=list(shape),dtype=str(dtype),physical_tiled_bytes=physical_tensor_bytes(shape,dtype))
                for n,(shape,dtype) in self.destination_specs().items()},
            persistent_destination_reserve_bytes=self.persistent_bytes,
            bucket_private_frozen_position_reserve_bytes=self.frozen_position_bytes,
            active_checkpoint_reserve_bytes=self.checkpoint_bytes,
            conversion_reserve_bytes_by_phase=self.conversion_bytes_by_phase(),
            serial_conversion_MAX_not_SUM_bytes=max(self.conversion_bytes_by_phase().values()),
            destination_cache_lifetime='completed_enclosing_reported_or_backward_layer_boundary',
            between_layer_retained_destination_cache_bytes=0,checkpoint_vs_destination_alias_credit_bytes=0,
            quadratic_attention_storage_bytes=0,complete_physical_peak='UNKNOWN',estimate_NOT_measured_peak=True)


def reported_branch_checkpoint_bytes(layer,*,sequence,intermediate,batch_size=1):
    """Replay actual typed norm metadata on meta tensors, never allocate weights.

    Count the SAME required backward bindings as DenseLiteralNorm. Do not guess
    that an FP32 accumulator is a retained FP32 tensor, or remove base reserves.
    Projection/gated checkpoint aliases receive no subtraction credit.
    """
    from .dense_native_rms_norm import _node_references
    from .dense_centered_norm_caller import _OPS
    from .dense_rms_norm_caller import _decode
    total=0
    for norm in (layer.input_norm,layer.post_norm,layer.query_norm,layer.key_norm):
        caller=norm.native_caller;shape=(batch_size,sequence,caller.hidden_width)
        produced={node.output for node in caller.backward_nodes}
        required=set().union(*(_node_references(node) for node in caller.backward_nodes))-produced-{2}
        values={0:torch.empty(shape,device='meta',dtype=torch.bfloat16),
            1:torch.empty((caller.hidden_width,),device='meta',dtype=torch.bfloat16)}
        for node in caller.forward_nodes:
            values[node.output]=_OPS[node.operator](*(_decode(v,values,shape) for v in node.args),
                **{k:_decode(v,values,shape) for k,v in node.kwargs})
        total+=sum(physical_tensor_bytes(tuple(values[index].shape),values[index].dtype) for index in required)
    for p in layer.projections:
        total+=physical_tensor_bytes((batch_size*sequence,p.weight_out_in.shape[1]),torch.bfloat16)
        total+=physical_tensor_bytes((batch_size*sequence,((p.logical_rank+31)//32)*32),torch.bfloat16)
    total+=2*physical_tensor_bytes((batch_size*sequence,intermediate),torch.bfloat16)
    return total


def admit_safe_branch_memory(canonical,selection,*,base_estimated_device_bytes,budget_bytes=None):
    from .dense_two_axis_eager_attention import TwoAxisEagerPlan
    from .execution_planner import HardwareCapabilities
    if (selection.contract!=CONTRACT or selection.attention_memory_policy!='two_axis_native_loop_candidate'
            or type(selection.batch_size) is not int or selection.batch_size<=0 or len(selection.physical_sequence_buckets)!=1
            or type(base_estimated_device_bytes) is not int or base_estimated_device_bytes<=0):
        raise ValueError('safe branch memory needs its exact bounded singleton/batch owner and positive baseline')
    budget=HardwareCapabilities().dram_bytes if budget_bytes is None else budget_bytes
    if type(budget) is not int or budget<=0:raise ValueError('invalid safe branch device budget')
    s,=selection.physical_sequence_buckets
    batch=selection.batch_size;rows=batch*s
    frozen=checkpoints=0;serial_dest=serial_conversion=local=0;ledgers=[]
    for index,layer in enumerate(canonical.layers):
        d=canonical.architecture.for_layer(index)
        w=SafeBranchWorkspace(TwoAxisEagerPlan(batch,d.attention_heads,s,d.head_dimension))
        ledgers.append(w.provenance());frozen+=w.frozen_position_bytes
        checkpoints+=w.checkpoint_bytes+reported_branch_checkpoint_bytes(layer,sequence=s,
            intermediate=d.intermediate_size,batch_size=batch)
        serial_dest=max(serial_dest,w.persistent_bytes)
        serial_conversion=max(serial_conversion,max(w.conversion_bytes_by_phase().values()))
        # Existing explicit projection-clone width allowance, one local layer,
        # plus its retained three adapter-gradient destinations. No all-layer
        # local rematerialization bank or simultaneous serial-phase sum.
        ranks=[((p.logical_rank+31)//32)*32 for p in layer.projections]
        adapter=sum(r*(p.weight_out_in.shape[0]+p.weight_out_in.shape[1])*2 for p,r in zip(layer.projections,ranks))
        local=max(local,2*rows*(21*d.intermediate_size+14*d.hidden_size+7*max(ranks))+3*adapter)
    v=canonical.architecture.vocabulary_size;h=canonical.architecture.hidden_size
    loss=8*physical_tensor_bytes((rows,v),torch.bfloat16)+16*rows*h+16*rows
    runtime=768*1024**2
    first=canonical.architecture.for_layer(0)
    entry=physical_tensor_bytes((rows,first.hidden_size),torch.float32)*4
    entry+=sum(physical_tensor_bytes((rows,p.weight_out_in.shape[0]),torch.bfloat16)
        +physical_tensor_bytes((rows,((p.logical_rank+31)//32)*32),torch.bfloat16)
        for p in canonical.layers[0].projections if p.role in ('q','k','v'))
    private=max(loss,serial_dest+serial_conversion+local+entry)
    extra=math.ceil(1.25*(frozen+checkpoints+private))+runtime
    total=base_estimated_device_bytes+extra
    if estimated_memory_rejected(total,budget):
        raise MemoryError('SUPPORTED_GEOMETRY_CAPACITY_EXCLUDED: safe branch physical reservations exceed unchanged budget; NOT measured capacity')
    return dict(contract='safe_branch_reported_checkpoint_serial_private_dram_v1',numerical_engine_contract=CONTRACT,
        base_estimated_device_bytes=base_estimated_device_bytes,estimated_device_bytes=total,budget_bytes=budget,
        additional_attention_reserve_bytes=extra,attention_reserve_safety_factor=1.25,
        runtime_reserve_bytes=runtime,all_reported_checkpoint_reserve_bytes=checkpoints,
        bucket_private_frozen_position_bytes=frozen,persistent_destination_bytes=0,
        serial_boundary_destination_cache_MAX_bytes=serial_dest,serial_private_MAX_bytes=private,
        loss_private_and_cached_BF16_planes=8,loss_reservation_bytes=loss,
        local_MLP_private_reservation_bytes=local,maximum_live_local_MLP_layers=1,
        materialized_entry_projection_replay_reservation_bytes=entry,
        physical_sequence_buckets=[s],physical_batch_size=batch,attention_workspaces={s:ledgers},
        actual_cache_reference_release_NOT_shared_writes_or_tensor_alias_credit=True,
        original_dense_baseline_and_budget_NOT_reduced_or_increased=True,
        quadratic_attention_storage_bytes=0,complete_physical_peak='UNKNOWN',estimate_NOT_measured_capacity=True,
        numerical_or_lifecycle_accepted=False)




class MaterializedEntrySafeAdjoint(TwoAxisSafeStreamedFP32QKAdjoint):
    """Actual BF16 input cut, but joint FP32 derivatives until inverse RoPE.

    Widening these recorded BF16 graph inputs is the original entry contract,
    not a replacement for later layers' unrounded position producers.
    """
    @torch.no_grad()
    def __call__(self,q,k,v,dy):
        if q.dtype!=torch.bfloat16 or k.dtype!=torch.bfloat16:
            raise ValueError('materialized entry requires actual BF16 Q/K inputs')
        return super().__call__(q.float(),k.float(),v,dy)

    def provenance(self):
        value=super().provenance()
        value['primal_boundary']='actual_materialized_BF16_Q_K_then_original_FP32_widen'
        return value


class DenseSafeStreamedBranchAttention(DenseTwoAxisResidentReplayAttention):
    def __init__(self,*,numerical_contract,**kwargs):
        if numerical_contract!=CONTRACT:
            raise ValueError('safe branch attention requires its distinct installed-TT contract')
        # Reuse typed frozen position/head/scale preparation, not its raw
        # probability replay methods or scratch. No old raw program is built.
        super().__init__(numerical_contract='original_compiled_tt_branch_replay',**kwargs)
        self.numerical_contract=CONTRACT
        self.materialized_reference_entry=False
        self.safe_adjoint=TwoAxisSafeStreamedFP32QKAdjoint(query_chunk_tokens=128,
            scale=self.scale,destinations=self.destinations,prefix='backward.safe_streamed')

    def bind_materialized_reference_entry(self):
        """Represent the installed joint graph's materialized decoder-entry cut.

        At that cut the original adjoint receives actual BF16 position outputs
        as graph inputs, not later layers' unrounded FP32 position producers.
        Select an existing bounded owner before execution, never a fallback.
        """
        if self.pending is not None or self.generation or self.materialized_reference_entry:
            raise RuntimeError('reference entry must bind once before its first forward')
        self.safe_adjoint=MaterializedEntrySafeAdjoint(query_chunk_tokens=128,
            scale=self.scale,destinations=self.destinations,prefix='backward.safe_streamed')
        self.materialized_reference_entry=True

    @torch.no_grad()
    def forward(self,context,query,key,value,scale):
        self._validate_projection(query,key,value,scale)
        if self.pending is not None or getattr(self,'_original_replay_phase',False):
            raise RuntimeError('safe branch preserves its reported attention checkpoint; no raw replay')
        training=getattr(context,'training',None)
        if type(training) is not bool:
            raise ValueError('safe branch needs an explicit checkpoint lifetime')
        qg,kg=self.query_geometry,self.kv_geometry
        batch=getattr(self,'batch_size',1);rows=batch*self.tokens
        qm=self.query_scale(query.reshape(rows,qg.logical_columns))
        if batch==1:
            q=self.query_position.forward(qm,name='q')
            k=self.key_position.forward(key.reshape(rows,kg.logical_columns),name='k')
        else:
            q=self._position(qm,self.query_position,self.query_transport,'q')
            k=self._position(key.reshape(rows,kg.logical_columns),self.key_position,self.kv_transport,'k')
        v=self._heads(value.transpose(1,2).reshape(rows,kg.logical_columns),self.kv_transport,'v')
        result=self._sdk_forward(q,k,v)
        self.generation+=1
        if training:
            # Reported SDK forward consumes rounded position outputs, while
            # the joint adjoint retains their FP32 producers. Save the actual
            # BF16 normalized inputs for bounded local position reconstruction.
            if self.materialized_reference_entry:
                context.save_for_backward(q,k,v)
            else:
                context.save_for_backward(qm.reshape(batch,self.tokens,qg.heads,qg.logical_dimension).transpose(1,2),
                    key.transpose(1,2),v)
            context.safe_branch_generation=self.generation
            self.pending=context
        else:context.saved_tensors=()
        self.forward_calls+=1;self.reported_forward_calls+=1
        logical=self._matrix(result,self.query_transport,'output')
        return logical.reshape(batch,self.tokens,qg.heads,qg.logical_dimension).transpose(1,2)

    @torch.no_grad()
    def backward(self,context,gradient):
        qg,kg=self.query_geometry,self.kv_geometry
        batch=getattr(self,'batch_size',1);rows=batch*self.tokens
        if (self.pending is not context or getattr(context,'safe_branch_generation',None)!=self.generation
                or len(context.saved_tensors)!=3 or gradient.shape!=(batch,qg.heads,self.tokens,qg.logical_dimension)
                or gradient.dtype!=torch.bfloat16 or gradient.device!=self.device):
            raise ValueError('safe branch lost its actual reported attention checkpoint')
        q,k,v=context.saved_tensors
        do=self._heads(gradient.transpose(1,2).reshape(rows,qg.logical_columns),self.query_transport,'do')
        if self.materialized_reference_entry:
            dq,dk,dv=self.safe_adjoint(q,k,v,do)
        else:
            qr,kr=self.query_position.rope,self.key_position.rope
            contract=self.replay_position_contract
            rawq=split_position_replay_forward(q,qr.cosine,qr.sine,contract=contract)
            rawk=split_position_replay_forward(k,kr.cosine,kr.sine,contract=contract,key=True)
            dq,dk,dv=self.safe_adjoint(rawq,rawk,v,do)
        qr,kr=self.query_position.rope,self.key_position.rope
        contract=self.replay_position_contract
        dq=split_position_replay_backward(dq,qr.cosine,qr.sine,contract=contract)
        dk=split_position_replay_backward(dk,kr.cosine,kr.sine,contract=contract,key=True)
        qm=self._matrix(dq,self.query_transport,'dq')
        km=self._matrix(dk,self.kv_transport,'dk')
        vm=self._matrix(dv,self.kv_transport,'dv')
        result=(self.query_scale(qm,backward=True).reshape(batch,self.tokens,qg.heads,qg.logical_dimension),
            km.reshape(batch,self.tokens,kg.heads,kg.logical_dimension),
            vm.reshape(batch,self.tokens,kg.heads,kg.logical_dimension).transpose(1,2))
        self.pending=None;context.saved_tensors=();self.backward_calls+=1
        return result

    def boundary_scratch_names(self):
        return tuple(name for name in self.destinations.values
            if name.startswith(('backward.safe_streamed.','fp32_split.')))

    def provenance(self):
        return dict(owner_class=type(self).__module__+'.'+type(self).__qualname__,
            numerical_engine_contract=CONTRACT,configured_memory_policy='two_axis_native_loop_candidate',
            physical_sequence=self.tokens,query_heads=self.query_geometry.heads,kv_heads=self.kv_geometry.heads,
            head_dimension=self.query_geometry.logical_dimension,attention_tile=[32,32],query_chunk_tokens=128,
            **(dict(physical_batch_size=self.batch_size) if self.batch_size!=1 else {}),
            score_scale=self.scale,loss_forward_scale=self.loss_forward_scale,
            forward_owner='unchanged_SDK_causal_BF16_position_outputs',
            materialized_reference_entry=self.materialized_reference_entry,
            saved_checkpoint=('actual_materialized_BF16_position_Q_K_V'
                if self.materialized_reference_entry else
                'reported_BF16_normalized_Q_K_and_V_before_joint_FP32_position_reconstruction'),
            backward_owner=self.safe_adjoint.provenance(),
            full_probability_bytes=0,full_mask_bytes=0,compiler_private_score_bytes=0,
            forward_calls=self.forward_calls,reported_forward_calls=self.reported_forward_calls,
            rematerialization_calls=0,backward_calls=self.backward_calls,generation=self.generation,
            checkpoint_live=self.pending is not None,saved_tensor_count=0 if self.pending is None else len(self.pending.saved_tensors),
            boundary_scratch_cache=self.destinations.boundary_release_provenance(),
            owned_workspace=SafeBranchWorkspace(self.geometry).provenance(),
            physical_complete_peak='UNKNOWN',numerical_or_lifecycle_accepted=False)


class DenseSafeStreamedBranchReplay(DenseCompiledReplay):
    def __init__(self,engine):
        if engine.numerical_contract!=CONTRACT:
            raise ValueError('safe branch replay cannot replace the short numerical contract')
        super().__init__(engine)
        if any(not isinstance(layer.logical_head_attention,DenseSafeStreamedBranchAttention)
                for layer in engine.chain.layers):
            raise ValueError('safe branch requires its actual query128 two-axis attention owners')
        for layer in engine.chain.layers:
            # The installed safe joint graph differentiates both branch-output
            # norms into matrix projection consumers. A
            # standalone 3D retirement selects scalar-power instead of that
            # recorded tensor-power lowering. Q/K callers remain 3D, and the
            # adjacent post-MLP/final handoff keeps its separate precision ABI.
            for slot in (layer.contract.attention_output_norm,layer.contract.mlp_output_norm):
                layer.native_norms[slot].adjoint_boundary='consumer'
        entry=engine.chain.layers[0]
        entry.logical_head_attention.bind_materialized_reference_entry()
        # The entry's reported attention-output norm primal is itself a
        # materialized 3D graph input; unlike later matrix projection primals,
        # its actual Original adjoint retains the 3D scalar-power caller.
        entry.native_norms[entry.contract.attention_output_norm].adjoint_boundary='caller'
        for slot in ('q','k'):
            entry.native_norms[slot].adjoint_boundary='consumer'
        self._local_destinations={};self._active_local=None
        self.reported_boundaries=self.local_mlp_replays=self.local_boundaries=0
        self.entry_mlp_adjoint_options=None

    def bind_entry_mlp_adjoint_device_leaves(self,compile_options):
        """Explicit compiled placement/batched caller, not a model/S rule.

        Actual evolving S35 evidence localized a precision/lifetime boundary
        at the materialized entry's three native MLP adjoints. Retiring only a
        reconstructed joined derivative did not fix it. Own each completed
        projection's inputs/outputs with the unchanged existing device-leaf ABI.
        The actual batched caller needs the same completed-edge ownership even
        when CPU constant placement stays enabled. Preserve the accepted
        B1/CPU-enabled boundary exactly; do not replace normalization math.
        """
        from .dense_projection import DenseProjectionOwner
        batch=getattr(getattr(getattr(self.engine,'packed',None),'shape',None),'batch_size',1)
        if (not isinstance(compile_options,dict)
                or not (compile_options.get('enable_const_eval_on_cpu') is False
                    or type(batch) is int and batch>1 and compile_options.get('enable_const_eval_on_cpu',True) is True)
                or self.entry_mlp_adjoint_options is not None or self.replay_calls or self.ready
                or self._active_local is not None or self.engine.chain._pending or self.engine.chain._failed):
            raise ValueError('entry adjoint leaves require the actual placement/batched idle caller')
        entry=self.engine.chain.layers[0]
        projections=entry.gated_mlp.projections
        if (set(projections)!={'down','up','gate'} or any(not isinstance(p,DenseProjectionOwner)
                or p.device.type!='xla' or p.generation or p.pending is not None
                or p.adjoint_device_leaves or p.adjoint_device_leaf_calls for p in projections.values())):
            raise ValueError('entry adjoint leaves require three unchanged fresh native MLP projection owners')
        for p in projections.values():p.bind_adjoint_device_leaves()
        self.entry_mlp_adjoint_options=dict(compile_options)
        return self.entry_mlp_adjoint_provenance()

    def entry_mlp_adjoint_provenance(self):
        selected=getattr(self,'entry_mlp_adjoint_options',None)
        return dict(selected=selected is not None,selected_compile_options=selected,
            roles=['down','up','gate'] if selected is not None else [],
            actual_calls={role:p.adjoint_device_leaf_calls
                for role,p in self.engine.chain.layers[0].gated_mlp.projections.items()}
                if selected is not None else {},
            caller='materialized_entry_MLP_completed_native_adjoint_edges',
            root_contract='dx_da_db_gradient_saved_source_rank_current_A_B_and_actual_accumulated',
            no_new_destination_bank_or_tensor_copy=True,no_CPU_tensor_read_or_arithmetic_change=True,
            no_model_sequence_or_step_number_dispatch=True,numerical_accepted=False)

    @torch.no_grad()
    def forward_hidden(self,hidden):
        e=self.engine;shape=tuple(hidden.shape)
        physical=e.packed.shape;batch=getattr(physical,'batch_size',1)
        expected=(batch*physical.sequence_length,physical.hidden_features)
        if (shape not in (expected,(batch,physical.sequence_length,expected[-1])) or hidden.device!=e.device
                or hidden.dtype!=e.optimizer_state.dtype or e._pending_shape is not None
                or e._pending_gradients is not None or e.chain._pending or e.chain._failed
                or self.float_top is not None or self._active_local is not None):
            raise RuntimeError('safe branch forward requires a healthy idle generation')
        self.input_hidden=hidden;self.parameters=e.optimizer_state;self.ready=False
        rows=e.packed.trainable_pages.shape[0]
        result=e.chain.forward_hidden(hidden.reshape(expected),e.optimizer_state[:rows],save_backward=True)
        e._pending_shape=shape;self.replay_hidden=result.reshape(shape)
        return self.replay_hidden

    def completed_reported_boundary(self,owner,*,retired_tensors):
        if (self._active_local is not None or owner.pending is None
                or owner.logical_head_attention.pending is not owner.pending['attention']):
            raise RuntimeError('reported checkpoint must own its roots before cache retirement')
        owner.destinations.release_after_boundary(tuple(owner.destinations.values),retired_tensors=retired_tensors)
        self.reported_boundaries+=1

    def retire_final_norm_adjoint(self,owner,rounded,raw):
        """Own both actual final-norm edges before local branch composition.

        Leaving raw as a lazy final-head graph fuses it into the later branch
        adjoint, a different rounding context from the installed safe joint
        contract. Retire the real FP32 producer AND its BF16 residual edge;
        never widen the rounded residual to manufacture a float derivative.
        """
        self.require_head_replay(self.replay_hidden)
        physical=self.engine.packed.shape;batch=getattr(physical,'batch_size',1)
        sequence=physical.sequence_length;shape=(batch*sequence,physical.hidden_features)
        if (rounded.shape!=shape or raw.shape!=shape or rounded.dtype!=torch.bfloat16
                or raw.dtype!=torch.float32 or rounded.device!=self.engine.device
                or raw.device!=self.engine.device or (owner.rows,owner.width)!=shape):
            raise ValueError('safe branch needs its actual same-geometry BF16 residual and FP32 final-norm producer')
        # Keep the recorded final-normalization caller rank. Retiring these
        # as matrix roots changes the compiler's scalar/tensor-power lowering
        # before the cast, despite identical logical words/shapes afterwards.
        rounded,raw=owner._boundary((rounded.reshape(batch,sequence,shape[-1]),raw.reshape(batch,sequence,shape[-1])))
        return rounded.reshape(shape),raw.reshape(shape)

    @torch.no_grad()
    def recompute_hidden(self,hidden):
        if (hidden is not self.input_hidden or self.ready or self.engine.optimizer_state is not self.parameters
                or self.replay_hidden is None or not self.engine.chain._pending or self.engine.chain._failed):
            raise RuntimeError('safe branch requires its unchanged reported trajectory/checkpoints')
        # Head VJP must consume the actual reported final-norm input. A raw
        # full-decoder rematerialization is a DIFFERENT numerical trajectory.
        self.ready=True;self.replay_calls+=1
        return self.replay_hidden

    @torch.no_grad()
    def backward_layer(self,owner,gradient):
        if self._active_local is not None or owner.pending is None:
            raise RuntimeError('one local MLP replay may own scratch at a time')
        mlp=owner.gated_mlp;projection=mlp.projections['gate'];saved=projection.pending
        if saved is None or saved.generation!=projection.generation or mlp.pending is None:
            raise RuntimeError('local replay lost its reported MLP input/parameter generation')
        source=saved.source
        # Separate DPS identity bank: never overwrite a reported norm's or
        # projection's still-live checkpoint with local rematerialization.
        local=self._local_destinations.get(id(owner))
        if local is None:
            local=DenseDestinations(owner.device,namespace=owner.destinations.namespace+(1<<32))
            self._local_destinations[id(owner)]=local
        if local.values:raise RuntimeError('completed local MLP scratch was not retired')
        original=mlp.destinations
        self._active_local=(owner,original,local)
        mlp.pending=None;mlp.destinations=local
        for p in mlp.projections.values():p.pending=None;p.destinations=local
        if owner is self.engine.chain.layers[0]:
            self.replay_materialized_entry_projections(owner,local)
        output=forward_replay_mlp(mlp,source)
        # The joint Original TT graph recomputes the MLP with its FP32 sigmoid
        # contract before differentiating the branch-output norm. Reported
        # fused-SiLU statistics belong to a DIFFERENT primal at this boundary.
        # Replace only this local checkpoint; never propagate replay output
        # into the reported decoder trajectory or final-norm input.
        slot=owner.contract.mlp_output_norm
        _,checkpoint=owner.native_norms[slot].forward(output)
        owner.pending['norms'][slot]=checkpoint
        owner.rebind(self.engine.chain._boundary)
        self.local_mlp_replays+=1
        return super().backward_layer(owner,gradient)

    def replay_materialized_entry_projections(self,owner,local):
        """Joint entry Q/K norm primals and Q/K/V rank intermediates, not FW.

        The installed graph takes materialized attention Q/K/V as inputs.
        Its remaining common-LHS group contains Q/K bases plus all three A
        projections; V's frozen base is dead in that backward graph. Keep this
        local compiler reduction context separate from the reported forward.
        All frozen weights and current A/B remain the same device authorities.
        """
        from tt_finetune.kernels.interleaved_matmul_contract import interleaved_matmul_k_phase
        from tt_finetune.kernels.tt_lang_native_lora_o_path import build_tt_lang_native_lora_o_path
        projections=[owner.projections[role] for role in ('q','k','v')]
        p=projections[0]
        unity=float(torch.tensor(p.projection.lora_scale,dtype=torch.bfloat16))==1.
        width=sum(q.outputs for q in projections[:2])+sum(q.logical_rank for q in projections)
        for projection in projections:
            saved=projection.pending
            if saved is None or saved.generation!=projection.generation:
                raise RuntimeError('materialized entry replay lost current QKV checkpoint authority')
            joint=copy(projection);joint.pending=None;joint.destinations=local
            if (unity or getattr(owner,'projection_outer_result_reshape',False)) and all(q.bias is None for q in projections) and width<=262144:
                phase=interleaved_matmul_k_phase(rows=projection.tokens,reduction=projection.inputs,columns=width)
                joint.forward_program=build_tt_lang_native_lora_o_path(tokens=projection.tokens,
                    hidden_features=projection.inputs,output_features=projection.outputs,
                    logical_rank=projection.logical_rank,scale=projection.projection.lora_scale,
                    memory_mode='all_dram',has_bias=False,rank_k_tiles_per_phase=phase,base_k_tiles_per_phase=phase)
            output=joint.forward(saved.source)
            projection.pending=joint.pending
            role=projection.projection.role
            if role in ('q','k'):
                _,checkpoint=owner.native_norms[role].forward(output)
                owner.pending['norms'][role]=checkpoint

    def completed_layer_boundary(self,owner,*,retired_tensors):
        if self._active_local is None or self._active_local[0] is not owner:
            raise RuntimeError('completed local boundary lost its owner')
        _,original,local=self._active_local
        if owner.pending is not None or owner.gated_mlp.pending is not None or any(
                p.pending is not None for p in owner.gated_mlp.projections.values()):
            raise RuntimeError('consume the complete backward before scratch retirement')
        local.release_after_boundary(tuple(local.values),retired_tensors=retired_tensors)
        owner.gated_mlp.destinations=original
        for p in owner.gated_mlp.projections.values():p.destinations=original
        self._active_local=None;self.local_boundaries+=1
        if owner is self.engine.chain.layers[0]:
            self.ready=False;self.input_hidden=self.parameters=self.replay_hidden=None

    def provenance(self):
        return dict(owner_class=type(self).__module__+'.'+type(self).__qualname__,contract=CONTRACT,
            reference_family='unmodified_installed_TT_safe_streamed_query128',
            reported_norm_and_attention_checkpoints_preserved=True,global_decoder_raw_replay=False,
            head_uses_reported_final_hidden=True,local_MLP_replays=self.local_mlp_replays,
            reported_completed_boundaries=self.reported_boundaries,local_completed_boundaries=self.local_boundaries,
            private_local_DPS_banks_distinct=True,maximum_live_local_MLP_layers=1,
            local_cache_entries=sum(len(v.values) for v in self._local_destinations.values()),
            entry_mlp_adjoint_device_leaves=self.entry_mlp_adjoint_provenance(),
            one_optimizer_authority=True,adjacent_norm_handoffs=list(self.adjacent_norm_handoffs),
            branch_arrivals=list(self.branch_arrivals),numerical_or_lifecycle_accepted=False)
