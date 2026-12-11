"""Opt-in literal Original-TT softcap with complete bounded row ownership.

Keep actual head-major2D projection/position handoffs, compact generation-bound
checkpoints and literal complete-member BF16 GQA reduction. Forward, backward
and rematerialization use the same fixed two-axis kernel. No model-name route,
CPU training oracle, S-square mask/probability or Cq*S/S*Ck attention slice.
"""
import os
import torch

from tt_finetune.runtime.dense_softcap_attention import DenseNativeSoftcapBoundedEagerAttention
from tt_finetune.runtime.dense_two_axis_eager_attention import TwoAxisEagerPlan
from ..kernels.tt_lang_two_axis_softcap import SoftcapForwardPlan,SoftcapBackwardPlan,build_softcap as build,PHASES


POLICY_ENV='TT_FINETUNE_SOFTCAP_ATTENTION_MEMORY_POLICY'
CANDIDATE_POLICY='two_axis_native_loop_candidate'


def configured_softcap_memory_policy():
    policy=os.environ.get(POLICY_ENV,'legacy')
    if policy not in ('legacy',CANDIDATE_POLICY):
        raise ValueError('unknown native softcap attention memory policy')
    return policy


def build_softcap_rows(plan,contract,*,device,destinations,mask_contract,numerical_profile=None,batch_size=1):
    if type(batch_size) is not int or batch_size <= 0:
        raise ValueError('softcap rows require actual positive batch geometry')
    policy=configured_softcap_memory_policy()
    common=dict(device=device,destinations=destinations,mask_contract=mask_contract)
    if policy=='legacy':
        if batch_size != 1:
            raise NotImplementedError('true softcap batches require the bounded two-axis owner')
        return DenseNativeSoftcapBoundedEagerAttention(plan,contract,**common)
    # CPU-observed tanh_backward is not the qualified literal TT compound DAG.
    # Require the actual per-engine original-TT profile, not merely matching
    # shapes, a model name, a requested environment string or a finite result.
    from .dense_four_norm_profile import DenseFourNormCompiledProfile
    if torch.device(device).type!='xla' or not isinstance(numerical_profile,DenseFourNormCompiledProfile):
        raise ValueError('two-axis softcap requires its actual literal Original-TT engine profile')
    numerical_profile.validate(numerical_profile.canonical,plan.tokens)
    if getattr(numerical_profile,'batch_size',1) != batch_size:
        raise ValueError('two-axis softcap changed its actual profile batch authority')
    return DenseTwoAxisSoftcapRows(plan,contract,
        numerical_profile='original_tt_literal_bf16_softcap_adjoint',**common,
        **(dict(batch_size=batch_size) if batch_size != 1 else {}))


class DenseTwoAxisSoftcapRows(DenseNativeSoftcapBoundedEagerAttention):
    # Public constructor guard runs in the legacy base BEFORE this owner's
    # fixed32x32 plans are bound. Declare the already-owned two-axis capability
    # on the class; do not relax the guard or admit the query-only base owner.
    fixed_attention_tile_tokens=32

    def __init__(self,plan,contract,*,device,destinations,mask_contract,batch_size=1,
            numerical_profile=None):
        if numerical_profile!='original_tt_literal_bf16_softcap_adjoint':
            raise ValueError('two-axis softcap requires its explicit literal Original-TT numerical profile')
        if type(batch_size) is not int or batch_size<=0:
            raise ValueError('two-axis softcap requires actual positive physical batch geometry')
        super().__init__(plan,contract,device=device,destinations=destinations,mask_contract=mask_contract)
        if mask_contract.mask_fill!=torch.finfo(torch.bfloat16).min:
            raise ValueError('two-axis softcap has no unqualified mask-fill substitute')
        self.batch_size=batch_size
        # Heads/batches reuse destinations in order. Each device program
        # schedules complete output rows, preserving every S,D reduction.
        self.geometry=TwoAxisEagerPlan(1,1,plan.tokens,plan.dimension,
            window=mask_contract.window,mask_fill=mask_contract.mask_fill)
        self.native_forward_plan=SoftcapForwardPlan(self.geometry,contract.score_steps)
        self.native_backward_plans={phase:SoftcapBackwardPlan(self.geometry,phase,contract.score_steps) for phase in PHASES}
        self.pending=None;self.generation=0
        self.forward_calls=self.backward_calls=self.rematerialization_calls=0

    @property
    def tensors(self):return ()

    def boundary_scratch_names(self):
        from .dense_softcap_attention_memory import SoftcapAttentionWorkspace
        return tuple(SoftcapAttentionWorkspace(self.plan,self.contract.score_steps,self.batch_size).destination_specs())

    def _validate_rows(self,q,k,v):
        p,b=self.plan,self.batch_size
        if (q.shape!=(b*p.query_heads*p.tokens,p.dimension)
                or k.shape!=(b*p.kv_heads*p.tokens,p.dimension) or v.shape!=k.shape
                or any(value.device!=self.device or value.dtype!=torch.bfloat16 for value in (q,k,v))):
            raise ValueError('two-axis softcap lost its actual B/H/S/D BF16 head-major 2D geometry')

    def _target(self,name,dtype=torch.bfloat16,*,statistics=False):
        p=self.native_forward_plan
        shape=p.statistics_shape if statistics else p.vector_shape
        return self.destinations.buffer('two_axis_softcap.'+name,shape,dtype)

    def _execute_forward(self,q,k,v):
        self._validate_rows(q,k,v)
        p,b=self.plan,self.batch_size;group=p.query_heads//p.kv_heads
        output=self._allocate(q.shape,torch.bfloat16);statistics=[]
        for batch in range(b):
            for head in range(p.query_heads):
                global_head=batch*p.query_heads+head
                kv=batch*p.kv_heads+head//group
                query=self._rows(q,global_head,0,p.tokens,role='two_axis.q')
                key=self._rows(k,kv,0,p.tokens,role='two_axis.k')
                value=self._rows(v,kv,0,p.tokens,role='two_axis.v')
                out,mx,iv=self._retire(*build(self.native_forward_plan)(query,key,value,
                    self._target('output'),self._target(f'maximum.{global_head}',torch.float32,statistics=True),
                    self._target(f'inverse.{global_head}',torch.float32,statistics=True)))
                # Only 2D terminal vector writes, as in the existing row owner.
                # Stats have distinct head destinations and a serial generation
                # lease, never aliases of the next head's mutable workspace.
                output[global_head*p.tokens:(global_head+1)*p.tokens]=out
                output,=self._retire(output)
                statistics.extend((mx,iv))
        return output,tuple(statistics)

    @torch.no_grad()
    def forward_rows(self,context,q,k,v):
        if self.pending is not None:
            raise RuntimeError('consume current softcap checkpoint before workspace reuse')
        training=getattr(context,'training',True)
        if type(training) is not bool:raise ValueError('softcap training mode must be explicit bool')
        output,statistics=self._execute_forward(q,k,v)
        if training:
            self.generation+=1;context.two_axis_softcap_generation=self.generation
            context.save_for_backward(q,k,v,*statistics)
            self.pending=context
        else:context.saved_tensors=()
        self.forward_calls+=1
        return output

    def _checkpoint(self,context):
        p=self.plan
        if (self.pending is not context or getattr(context,'two_axis_softcap_generation',None)!=self.generation
                or len(context.saved_tensors)!=3+2*self.batch_size*p.query_heads):
            raise ValueError('softcap backward/rematerialization lost its current complete compact checkpoint')
        q,k,v,*statistics=context.saved_tensors
        self._validate_rows(q,k,v)
        if any(tuple(t.shape)!=self.native_forward_plan.statistics_shape or t.device!=self.device
                or t.dtype!=torch.float32 for t in statistics):
            raise ValueError('softcap compact statistics changed actual precision/geometry')
        return q,k,v,statistics

    def discard_completed_checkpoint(self, context, *, completed_boundary=False):
        """Expire ONLY a retired original forward, never count it as backward."""
        if completed_boundary is not True:
            raise RuntimeError('softcap checkpoint discard requires its completed enclosing boundary')
        self._checkpoint(context)
        self.pending=None
        context.saved_tensors=()
        self.discarded_forward_checkpoints=getattr(self,'discarded_forward_checkpoints',0)+1

    @torch.no_grad()
    def rematerialize_rows(self,context):
        q,k,v,_=self._checkpoint(context)
        output,statistics=self._execute_forward(q,k,v)
        context.save_for_backward(q,k,v,*statistics)
        self.rematerialization_calls+=1
        return output

    @torch.no_grad()
    def backward_rows(self,context,gradient):
        q,k,v,statistics=self._checkpoint(context)
        p,b=self.plan,self.batch_size
        if gradient.shape!=q.shape or gradient.device!=self.device or gradient.dtype!=torch.bfloat16:
            raise ValueError('two-axis softcap gradient changed its actual head-major 2D ABI')
        dq,dk,dv=(self._allocate(t.shape,t.dtype) for t in (q,k,v))
        group=p.query_heads//p.kv_heads
        for batch in range(b):
            for kv in range(p.kv_heads):
                global_kv=batch*p.kv_heads+kv
                key=self._rows(k,global_kv,0,p.tokens,role='two_axis.k')
                value=self._rows(v,global_kv,0,p.tokens,role='two_axis.v')
                key_heads,value_heads=[],[]
                for member in range(group):
                    head=batch*p.query_heads+kv*group+member
                    query=self._rows(q,head,0,p.tokens,role='two_axis.q')
                    dy=self._rows(gradient,head,0,p.tokens,role='two_axis.dy')
                    mx,iv=statistics[2*head:2*head+2]
                    common=(query,key,value,dy,mx,iv)
                    correction=self._retire(build(self.native_backward_plans['row_correction'])(
                        *common,self._target('row_correction',torch.float32,statistics=True)))[0]
                    query_gradient=self._retire(build(self.native_backward_plans['dq'])(*common,correction,self._target('dq')))[0]
                    kh,vh=self._retire(*build(self.native_backward_plans['dkdv'])(*common,correction,
                        self._target('dk'),self._target('dv')))
                    dq[head*p.tokens:(head+1)*p.tokens]=query_gradient
                    dq,=self._retire(dq)
                    if group>1:
                        # Original word-copy retirement BEFORE one literal
                        # stack/sum of complete BF16 member gradients. Never
                        # substitute a different FP32/grouped-reduction owner.
                        kh=self._retain_group_gradient(kh,role='key',group_head=member)
                        vh=self._retain_group_gradient(vh,role='value',group_head=member)
                    key_heads.append(kh);value_heads.append(vh)
                start,stop=global_kv*p.tokens,(global_kv+1)*p.tokens
                dk[start:stop]=key_heads[0] if group==1 else torch.stack(key_heads).sum(dim=0)
                dv[start:stop]=value_heads[0] if group==1 else torch.stack(value_heads).sum(dim=0)
                dk,dv=self._retire(dk,dv)
        self.pending=None;context.saved_tensors=();self.backward_calls+=1
        return dq,dk,dv

    def provenance(self):
        p=self.plan
        from .dense_softcap_attention_memory import SoftcapAttentionWorkspace
        return dict(contract='experimental_complete_literal_TT_two_axis_softcap_rows_v1',
            owner_class=type(self).__module__+'.'+type(self).__qualname__,
            batch_size=self.batch_size,query_heads=p.query_heads,kv_heads=p.kv_heads,
            actual_physical_sequence=p.tokens,head_dimension=p.dimension,window=p.window,
            attention_tile=[32,32],score_probability_DRAM_checkpoint_bytes=0,
            saved_checkpoint='original_2D_q_k_v_plus_per_example_head_FP32_maximum_inverse',
            compact_statistic_shapes=[[p.tokens,32]]*(2*self.batch_size*p.query_heads),
            same_BF16_member_retirement_and_literal_GQA_sum_as_old_row_owner=True,
            rectangular_hidden_projection_width_NOT_assumed_equal_query_width=True,
            no_Cq_times_S_or_S_times_Ck_attention_workspace=True,
            forward_calls=self.forward_calls,backward_calls=self.backward_calls,
            rematerialization_calls=self.rematerialization_calls,
            discarded_forward_checkpoints=getattr(self,'discarded_forward_checkpoints',0),
            configured_memory_policy=CANDIDATE_POLICY,
            native_descriptor_identity=dict(forward=self.native_forward_plan.identity(),
                **{phase:plan.identity() for phase,plan in self.native_backward_plans.items()}),
            source_CB_bytes=dict(forward=self.native_forward_plan.cb_bytes,
                **{phase:plan.cb_bytes for phase,plan in self.native_backward_plans.items()}),
            owned_workspace=SoftcapAttentionWorkspace(p,self.contract.score_steps,self.batch_size).provenance(),
            boundary_scratch_cache=self.destinations.boundary_release_provenance(),
            physical_peak='UNKNOWN',numerical_model_or_lifecycle_accepted=False,
            production_dispatch_opt_in_only=True,default_dispatch_changed=False)

