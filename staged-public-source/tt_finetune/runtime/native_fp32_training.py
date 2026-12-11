"""Main-only full Native FP32 qualification seam; public defaults unchanged.

This policy selects actual F32 source modules and an already represented
bounded attention capability. It does not turn unsupported SDK FLOAT32 SDPA
into an Original-TT reference, or label Source capture as independent accuracy.
"""
from dataclasses import dataclass,replace
import hashlib
import inspect
import os

import torch
from torch import nn

ENV="TT_FINETUNE_NATIVE_FP32_TRAINING_CANDIDATE"
CONTRACT="EXPLICIT_SOURCE_FLOAT32_BOUNDED_NATIVE_TRAINING_CANDIDATE_V1"


def _f32(value):
    return str(value).lower().removeprefix("torch.")in("float32","fp32","f32")


def requested_candidate(model,args,*,profile):
    from .native_public_admission import preparation_capability
    reviewed=(preparation_capability('precision.float32')if _f32(args.dtype)and _f32(model.dtype)else False)
    if os.environ.get(ENV)!="1"and not reviewed:return None
    if (not reviewed and profile.get("allow_integration_candidates")is not True) or not _f32(args.dtype) or not _f32(model.dtype):
        raise ValueError("F32 Native experiment needs explicit integration admission and actual requested F32 model/training dtype")
    if getattr(args,"memory_mode","auto")not in("auto","bf16"):
        raise ValueError("Full F32 source cannot select a different frozen storage precision")
    return dict(contract=CONTRACT,source_dtype="torch.float32",bounded_attention=True,
        original_TT_FLOAT32_SDPA_reference="BLOCKED_UNSUPPORTED_DTYPE",
        reference_profile="UNMODIFIED_STOCK_PYTORCH_SEMANTIC_PLUS_STRICT_SUPPORTED_TT_COMPONENTS",
        production_admission=False,numerical_or_physical_acceptance=False)


def bind_source_candidate(config,request):
    value=request.get("experimental_fp32_source_candidate")
    if value is None:return False
    if (value.get("contract")!=CONTRACT or value.get("source_dtype")!="torch.float32"
            or value.get("bounded_attention")is not True or value.get("production_admission")is not False
            or value.get("numerical_or_physical_acceptance")is not False
            or value.get("original_TT_FLOAT32_SDPA_reference")!="BLOCKED_UNSUPPORTED_DTYPE"
            or value.get("reference_profile")!="UNMODIFIED_STOCK_PYTORCH_SEMANTIC_PLUS_STRICT_SUPPORTED_TT_COMPONENTS"
            or not _f32(config.dtype)or getattr(config,"memory_mode","auto")not in("auto","bf16")):
        raise ValueError("Native F32 Source request changed its actual dtype/attention/reference contract")
    config._tt_source_fp32_training_candidate=True
    return True


def selected(config):
    return getattr(config,"_tt_source_fp32_training_candidate",False)is True


def admitted_precision(config,selection):
    if not selected(config)or not _f32(config.dtype)or not isinstance(selection,SourceFP32Selection):
        return False
    selection.validate()
    return True


class _PlainSourceHead(nn.Module):
    def __init__(self,hidden,logits):
        super().__init__();self.hidden,self.logits,self.calls=hidden,logits,0
    def forward(self,value):
        def alias(a,b):
            return (a.shape==b.shape and a.dtype==b.dtype and a.stride()==b.stride()
                and a.storage_offset()==b.storage_offset()
                and a.untyped_storage()._cdata==b.untyped_storage()._cdata)
        if self.calls or not alias(value,self.hidden):
            raise ValueError("Source F32 outer head has additional actual pre-head work requiring its source module")
        self.calls+=1;return self.logits


def _observe_plain_head(model,canonical):
    """Inspect actual outer caller using tiny opaque decoder/head sentinels.

    No CPU attention/reference campaign and no model weights cloned. Full
    alias/view identity must survive around the head at both observed shapes.
    """
    from .dense_input_edges import _isolated_modules
    from .dense_scalar_causal_edges import _ModuleHeadDecoderProbe
    base=model.get_base_model()if hasattr(model,"get_base_model")else model
    path=canonical.mapping.decoder_path
    decoder=model.get_submodule(path)
    while getattr(decoder.forward,"__func__",None)is nn.Module.forward:
        path,separator,_=path.rpartition(".")
        if not separator:raise ValueError("Actual F32 decoder has no callable source ancestor")
        decoder=model.get_submodule(path)
    decoder_paths=[name for name,child in base.named_modules()if child is decoder]
    head=model.get_output_embeddings()
    head_paths=[name for name,child in base.named_modules()if child is head]
    if len(decoder_paths)!=1 or len(head_paths)!=1:
        raise ValueError("Source F32 head must have its unique actual outer source ports")
    for rows in (2,3):
        hidden=torch.linspace(-4,3,rows*canonical.architecture.hidden_size).reshape(1,rows,-1)
        logits=torch.linspace(-5,6,rows*canonical.lm_head_weight.shape[0]).reshape(1,rows,-1).requires_grad_()
        before=hidden.clone()
        view=_isolated_modules(base);decoder_stub=_ModuleHeadDecoderProbe(hidden,decoder)
        parent,_,name=decoder_paths[0].rpartition(".")
        view.get_submodule(parent)._modules[name]=decoder_stub
        head_stub=_PlainSourceHead(hidden,logits)
        parent,_,name=head_paths[0].rpartition(".")
        view.get_submodule(parent)._modules[name]=head_stub
        ids=torch.arange(rows).reshape(1,rows)%canonical.embedding_weight.shape[0]
        with torch.random.fork_rng(devices=[]),torch.enable_grad():
            result=view(input_ids=ids,use_cache=False,return_dict=True)
        actual=result.logits
        if (head_stub.calls!=1 or decoder_stub.calls!=1 or not torch.equal(hidden,before)
                or actual.shape!=logits.shape or actual.dtype!=torch.float32
                or actual.untyped_storage()._cdata!=logits.untyped_storage()._cdata
                or actual.storage_offset()!=logits.storage_offset()or actual.stride()!=logits.stride()):
            raise ValueError("Source F32 outer head has unbound post-head operations")
        grad,=torch.autograd.grad(actual,logits,torch.ones_like(actual))
        if not torch.equal(grad,torch.ones_like(grad)):
            raise ValueError("Source F32 outer head adjoint is not the observed full identity/view")
    function=inspect.unwrap(type(base).forward)
    return hashlib.sha256(inspect.getsource(function).encode()).hexdigest()


@dataclass(frozen=True)
class SourceFP32Selection:
    model:object
    precision:object
    canonical:object
    plan:object
    repeat_kv:object
    rotary:object
    outer_sha256:str
    projection_contract:dict | None=None

    def validate(self):
        self.precision.validate_model(self.model)
        self.precision.validate_descriptor(self.canonical)
        from .dense_source_fp32_projection_contract import source_projection_contract
        actual=source_projection_contract(self.model,self.canonical)
        if actual["dora_magnitudes"] and self.projection_contract is None:
            raise ValueError("F32 source DoRA requires its actual recorded projection contract")
        if self.projection_contract is not None and actual!=self.projection_contract:
            raise ValueError("F32 source projection parameter/DoRA contract changed after selection")
        if self.plan.architecture.semantic_fingerprint!=self.canonical.architecture.semantic_fingerprint:
            raise ValueError("Source F32 selection changed its actual architecture")


def plan_public_candidate(model,config):
    if not selected(config):return None
    if (not _f32(config.dtype)or getattr(config,"adapter_type","lora")!="lora"
            or float(getattr(config,"lora_dropout",0))):
        raise ValueError("Source F32 stochastic inputs need their actual live ordinal coefficient ports")
    from .dense_source_precision import observe_fp32_source_precision,plan_dense_source_precision
    from .dense_state import collect_dense_state
    from .dense_input_edges import observe_dense_input_edges
    from .execution_runtime import public_resident_admission,_rotary_owner
    from .execution_planner import PrimitiveSelection
    from ..integration.architecture_runtime import ArchitectureInstallReport
    precision=observe_fp32_source_precision(model)
    from .dense_source_fp32_projection_contract import collect_source_projection_state
    canonical,projection_contract=collect_source_projection_state(model,precision)
    if bool(projection_contract["dora_magnitudes"])!=bool(getattr(config,"lora_use_dora",False)):
        raise ValueError("F32 request DoRA setting differs from its actual source Parameter roster")
    input_plan=observe_dense_input_edges(model,canonical,sequence_length=32,batch_size=int(config.batch_size),
        experimental_source_precision=precision)
    if (input_plan.tree!=("lookup",0)or len(input_plan.lookups)!=1
            or input_plan.lookups[0][0]!=canonical.mapping.embedding_path or input_plan.lookups[0][2]is not None):
        raise ValueError("Actual F32 prefix includes additional source operations; bind the complete source prefix module")
    outer_sha=_observe_plain_head(model,canonical)
    repeats=[]
    for layer in canonical.mapping.layers:
        attention=model.get_submodule(layer.attention_path)
        function=inspect.unwrap(type(attention).forward)
        if "ALL_ATTENTION_FUNCTIONS"not in inspect.getsource(function):
            raise ValueError("Actual source attention needs its modular bounded implementation port")
        eager=function.__globals__.get("eager_attention_forward")
        repeat=None if eager is None else eager.__globals__.get("repeat_kv")
        if canonical.architecture.kv_heads!=canonical.architecture.attention_heads and not inspect.isfunction(repeat):
            raise ValueError("Actual source GQA repeat/VJP callable is not represented")
        repeats.append(repeat)
    if len({id(value)for value in repeats})!=1:
        raise ValueError("Source F32 layers require their distinct original GQA repeat contracts")
    source_plan=plan_dense_source_precision(canonical,precision,rank=int(config.lora_r),
        batch_size=int(config.batch_size),sequence_length=int(config.max_length))
    stack=PrimitiveSelection("transformer_stack","dense_streamed_native_experimental",
        "public_qualification_pending",None,"explicit actual all-F32 bounded Source/Native integration candidate; no OriginalTT SDPA reference")
    plan=replace(source_plan.geometry_plan,selected_stack_backend="resident_exact",safe_fallback=False,
        selections=tuple(stack if row.primitive=="transformer_stack"else row for row in source_plan.geometry_plan.selections),
        admission_reason=stack.reason)
    choice=SourceFP32Selection(model,precision,canonical,plan,repeats[0],
        _rotary_owner(model,canonical.mapping.decoder_path),outer_sha,projection_contract)
    choice.validate();model._tt_source_fp32_selection=choice
    admission=public_resident_admission(config,plan,observed_source_precision=choice)
    if not admission.admitted:
        raise ValueError("Source F32 candidate retained the original public gate: "+admission.reason)
    report=ArchitectureInstallReport(canonical.architecture,canonical.mapping,plan,
        tuple(p.path for p in canonical.projections if p.logical_rank is not None),(),None,None,"resident_exact",None)
    return report,admission


def build_executor(model,*,plan,decoder_path,device,data_report,cache_root,runtime_source_hash,**unused):
    if (not isinstance(runtime_source_hash,str)or len(runtime_source_hash)!=64
            or any(c not in"0123456789abcdef"for c in runtime_source_hash)):
        raise ValueError("F32 Native factory requires its actual recorded runtime source SHA256")
    plan.require_admitted()
    choice=getattr(model,"_tt_source_fp32_selection",None)
    if not isinstance(choice,SourceFP32Selection)or choice.model is not model:
        raise ValueError("F32 Native factory lacks its actual validated source selection")
    choice.validate()
    if choice.plan!=plan or decoder_path!=choice.canonical.mapping.decoder_path:
        raise ValueError("F32 executor changed source geometry/decoder/optimizer identity")
    sequences=tuple(data_report["bucketing"]["planned_physical_sequence_buckets"])
    if sequences!=(plan.sequence_length,):
        raise ValueError("F32 candidate must prepare its actual selected source bucket before dynamic geometry reuse")
    from .dense_source_fp32_factory import build_source_fp32_training_engine,SourceNormHead,SOURCE_OUTER_CONTRACT
    from .dense_typed_state import typed_update_policy_bundle
    from .execution_runtime import ResidentCausalLMExecutor,_bundle_sha256
    from .execution_planner import ResidentQualification
    prepared=build_source_fp32_training_engine(model,input_module=model.get_input_embeddings(),
        output_module=SourceNormHead(None if choice.canonical.final_norm is None else
            model.get_submodule(choice.canonical.final_norm.path),model.get_output_embeddings()),
        rotary_module=choice.rotary,repeat_kv=choice.repeat_kv,batch_size=plan.batch_size,
        sequence_length=plan.sequence_length,device=device,descriptor_bundle=None,cache_root=cache_root,
        outer_source_contract=SOURCE_OUTER_CONTRACT)
    descriptor=typed_update_policy_bundle(cache_root,prepared.packed)
    qualification=ResidentQualification(semantic_fingerprint=plan.architecture.semantic_fingerprint,
        rank=plan.rank,batch_size=plan.batch_size,sequence_length=plan.sequence_length,
        target_signature=tuple(sorted((target.role,target.instances)for target in plan.lora_targets)),
        contract="source_float32_bounded_native_public_qualification_pending",
        source_bundle="tt_finetune.runtime.dense_training_engine",descriptor_bundle=str(descriptor),
        physical_sequence_length=plan.sequence_length)
    return ResidentCausalLMExecutor(plan=plan,qualification=qualification,packed=prepared.packed,
        edges=prepared.input_edges,engine=prepared.engine,model=model,
        packing_audit=dict(contract=CONTRACT,dense_adapter_abi=prepared.packed.abi_version,
            dense_state_regions=[vars(row)for row in prepared.packed.regions],
            dense_gradient_layout_sha256=prepared.packed.gradient_plan.sha256,
            dense_projection_scales=[(p.path,p.lora_scale)for p in prepared.canonical.projections],
            dense_source_fp32_identity=dict(contract=CONTRACT,source_dtype="torch.float32",
                outer_source_sha256=choice.outer_sha256,
                attention=[layer.owner.attention_scope.operation.contract.provenance()for layer in prepared.source_chain.layers],
                original_position_source=prepared.input_edges.positions.source_callable,
                original_position_aliases=prepared.input_edges.positions.aliases),
            source_fp32=prepared.input_edges.provenance(),outer_source_sha256=choice.outer_sha256,
            actual_source_projection_contract=prepared.projection_contract,
            global_norm_parameter_order=list(prepared.packed.norm_parameter_order),
            global_norm_scalar_order=list(prepared.packed.global_norm_scalar_order()),
            original_TT_FLOAT32_SDPA_reference="BLOCKED_UNSUPPORTED_DTYPE",production_acceptance=False),
        source_bundle_sha256=runtime_source_hash,descriptor_bundle_sha256=_bundle_sha256(descriptor),
        runtime_source_hash=runtime_source_hash)
