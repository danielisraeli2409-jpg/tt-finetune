"""Public-loop-compatible construction of the experimentally streamed engine.

This factory is not default admission. The caller must select it explicitly
and qualify the public workflow; numerical owners remain the existing ones.
"""
from .physical_memory_policy import (allocator_driven_public_training, estimated_memory_rejected, memory_contract_valid)
from types import SimpleNamespace
import os

import torch

from .causal_lm import CausalLMHostEdges
from .descriptor_cache import resolve_descriptor_bundle
from .execution_planner import ResidentQualification
from .execution_runtime import ResidentCausalLMExecutor, _bundle_sha256, _rotary_owner
from .packed_state import pack_transformer_stack
from .streamed_buckets import BucketedStreamedTrainingEngine
from .physical_geometry import SequenceGeometry


def streamed_data_geometry(report, *, context_ceiling, pad_to_multiple_of=1):
    """Choose the stable optimizer ABI from actual planned physical buckets."""
    bucketing = report.get("bucketing",{})
    declared = tuple(bucketing.get("boundaries",()))
    observed = tuple(bucketing.get("planned_physical_sequence_buckets",()))
    physical_ceiling=SequenceGeometry(context_ceiling, pad_to_multiple_of).physical_sequence_length
    if any(isinstance(s,bool) or not isinstance(s,int) or s <= 0 or s % 32 or s > physical_ceiling
           for s in (*declared,*observed)):
        raise ValueError("streamed data buckets must be tiled and fit the context ceiling")
    declared,observed = tuple(sorted(set(declared))),tuple(sorted(set(observed)))
    if not declared or not observed or not set(observed).issubset(declared):
        raise ValueError("streamed execution requires the dataset's actual physical bucket plan")
    return declared,max(observed)


def build_streamed_executor(model, *, plan, decoder_path, device, data_report,
                            cache_root, runtime_source_hash, require_memory_contract=False,
                            memory_physical_sequences=None, memory_tail_geometries=None,
                            reference_attention_backend='auto',
                            reference_query_chunk_tokens=128,frozen_rotary_compile_options=None,
                            expected_numerical_contract=None, frozen_host_placement_reserve_bytes=None,
                            gradient_accumulation_steps=1, scheduled_optimizer=False):
    if type(require_memory_contract) is not bool:
        raise ValueError("streamed memory contract selection must be boolean")
    if (type(gradient_accumulation_steps) is not int or gradient_accumulation_steps < 1
            or gradient_accumulation_steps > 1 and not require_memory_contract):
        raise ValueError("Streamed accumulation requires its explicit pre-upload memory contract")
    if type(scheduled_optimizer) is not bool or (scheduled_optimizer and not require_memory_contract):
        raise ValueError("Scheduled AdamW requires its explicit streamed memory contract")
    # Batch storage is owned here even when an older public caller does not
    # request the optional flag. Always validate actual packing before upload.
    require_memory_contract = require_memory_contract or getattr(plan,'batch_size',1) != 1
    if expected_numerical_contract is not None:
        from .streamed_compiled_replay import is_original_compiled_contract
        if not require_memory_contract or not is_original_compiled_contract(expected_numerical_contract):
            raise ValueError('expected streamed numerical contract requires explicit represented memory admission')
    if (not isinstance(runtime_source_hash,str) or len(runtime_source_hash) != 64
        or any(c not in "0123456789abcdef" for c in runtime_source_hash)):
        raise ValueError("streamed executor requires a recorded runtime source SHA256")
    plan.require_admitted()
    sequence_geometry=plan.sequence_geometry
    if plan.batch_size != 1 and os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto') != 'original_tt':
        raise ValueError("streamed batches require explicit Original-TT and actual preupload memory admission")
    if next(model.parameters()).device.type != "cpu":
        raise ValueError("streamed executor must pack the model before device transfer")
    buckets,initial_sequence = streamed_data_geometry(data_report,context_ceiling=plan.sequence_length,
        pad_to_multiple_of=sequence_geometry.pad_to_multiple_of)
    observed_sequences=(data_report['bucketing']['planned_physical_sequence_buckets']
        if memory_physical_sequences is None else memory_physical_sequences)
    numerical_family=os.environ.get('TT_FINETUNE_STREAMED_NUMERICAL_FAMILY','auto')
    from .streamed_compiled_replay import select_streamed_numerical_contract,original_attention_family_for_plan
    reference_options=({'reference_attention_family':original_attention_family_for_plan(plan,
        requested_backend=reference_attention_backend),'reference_query_chunk_tokens':reference_query_chunk_tokens}
        if numerical_family == 'original_tt' else {})
    model.to(dtype=torch.bfloat16)
    from tt_finetune.architecture import map_model
    from .streamed_position_observation import bind_streamed_model_positions
    # The probe observes actual tokenized buckets and stops before SDPA scores.
    positions = bind_streamed_model_positions(model,map_model(model),
        head_dimension=plan.architecture.head_dimension,
        rotary_dimension=plan.architecture.rope.rotary_dimension,
        physical_sequences=data_report['bucketing']['planned_physical_sequence_buckets'],
        initial_sequence=initial_sequence)
    rotary = _rotary_owner(model,decoder_path)
    def rotary_tables(sequence):
        with torch.no_grad():
            hidden = torch.zeros(1,sequence,plan.architecture.hidden_size,dtype=torch.bfloat16)
            positions = torch.arange(sequence).reshape(1,-1)
            values = tuple(v.detach().cpu().contiguous() for v in rotary(hidden,positions))
            rotary_dimension = plan.architecture.rope.rotary_dimension
            if rotary_dimension != plan.architecture.head_dimension:
                import torch.nn.functional as F
                if any(v.shape[-1] != rotary_dimension for v in values):
                    raise ValueError("partial rotary provider disagrees with observed descriptor")
                values = tuple(F.pad(v,(0,plan.architecture.head_dimension-rotary_dimension)) for v in values)
            return values
    frozen_rotary_audit={}
    materialize_frozen_rotary=False
    observed_rotary_tables=rotary_tables
    if (reference_options.get('reference_attention_family')=='safe_streamed'
            and any(contract.mode=='split_half_rope' for contract in positions)):
        from .dense_compiled_rotary import compiled_bf16_scalar_rotary_provider
        if plan.architecture.rope.rotary_dimension!=plan.architecture.head_dimension:
            raise ValueError('compiled BF16 scalar rotary requires observed full-width split-half positions')
        if torch.device(device).type=='xla':
            from .compiled_bf16_rotary_materialization import requires_tt_rotary_materialization
            materialize_frozen_rotary=requires_tt_rotary_materialization(frozen_rotary_compile_options)
            frozen_rotary_audit['streamed_frozen_rotary_compile_contract']=dict(
                selected_worker_options=dict(frozen_rotary_compile_options),
                CPU_constant_evaluation_enabled=not materialize_frozen_rotary,
                selected_producer=('actual_TT_module' if materialize_frozen_rotary else 'historical_scalar_libm'),
                no_model_or_sequence_dispatch=True,no_precision_option_change=True)
        if not materialize_frozen_rotary:
            rotary_tables=compiled_bf16_scalar_rotary_provider(rotary,rotary_tables,
                head_dimension=plan.architecture.head_dimension,sequence_buckets=observed_sequences)
            frozen_rotary_audit['streamed_frozen_rotary_factory']=rotary_tables.compiled_frozen_rotary_provenance
    cosine,sine = rotary_tables(initial_sequence)
    from .host_frozen_storage import FrozenHostStorage
    from pathlib import Path
    storage_options = {}
    if frozen_host_placement_reserve_bytes is not None:
        storage_options["reserve_bytes"] = frozen_host_placement_reserve_bytes
    host_storage = FrozenHostStorage(Path(cache_root)/'host_frozen_pages', **storage_options)
    packed = pack_transformer_stack(model,cosine=cosine,sine=sine,attention_mask=None,
        batch_size=plan.batch_size,sequence_length=initial_sequence,logical_rank=plan.rank,
        physical_rank=plan.physical_rank,abi_version="streamed_v2",
        rotary_dimension=(None if plan.architecture.rope.rotary_dimension == plan.architecture.head_dimension
                          else plan.architecture.rope.rotary_dimension),
        frozen_host_allocator=host_storage.allocate,position_contracts=positions)
    numerical=select_streamed_numerical_contract(packed,device=device,physical_sequences=observed_sequences,
        **({'numerical_family':numerical_family} if numerical_family != 'auto' else {}),**reference_options)
    if expected_numerical_contract is not None and numerical.contract!=expected_numerical_contract:
        raise ValueError('actual streamed numerical contract differs from public memory prediction; '
            'refuse stale service/owner reservation before upload: '
            f'expected {expected_numerical_contract!r}, selected {numerical.contract!r}')
    logical = packed.logical_state()
    parameters = dict(model.named_parameters())
    equal = {name:torch.equal(value.contiguous().view(torch.uint8),
        parameters[name].detach().cpu().contiguous().view(torch.uint8)) for name,value in logical.items()}
    if not equal or not all(equal.values()):
        raise RuntimeError("streamed packing changed logical adapter bytes")
    memory_audit = {}
    from .public_bf16_nll_storage import POLICY_ENV,HANDOFF_POLICY,BATCHED_WORD_HANDOFF_POLICY
    from .public_training_memory_policy import selected_streamed_loss_policy
    requested_loss_policy=selected_streamed_loss_policy(os.environ.get(POLICY_ENV,''))
    selected_replay_loss_policy=HANDOFF_POLICY if requested_loss_policy==HANDOFF_POLICY else ''
    selected_batched_loss_policy=BATCHED_WORD_HANDOFF_POLICY if requested_loss_policy==BATCHED_WORD_HANDOFF_POLICY else ''
    if (selected_replay_loss_policy or selected_batched_loss_policy) and not (require_memory_contract or materialize_frozen_rotary):
        raise ValueError('selected replay loss requires actual preupload streamed memory admission')
    if selected_batched_loss_policy:
        from .streamed_compiled_replay import SAFE_STREAMED_CONTRACT,HEAD_RMS_SAFE_STREAMED_CONTRACT
        if numerical.contract not in (SAFE_STREAMED_CONTRACT,HEAD_RMS_SAFE_STREAMED_CONTRACT):
            raise ValueError('raw batched loss memory requires the actual represented original TT replay before upload')
    public_nll_binding=None
    resource_admission = None
    # This initializer owns TT allocations even when an older public caller
    # does not request the optional streamed-memory contract. It must perform
    # actual-packing admission itself, never skip the guard or require a
    # harness-only flag to make an otherwise admitted public path executable.
    if require_memory_contract or materialize_frozen_rotary:
        from .streamed_memory import StreamedStorageGeometry
        from .streamed_memory_admission import (
            cached_tail_geometry_reserve, estimate_streamed_memory, select_streamed_causal_edge_storage,
        )

        storage = StreamedStorageGeometry.from_packed(packed)
        if storage.norm_kind != "rms_norm":
            raise ValueError("actual streamed packing does not match the admitted RMS memory owner")
        embedding = model.get_input_embeddings().weight
        head = model.get_output_embeddings().weight
        vocabulary = plan.architecture.vocabulary_size
        if any(tuple(t.shape) != (vocabulary, storage.hidden_features)
                or t.dtype != torch.bfloat16 or t.device.type != "cpu" for t in (embedding, head)):
            raise ValueError("actual causal edges disagree with native DRAM reservation")
        tied = embedding.untyped_storage().data_ptr() == head.untyped_storage().data_ptr()
        observed = (data_report["bucketing"]["planned_physical_sequence_buckets"]
            if memory_physical_sequences is None else memory_physical_sequences)
        if (not observed or any(type(s) is not int or s <= 0 or s % 32 or s not in buckets for s in observed)
                or initial_sequence not in observed
                or not set(data_report["bucketing"]["planned_physical_sequence_buckets"]).issubset(observed)):
            raise ValueError("native memory reservation requires all actual train/eval physical buckets")
        reserved_sequences = set(observed)
        history = []
        admitted_tails = None if memory_tail_geometries is None else set(memory_tail_geometries)
        if admitted_tails is not None and any(sequence not in observed for _, sequence in admitted_tails):
            raise ValueError("Smaller streamed geometry has no admitted physical sequence")
        reserved_tail_geometries = set(admitted_tails or ())

        def check_resource(sequence,*,batch_size=None):
            from dataclasses import replace
            from .streamed_compiled_replay import represented_shape,bounded_streamed_batch_contract,streamed_numerical_memory_selection
            actual_batch=storage.batch_size if batch_size is None else batch_size
            if type(actual_batch) is not int or not 0<actual_batch<=storage.batch_size:
                raise ValueError('actual streamed resource geometry changed its configured batch')
            proposed_tails = set(reserved_tail_geometries)
            if actual_batch != storage.batch_size:
                if admitted_tails is not None and (actual_batch, sequence) not in admitted_tails:
                    raise ValueError("Actual smaller streamed geometry was not admitted")
                proposed_tails.add((actual_batch, sequence))
            for batch,tokens in proposed_tails:
                shape=replace(packed.shape,batch_size=batch,sequence_length=tokens)
                if numerical.contract is not None and not represented_shape(shape,contract=numerical.contract,
                        allow_wide_rank=True,allow_tiled_sequence=True,allow_nonunit_scale=True,allow_partial_targets=True,
                        allow_batch=batch==1 or bounded_streamed_batch_contract(numerical.contract)):
                    raise ValueError('tail geometry has no represented streamed numerical owner')
            tail_reserve = cached_tail_geometry_reserve(storage, proposed_tails,
                vocabulary_size=vocabulary, embedding_head_tied=tied,
                public_loss_contract='public_logits' if numerical.contract is not None else None,
                public_loss_policy=selected_replay_loss_policy, batched_loss_policy=selected_batched_loss_policy,
                layerwise_local_replay=getattr(numerical,'layerwise_local_replay',False),
                replay_memory_schedule=getattr(numerical,'replay_memory_schedule',None))
            proposed = reserved_sequences | {sequence}
            reservations=(tuple((s, streamed_numerical_memory_selection(replace(storage,sequence_length=s),
                numerical.contract,(s,),numerical_family='original_tt',base_has_bias=packed.shape.has_bias,
                reference_query_chunk_tokens=reference_query_chunk_tokens).additional_reserved_bytes) for s in sorted(proposed))
                if numerical.contract is not None else ())
            estimate = estimate_streamed_memory(storage, physical_sequences=tuple(sorted(proposed)),
                vocabulary_size=vocabulary, embedding_head_tied=tied, geometry_observed=True,
                additional_reserved_bytes=sum(size for _, size in reservations),
                bucket_replay_reservations=reservations,
                layerwise_local_replay=getattr(numerical,'layerwise_local_replay',False),
                replay_memory_schedule=getattr(numerical,'replay_memory_schedule',None),
                public_loss_policy=selected_replay_loss_policy,
                batched_loss_policy=selected_batched_loss_policy,
                public_loss_contract=('public_logits' if numerical.contract is not None else None),
                geometry_cache_reserve_bytes=tail_reserve,
                gradient_accumulation_steps=gradient_accumulation_steps, scheduled_optimizer=scheduled_optimizer)
            estimate = select_streamed_causal_edge_storage(estimate, numerical.contract)
            estimate.require_admitted()
            if gradient_accumulation_steps > 1 or scheduled_optimizer:
                from .memory_planner import P150A_GUARDED_DRAM_BYTES
                if estimate.estimated_peak_bytes > P150A_GUARDED_DRAM_BYTES:
                    from ..errors import TTOutOfMemoryError
                    raise TTOutOfMemoryError("Observed streamed optimizer workspace exceeds guarded DRAM")
            def commit():
                if public_nll_binding is not None:
                    from .public_bf16_nll_replay_memory import require_bound_streamed_replay_loss_memory
                    require_bound_streamed_replay_loss_memory(estimate.to_dict(),public_nll_binding)
                    if selected_batched_loss_policy:
                        from .public_bf16_nll_batched_memory import require_bound_batched_replay_loss_memory
                        require_bound_batched_replay_loss_memory(estimate.to_dict(),public_nll_binding)
                if not history or history[-1]["physical_sequences"] != list(sorted(proposed)) or history[-1]["geometry_cache_reserve_bytes"] != tail_reserve:
                    history.append(estimate.to_dict())
                reserved_sequences.update(proposed)
                reserved_tail_geometries.update(proposed_tails)
            return commit

        # Metadata-only, BEFORE descriptor construction or ANY native upload.
        check_resource(initial_sequence)()
        resource_admission = check_resource
        memory_audit["streamed_memory_admission"] = dict(
            initial=history[0], bucket_admission_history=history,
            gate="actual_cpu_packing_before_device_upload", fallback_allowed=False)
    if materialize_frozen_rotary:
        from .compiled_bf16_rotary_materialization import (
            compiled_bf16_tt_rotary_provider,rotary_materialization_reserve)
        startup=rotary_materialization_reserve(head_dimension=plan.architecture.head_dimension,
            hidden_features=plan.architecture.hidden_size,sequence_buckets=observed_sequences)
        admitted=memory_audit['streamed_memory_admission']['initial']
        peak=max(admitted['estimated_peak_bytes'],startup)
        if estimated_memory_rejected(peak,admitted['guarded_dram_bytes']):
            from tt_finetune.errors import TTOutOfMemoryError
            raise TTOutOfMemoryError('frozen TT rotary initialization exceeds the guarded DRAM estimate; not physical-capacity proof')
        memory_audit['streamed_rotary_initialization']=dict(source_derived_reserve_bytes=startup,
            mutually_exclusive_with_decoder_upload_and_training=True,estimated_phase_max_bytes=peak,
            guarded_dram_bytes=admitted['guarded_dram_bytes'],physical_peak_proven=False)
        rotary_tables=compiled_bf16_tt_rotary_provider(rotary,observed_rotary_tables,device=device,
            head_dimension=plan.architecture.head_dimension,hidden_features=plan.architecture.hidden_size,
            sequence_buckets=observed_sequences)
        from .streamed_buckets import streamed_bucket_view
        cosine,sine=rotary_tables(initial_sequence)
        packed=streamed_bucket_view(packed,sequence_length=initial_sequence,cosine=cosine,sine=sine)
        frozen_rotary_audit['streamed_frozen_rotary_factory']=rotary_tables.compiled_frozen_rotary_provenance
    elif torch.device(device).type == "xla":
        # Component discovery must also run for causal packets whose rotary
        # constants did not require a device producer. Keep this before upload.
        from .worker_fences import current_observer
        observer = current_observer()
        if observer is not None:
            from .segmented_resident_engine import _device_data_leaves

            def ready(*values):
                return _device_data_leaves(tuple(values), allow_materialized_aliases=True)

            observer.prepare_kv_topology(device, ready)
    geometry = SimpleNamespace(admitted=True,
        optimizer_state_rows=packed.trainable_pages.shape[0],
        optimizer_gradient_prefix_pages=packed.gradient_plan.scratch_pages,
        optimizer_gradient_pages=packed.shape.layers*packed.gradient_plan.layer_gradient_pages)
    descriptor = resolve_descriptor_bundle(cache_root,geometry,generate=True)
    public_memory = memory_audit.get('streamed_memory_admission', {}).get('initial', {})
    engine = BucketedStreamedTrainingEngine(packed,descriptor_bundle=descriptor,device=device,
        sequence_buckets=buckets,max_seq_length=sequence_geometry.physical_sequence_length,rotary_provider=rotary_tables,
        resource_admission=resource_admission,
        **({'share_bucket_trainables':True} if public_memory.get('shared_bucket_trainable_bank') else {}),
        **({'numerical_contract':numerical.contract} if numerical.contract is not None else {}))
    from .adamw_template_storage import selected_compact_adamw_templates
    if selected_compact_adamw_templates():
        from .streamed_memory import StreamedStorageGeometry
        memory_audit['streamed_packed_update_workspace']=StreamedStorageGeometry.from_packed(packed).packed_update_workspace().bind_owner(engine.update_engine)
        memory_audit['adamw_template_storage']=dict(engine.update_engine.adamw_template_storage)
    if public_memory.get('initial_state_rotation'):
        engine.bind_initial_state_rotation()
    if sequence_geometry.padding:
        engine.logical_sequence_ceiling=sequence_geometry.logical_sequence_length
        engine.sequence_padding_multiple = sequence_geometry.pad_to_multiple_of
    host_lookup_only = memory_audit.get('streamed_memory_admission', {}).get('initial', {}).get(
        'host_lookup_only_causal_edges', False)
    if host_lookup_only:
        edges = CausalLMHostEdges.from_model(model, host_lookup_only=True).to(device, host_lookup_only=True)
    else:
        edges = CausalLMHostEdges.from_model(model).to(device)
    from .public_bf16_nll_storage import configure_public_bf16_nll_storage
    public_nll_binding=configure_public_bf16_nll_storage(edges,engine,
        batch_size=plan.batch_size,sequence_buckets=buckets,policy=requested_loss_policy)
    if selected_replay_loss_policy:
        from .public_bf16_nll_replay_memory import require_bound_streamed_replay_loss_memory
        require_bound_streamed_replay_loss_memory(memory_audit['streamed_memory_admission']['initial'],public_nll_binding)
    if selected_batched_loss_policy:
        from .public_bf16_nll_batched_memory import require_bound_batched_replay_loss_memory
        require_bound_batched_replay_loss_memory(memory_audit['streamed_memory_admission']['initial'],public_nll_binding)
    if public_nll_binding is not None:
        memory_audit['dense_public_bf16_nll_storage']=public_nll_binding.provenance()
        memory_audit['dense_public_bf16_nll_storage_identity']=public_nll_binding.checkpoint_identity()
    qualification = ResidentQualification(
        semantic_fingerprint=plan.architecture.semantic_fingerprint,rank=plan.rank,batch_size=plan.batch_size,
        sequence_length=plan.sequence_length,
        target_signature=tuple(sorted((t.role,t.instances) for t in plan.lora_targets)),
        contract="streamed_native_public_qualification_pending",
        source_bundle="tt_finetune.runtime.streamed_training_engine",descriptor_bundle=str(descriptor),
        physical_sequence_length=initial_sequence)
    position_audit = ({'streamed_position_semantics':
        [contract.provenance() for contract in packed.position_contracts]}
        if packed.position_contracts else {})
    return ResidentCausalLMExecutor(plan=plan,qualification=qualification,packed=packed,edges=edges,
        engine=engine,model=model,packing_audit=dict(all_exact=True,exact_tensors=len(equal),
            total_tensors=len(equal),contract="logical_peft_to_streamed_pages_byte_exact",
            frozen_host_storage=host_storage.provenance(),
            global_norm_parameter_order=list(packed.norm_parameter_order),
            global_norm_scalar_order=list(packed.global_norm_scalar_order()),
            **(dict(logical_physical_sequence=sequence_geometry.to_dict()) if sequence_geometry.padding else {}),
            **({'streamed_numerical_contract':numerical.provenance()}
                if numerical.contract is not None or numerical.requested_family != 'auto' else {}),
            **position_audit,**memory_audit,**frozen_rotary_audit),
        source_bundle_sha256=runtime_source_hash,descriptor_bundle_sha256=_bundle_sha256(descriptor),
        runtime_source_hash=runtime_source_hash)
