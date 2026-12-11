"""Internal streamed token-to-loss qualification; not public API acceptance.

Uses the public JSONL tokenizer/collator, existing decoder reference, causal-LM
edges and capturable AdamW. Comparisons are deliberately outside any timing
claim. A fixture run must not be represented as qualification of the real demo.
"""
import argparse
import json
from pathlib import Path

import tt_finetune  # noqa: F401
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

from blackhole_training.compare_tensor_bits import compare
from blackhole_training.qualify_streamed_activation_reference import Activation
from blackhole_training.qualify_streamed_layer_forward import reference
from blacksmith.datasets.torch.jsonl_causal.jsonl_causal_dataset import JSONLCausalDataset
from blacksmith.experiments.torch.qwen.configs import TrainingConfig
from tt_finetune.runtime.causal_lm import CausalLMHostEdges
from tt_finetune.runtime.packed_state import pack_transformer_stack
from tt_finetune.runtime.resident_training_ops import ResidentTrainingOps, _adamw_scalars, _adamw_schedule_steps
from tt_finetune.runtime.streamed_training_engine import StreamedTrainingEngine


def require_exact(comparisons, phase):
    failures = {k:v for k,v in comparisons.items() if not (v['exact'] and v['finite'])}
    if failures:
        raise AssertionError(f"{phase} differs: {list(failures)[:8]}")


def reference_parameter_names(model, logical_state, order):
    """Keep historical packed order explicit; optionally use framework order."""
    model_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if set(model_names) != set(logical_state) or len(model_names) != len(logical_state):
        raise ValueError("reference trainable topology differs from packed logical state")
    if order == "model":
        return model_names
    if order == "packed":
        return list(logical_state)
    raise ValueError("reference parameter order must be model or packed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='Qwen/Qwen3-1.7B')
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--descriptor-bundle', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sequence', type=int, default=320)
    buckets = parser.add_mutually_exclusive_group()
    buckets.add_argument('--sequence-buckets',type=int,nargs='+',
                        help='real physical buckets over one canonical native optimizer')
    buckets.add_argument('--auto-sequence-buckets',action='store_true',
                        help='derive the public dataset bucket plan, including rarely used buckets')
    parser.add_argument('--rank', type=int, default=32)
    parser.add_argument('--alpha', type=int, default=32)
    parser.add_argument('--ordinary-lora', action='store_true')
    parser.add_argument('--initial-adapter', type=Path,
                        help='local standard PEFT export; fresh optimizer, not checkpoint resume')
    parser.add_argument('--reference-parameter-order', choices=('packed','model'), default='packed',
                        help='explicit global clipping/optimizer iteration order for the reference')
    parser.add_argument('--steps', type=int, default=2)
    parser.add_argument('--candidate-only', action='store_true', help='smoke only, never exactness acceptance')
    parser.add_argument('--reference-only', action='store_true',
                        help='separate-process bounded oracle hashes only; never native acceptance')
    parser.add_argument('--failure-tensors', type=Path, help='save only mismatched state tensors for isolated diagnosis')
    parser.add_argument('--failure-tensors-only', action='store_true',
                        help='with --failure-tensors, omit per-step optimizer IR inspection; preserve normal execution boundaries')
    parser.add_argument('--capture-last-projection', type=Path,
                        help='diagnostic first-step saved down-projection operands, outside timing')
    parser.add_argument('--cache', type=Path, help='fresh diagnostic lowering cache, not executable reuse')
    parser.add_argument('--cpu-const-eval', type=int, choices=(0, 1),
                        help='diagnostic compiler constant-placement override; default preserves runtime policy')
    parser.add_argument('--reference-layer-recompute', action='store_true',
                        help='diagnostic host checkpoints and one-layer reference autograd replay; not timed execution')
    parser.add_argument('--public-data-settings', action='store_true',
                        help='match public automatic packing/bucketing rather than force diagnostic bucketing')
    parser.add_argument('--diagnostic-step-gc', action='store_true',
                        help='observe device memory and collect unreachable Python cycles after each exact step; not timed execution')
    parser.add_argument('--bounded-lifetimes', action='store_true',
                        help='release unused host model/captures and use existing public native edge boundaries; no changed arithmetic')
    parser.add_argument('--reference-offload-moments', action='store_true',
                        help='diagnostic only: host-store reference AdamW moments between synchronized updates; native optimizer unchanged')
    args = parser.parse_args()
    if args.reference_only and (args.candidate_only or not args.reference_layer_recompute
            or not args.bounded_lifetimes or args.reference_parameter_order != 'model'
            or args.reference_offload_moments or args.failure_tensors or args.failure_tensors_only
            or args.capture_last_projection or args.diagnostic_step_gc):
        parser.error('--reference-only requires bounded recompute/lifetimes, model parameter order, and no native diagnostic/candidate/offload flags')
    if args.reference_offload_moments and (args.candidate_only or
            not args.reference_layer_recompute or not args.bounded_lifetimes):
        parser.error('--reference-offload-moments requires bounded reference recompute/lifetimes and an exact non-candidate-only run')
    if args.failure_tensors_only and args.failure_tensors is None:
        parser.error('--failure-tensors-only requires --failure-tensors')
    if args.steps < 1 or args.sequence < 32 or args.sequence % 32:
        parser.error('positive steps and a tiled sequence are required')
    import torch_xla
    if args.cache:
        if args.cache.exists():
            parser.error('diagnostic cache must be a fresh directory')
        import torch_xla.runtime as xr
        xr.initialize_cache(str(args.cache.resolve()))
    from tt_finetune.runtime.custom_call_identity import install_native_semantic_identity
    install_native_semantic_identity()
    torch.set_num_threads(2)
    torch.manual_seed(3407)
    compile_options = dict(optimization_level=1, math_fidelity='hifi4', fp32_dest_acc_en=True)
    if args.cpu_const_eval is not None:
        compile_options['enable_const_eval_on_cpu'] = bool(args.cpu_const_eval)
    torch_xla.set_custom_compile_options(compile_options)
    config = TrainingConfig(model_name=args.model, train_file=str(args.dataset),
        max_length=4096, batch_size=1, dataset_format='chat', assistant_only_loss=True,
        dataset_truncation=False, dataset_packing=('auto' if args.public_data_settings else False),
        dataset_sequence_bucketing=('auto' if args.public_data_settings else True),
        dataset_sequence_buckets=(None if args.auto_sequence_buckets else
                                  args.sequence_buckets or [args.sequence,4096]), dataset_tokenization_workers=1,
        dataset_dataloader_workers=0, seed=3407)
    dataset = JSONLCausalDataset(config)
    data_report = dataset.pipeline_report()
    if args.auto_sequence_buckets:
        args.sequence_buckets = list(dataset.sequence_buckets)
    if max(data_report['bucketing']['planned_physical_sequence_buckets']) > args.sequence:
        parser.error('canonical --sequence must cover every observed physical dataset bucket')
    model = AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,local_files_only=True)
    initial_adapter = None
    if args.initial_adapter:
        from blackhole_training.streamed_qualification_inputs import load_initial_adapter
        model, initial_adapter = load_initial_adapter(model,args.initial_adapter,model_id=args.model,
            rank=args.rank,alpha=args.alpha,use_rslora=not args.ordinary_lora)
    else:
        model = get_peft_model(model,LoraConfig(r=args.rank,lora_alpha=args.alpha,
            use_rslora=not args.ordinary_lora,lora_dropout=0,target_modules='all-linear',
            bias='none',task_type='CAUSAL_LM')).to(torch.bfloat16)
    decoder = model.base_model.model.model
    width = decoder.layers[0].self_attn.q_proj.in_features
    with torch.no_grad():
        cosine,sine = decoder.rotary_emb(torch.zeros(1,args.sequence,width,dtype=torch.bfloat16),
                                         torch.arange(args.sequence).reshape(1,-1))
    packed = pack_transformer_stack(model,cosine=cosine,sine=sine,attention_mask=None,
        sequence_length=args.sequence,abi_version='streamed_v2')
    report = dict(scope='internal_streamed_training_not_public_acceptance', model=args.model,
        comparison_contract='byte_identical_with_finite_values',
        dataset=str(args.dataset.resolve()), rank=args.rank, alpha=args.alpha,
        use_rslora=not args.ordinary_lora, physical_sequence=args.sequence, context_ceiling=4096,
        layers=packed.shape.layers, candidate_only=args.candidate_only, steps=[], completed=False)
    report['reference_parameter_order'] = args.reference_parameter_order
    report['compile_options'] = compile_options
    report['reference_execution'] = ('host_checkpoint_layer_recompute' if args.reference_layer_recompute
                                     else 'retained_full_autograd')
    report['data_pipeline'] = data_report
    report['public_data_settings'] = args.public_data_settings
    report['bounded_lifetimes'] = args.bounded_lifetimes
    if args.reference_offload_moments:
        report['reference_moment_residency'] = dict(
            mode='host_between_synchronized_reference_updates',
            native_optimizer_unchanged=True, step_tensor_moved=False,
            moment_keys=['exp_avg','exp_avg_sq'], events=[])
    if args.diagnostic_step_gc:
        report['diagnostic_step_gc'] = []
    if initial_adapter is not None:
        from tt_finetune.worker import _tensor_digest
        report['initial_adapter'] = initial_adapter
        report['initial_adapter']['trainable_digest'] = _tensor_digest(torch,
            [(name,value) for name,value in model.named_parameters() if value.requires_grad])
        report['initial_adapter']['logical_parameter_hashes'] = ResidentTrainingOps._logical_hashes(
            {name:value.detach().cpu() for name,value in model.named_parameters() if value.requires_grad})
    if args.reference_only:
        from blackhole_training.streamed_reference_only import SCOPE, CONTRACT
        report.update(scope=SCOPE,comparison_contract=CONTRACT,reference_only=True,
                      native_training_steps_executed=0,reference_evolving_audit=[],
                      audit_provenance='Independent evolving bounded reference; shares native attention; no native trajectory compared')
    elif not args.candidate_only:
        report['safe_evolving_audit'] = []
        report['audit_provenance'] = ('CPU output hashes emitted only after all corresponding '
            'native/reference byte-exact and finite comparisons pass; no extra device captures')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    def record(stage):
        report['stage'] = stage
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(dict(stage=stage,completed_steps=len(report['steps']))),flush=True)
    record('construct_engine')
    device = torch_xla.device()
    rotary_embedding = decoder.rotary_emb
    if args.sequence_buckets:
        from tt_finetune.runtime.streamed_buckets import BucketedStreamedTrainingEngine
        def rotary_tables(sequence):
            with torch.no_grad():
                return rotary_embedding(torch.zeros(1,sequence,width,dtype=torch.bfloat16),
                                          torch.arange(sequence).reshape(1,-1))
        engine = BucketedStreamedTrainingEngine(packed,descriptor_bundle=args.descriptor_bundle,device=device,
            sequence_buckets=args.sequence_buckets,max_seq_length=4096,rotary_provider=rotary_tables)
        report['physical_sequence_buckets'] = list(engine.sequence_buckets)
    else:
        engine = StreamedTrainingEngine(packed,descriptor_bundle=args.descriptor_bundle,device=device)
    record('load_causal_edges')
    edges = CausalLMHostEdges.from_model(model).to(device)
    activation = torch.compile(Activation(),backend='tt',options={
        'tt_legacy_compile':True,'tt_use_aot_autograd':False,'tt_enable_torch_fx_fusion_pass':True})
    names = [r.parameter_name for r in packed.regions if r.parameter_name is not None]
    logical_state = packed.logical_state()
    reference_names = reference_parameter_names(model,logical_state,args.reference_parameter_order)
    report['reference_parameter_names'] = reference_names
    report['native_global_norm_parameter_order'] = list(packed.norm_parameter_order)
    report['native_global_norm_scalar_order'] = list(packed.global_norm_scalar_order())
    if args.bounded_lifetimes:
        # Frozen packed pages own the decoder weights; edges retain only the
        # host embedding needed for gathering. The bucket callback captures
        # the small rotary module, NOT the original full decoder/model.
        import gc
        import weakref
        model_ref, decoder_ref = weakref.ref(model), weakref.ref(decoder)
        del model, decoder
        report['host_model_release_collected_objects'] = gc.collect()
        report['host_model_release'] = dict(model_released=model_ref() is None,
                                           decoder_released=decoder_ref() is None)
    parameters = {n:torch.nn.Parameter(logical_state[n].clone().to(device)) for n in reference_names}
    optimizer = torch.optim.AdamW(list(parameters.values()),lr=2e-4,weight_decay=.01,
                                 betas=(.9,.999),eps=1e-8,capturable=True,foreach=False)
    if args.reference_only:
        from blackhole_training.streamed_reference_only import run_reference_only
        run_reference_only(args=args,dataset=dataset,engine=engine,packed=packed,edges=edges,
            parameters=parameters,optimizer=optimizer,device=device,report=report,record=record,
            reference=lambda owner,value: reference(owner,value,native_attention_backward=True,
                                                     activation=activation)['output'],
            synchronize=lambda: torch_xla.sync(wait=True))
        return
    reference_moments = None
    if args.reference_offload_moments:
        from blackhole_training.reference_moment_residency import ReferenceMomentResidency
        reference_moments = ReferenceMomentResidency(optimizer)
    schedule = _adamw_schedule_steps(args.steps,device=device)
    batches = iter(dataset.get_dataloader_for_epoch(0))
    epoch = 0
    for step in range(args.steps):
        try:
            batch = next(batches)
        except StopIteration:
            epoch += 1
            batches = iter(dataset.get_dataloader_for_epoch(epoch))
            batch = next(batches)
        sequence = int(batch['input_ids'].shape[1])
        admitted = args.sequence_buckets or [args.sequence]
        if tuple(batch['input_ids'].shape) != (1,sequence) or sequence not in admitted:
            raise ValueError('selected dataset bucket differs from this executable; no implicit repadding permitted')
        labels = batch['labels'].to(device)
        initial = edges.embed_host(batch['input_ids']).to(device)
        record(f'step_{step+1}_native_forward')
        hidden = engine.forward_hidden(initial)
        loss,top = edges.loss_and_top_gradient(hidden,labels,loss_contract='public_logits')
        if args.bounded_lifetimes:
            # Exact same edge materialization used by ResidentTrainingOps.
            # Keeping original lazy wrappers can retain historical head IR.
            loss,top = engine.canonicalize_device_tensors(loss,top)
        torch_xla.sync(wait=True)
        actual_loss = loss.cpu()
        projection_capture = None
        native_layer_outputs = None
        if args.capture_last_projection and step == 0:
            native_layer_outputs = [layer._backward_state[0]['output'].cpu()
                                    for layer in engine.chain.layers]
            owner = engine.chain.layers[-1]
            saved = owner._backward_state[0]
            projection_capture = dict(shape=owner.shape,
                expected={k:saved[k].cpu() for k in ('product','down_h')},
                trainables={k:owner.state.trainable[k].cpu() for k in ('down_a','down_b')},
                output_gradients={'down':top.reshape(sequence,width).cpu()})
        record(f'step_{step+1}_native_backward')
        raw,_ = engine.backward_raw(initial,top)
        raw_host = packed.logical_gradients(raw.cpu())
        if args.bounded_lifetimes:
            # Native backward has consumed these values. Only CPU loss and
            # gradient captures are needed beside the separate reference.
            del loss, top, hidden, _
        comparisons = {'raw_gradients':{},'clipped_gradients':{},'parameters':{},'first_moment':{},'second_moment':{}}
        row = dict(step=step+1,epoch=epoch,loss=float(actual_loss),physical_tokens=batch['input_ids'].numel(),
            useful_tokens=int(batch['attention_mask'].sum()),supervised_tokens=int((batch['labels'][:,1:]!=-100).sum()),
            selected_sequence_bucket=sequence,worker_input_shape=list(batch['input_ids'].shape),
            native_sequence_bucket=engine.chain.packed.shape.sequence_length,comparisons=comparisons)
        report['steps'].append(row)
        from blackhole_training.streamed_qualification_inputs import gradient_activity
        row['raw_gradient_activity'] = gradient_activity(raw_host)
        if not args.candidate_only:
            record(f'step_{step+1}_reference_forward_backward')
            optimizer.zero_grad(set_to_none=True)
            def observe_reference_output(index, value):
                if native_layer_outputs is not None:
                    row.setdefault('forward_outputs',{})[str(index)] = compare(
                        native_layer_outputs[index],value)
            if args.reference_layer_recompute:
                from blackhole_training.bounded_training_reference import bounded_reference_backward
                reference_loss = bounded_reference_backward(
                    layers=engine.chain.layers, initial=initial, parameters=parameters,
                    regions=packed.regions, edges=edges, labels=labels,
                    reference=lambda owner,value: reference(owner,value,native_attention_backward=True,
                                                              activation=activation)['output'],
                    synchronize=lambda: torch_xla.sync(wait=True),
                    observe_output=observe_reference_output)
            else:
                expected = initial.cpu().clone().to(device).reshape(sequence,width).requires_grad_(True)
                for index,owner in enumerate(engine.chain.layers):
                    original = owner.state.trainable
                    owner.state.trainable = {r.short_name:parameters[r.parameter_name] for r in packed.regions
                        if r.layer==index and r.parameter_name is not None}
                    try:
                        expected = reference(owner,expected,native_attention_backward=True,activation=activation)['output']
                    finally:
                        owner.state.trainable = original
                    torch_xla.sync(wait=True)
                    if native_layer_outputs is not None:
                        observe_reference_output(index,expected.detach().cpu())
                logits = F.linear(edges.final_norm(expected.reshape(1,sequence,width)),edges.lm_head_weight)
                reference_loss = F.cross_entropy(logits[:,:-1].reshape(-1,edges.vocabulary_size),labels[:,1:].reshape(-1),ignore_index=-100)
                reference_loss.backward()
                torch_xla.sync(wait=True)
            row['loss_comparison'] = compare(actual_loss,reference_loss.cpu())
            comparisons['raw_gradients'] = {n:compare(raw_host[n],parameters[n].grad.cpu()) for n in names}
            if projection_capture is not None:
                down_b_name = next(r.parameter_name for r in packed.regions
                    if r.layer == packed.shape.layers-1 and r.short_name == 'down_b')
                projection_capture.update(native_db=raw_host[down_b_name],
                    reference_db=parameters[down_b_name].grad.cpu())
                torch.save(projection_capture,args.capture_last_projection)
            record(f'step_{step+1}_raw_compared')
            if args.failure_tensors and any(not value['exact'] for value in comparisons['raw_gradients'].values()):
                torch.save(dict(step=step+1,phase='raw_gradients',raw_gradients=raw_host,
                    reference_raw={n:parameters[n].grad.cpu() for n in names},
                    current_parameters=packed.logical_state(engine.optimizer_state.cpu()[:packed.trainable_pages.shape[0]])),
                    args.failure_tensors)
            require_exact({'loss':row['loss_comparison'],**comparisons['raw_gradients']},'loss/raw gradients')
            torch.nn.utils.clip_grad_norm_(list(parameters.values()),max_norm=1.0,foreach=False)
            torch_xla.sync(wait=True)
            reference_clipped = {n:parameters[n].grad.cpu() for n in names}
            if reference_moments is not None and step:
                # Loss/backward and clipping have already synchronized. Restore
                # only the independent oracle's moments before its SAME update.
                reference_moments.restore()
            optimizer.step()
            if args.failure_tensors and not args.failure_tensors_only:
                import torch_xla.core.xla_model as xm
                args.output.with_name(args.output.stem+f'_optimizer_{step+1}.stablehlo.mlir').write_text(
                    xm.get_stablehlo([*parameters.values(),*[optimizer.state[p][key] for p in parameters.values()
                        for key in ('exp_avg','exp_avg_sq')]]))
            torch_xla.sync(wait=True)
        record(f'step_{step+1}_native_clip_adamw')
        scalars = _adamw_scalars(step=schedule[step],learning_rate=2e-4,beta1=.9,beta2=.999,
                                epsilon=1e-8,weight_decay=.01,device=device)
        state = engine.clip_adamw(raw,scalars).cpu()
        rows = packed.trainable_pages.shape[0]
        if not args.candidate_only:
            clipped = packed.logical_gradients(engine.clipped_gradient_output.cpu())
            comparisons['clipped_gradients'] = {n:compare(clipped[n],reference_clipped[n]) for n in names}
            failures = {}
            for index,(field,key) in enumerate((('parameters',None),('first_moment','exp_avg'),('second_moment','exp_avg_sq'))):
                actual = packed.logical_state(state[index*rows:(index+1)*rows])
                expected_state = {n:(parameters[n] if key is None else optimizer.state[parameters[n]][key]).detach().cpu() for n in names}
                comparisons[field] = {n:compare(actual[n],expected_state[n]) for n in names}
                for n in names:
                    if not comparisons[field][n]['exact']:
                        failures[field+':'+n] = dict(actual=actual[n],expected=expected_state[n],gradient=reference_clipped[n])
            clip_failed = any(not value['exact'] for value in comparisons['clipped_gradients'].values())
            if (failures or clip_failed) and args.failure_tensors:
                torch.save(dict(step=step+1,failures=failures,raw_gradients=raw_host,
                    native_clipped=clipped,reference_clipped=reference_clipped,
                    packed_shape=packed.shape,regions=packed.regions,
                    gradient_plan=packed.gradient_plan),args.failure_tensors)
            record(f'step_{step+1}_updated_state_compared')
            for field,values in comparisons.items():
                require_exact(values,field)
            audit = dict(step=step+1,loss=ResidentTrainingOps._tensor_hash(actual_loss),
                         loss_value=float(actual_loss),
                         raw_gradients=ResidentTrainingOps._logical_hashes(raw_host),
                         clipped_gradients=ResidentTrainingOps._logical_hashes(clipped))
            for index,field in enumerate(('parameters','first_moment','second_moment')):
                audit[field] = ResidentTrainingOps._logical_hashes(
                    packed.logical_state(state[index*rows:(index+1)*rows]))
            report['safe_evolving_audit'].append(audit)
        if not torch.isfinite(actual_loss).all() or not torch.isfinite(state).all():
            raise FloatingPointError('nonfinite evolving training state')
        if reference_moments is not None:
            # Both updates and all CPU comparisons are complete. Native packed
            # state, reference parameters/gradients and capturable step stay put.
            report['reference_moment_residency']['events'].append(
                dict(step=step+1, **reference_moments.evict()))
        if args.diagnostic_step_gc:
            import gc
            import torch_xla.core.xla_model as xm
            def memory_snapshot():
                try:
                    return dict(xm.get_memory_info(device))
                except Exception as error:
                    return dict(unavailable=f'{type(error).__name__}: {error}')
            before = memory_snapshot()
            collected = gc.collect()
            report['diagnostic_step_gc'].append(dict(step=step+1,before=before,
                collected_objects=collected,after=memory_snapshot()))
        if args.bounded_lifetimes:
            del raw, raw_host, state, actual_loss
            if not args.candidate_only:
                del clipped, reference_clipped, actual, expected_state
        record(f'step_{step+1}_complete')
    report['completed'] = True
    record('complete')


if __name__ == '__main__':
    main()
