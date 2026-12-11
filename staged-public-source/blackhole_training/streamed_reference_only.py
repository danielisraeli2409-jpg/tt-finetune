"""Sequential-process oracle evidence. Completion is NOT native acceptance.

Uses the same bounded replay, clipping order and capturable AdamW as the paired
qualifier. Native layer owners provide frozen state and attention; no native
training forward/backward/optimizer update is performed here. A separate native
trajectory must be joined in full before making an exactness claim.
"""
import math
import re

from blackhole_training.summarize_streamed_training import FIELDS

SCOPE = 'reference_only_evolving_oracle_not_native_acceptance'
CONTRACT = 'finite_typed_tensor_hashes_requires_separate_native_join'


def reference_step(*, layers, initial, parameters, regions, edges, labels,
                   reference, synchronize, optimizer, step):
    """One unchanged reference update; retain only host evidence on return."""
    # Summary/qualification coordinators need only JSON and must not retain
    # Torch/runtime imports beside the actual silicon worker on bounded hosts.
    import torch
    from blackhole_training.bounded_training_reference import bounded_reference_backward
    from tt_finetune.runtime.resident_training_ops import ResidentTrainingOps

    optimizer.zero_grad(set_to_none=True)
    loss = bounded_reference_backward(layers=layers, initial=initial,
        parameters=parameters, regions=regions, edges=edges, labels=labels,
        reference=reference, synchronize=synchronize)
    raw = {n:p.grad.detach().cpu().clone() for n,p in parameters.items()}
    torch.nn.utils.clip_grad_norm_(list(parameters.values()), max_norm=1.0, foreach=False)
    synchronize()
    clipped = {n:p.grad.detach().cpu().clone() for n,p in parameters.items()}
    optimizer.step()
    synchronize()
    fields = dict(raw_gradients=raw, clipped_gradients=clipped)
    for field,key in (('parameters',None), ('first_moment','exp_avg'), ('second_moment','exp_avg_sq')):
        fields[field] = {n:(p if key is None else optimizer.state[p][key]).detach().cpu()
                         for n,p in parameters.items()}
    if not bool(torch.isfinite(loss).all()) or any(
            not bool(torch.isfinite(v).all()) for values in fields.values() for v in values.values()):
        raise FloatingPointError('nonfinite reference-only loss/gradient/state')
    from blackhole_training.streamed_qualification_inputs import gradient_activity
    audit = dict(step=step, loss=ResidentTrainingOps._tensor_hash(loss), loss_value=float(loss))
    audit.update({field:ResidentTrainingOps._logical_hashes(values) for field,values in fields.items()})
    return audit, gradient_activity(raw)


def run_reference_only(*, args, dataset, engine, packed, edges, parameters,
                       optimizer, device, reference, synchronize, report, record):
    """Iterate the actual dataset without invoking native training methods."""
    batches = iter(dataset.get_dataloader_for_epoch(0))
    epoch = 0
    for step in range(1,args.steps+1):
        try:
            batch = next(batches)
        except StopIteration:
            epoch += 1
            batches = iter(dataset.get_dataloader_for_epoch(epoch))
            batch = next(batches)
        sequence = int(batch['input_ids'].shape[1])
        if tuple(batch['input_ids'].shape) != (1,sequence) or sequence not in (args.sequence_buckets or [args.sequence]):
            raise ValueError('reference-only input differs from admitted physical geometry')
        if args.sequence_buckets:
            engine.select_sequence_bucket(sequence)
        if engine.chain.packed.shape.sequence_length != sequence:
            raise ValueError('reference-only layer owner differs from actual input sequence')
        record(f'step_{step}_reference_forward_backward_update')
        audit,activity = reference_step(layers=engine.chain.layers,
            initial=edges.embed_host(batch['input_ids']).to(device), parameters=parameters,
            regions=packed.regions, edges=edges, labels=batch['labels'].to(device),
            reference=reference, synchronize=synchronize, optimizer=optimizer, step=step)
        report['steps'].append(dict(step=step,epoch=epoch,loss=audit['loss_value'],finite=True,
            physical_tokens=batch['input_ids'].numel(),useful_tokens=int(batch['attention_mask'].sum()),
            supervised_tokens=int((batch['labels'][:,1:]!=-100).sum()),
            selected_sequence_bucket=sequence,reference_sequence_bucket=sequence,
            worker_input_shape=list(batch['input_ids'].shape),raw_gradient_activity=activity))
        report['reference_evolving_audit'].append(audit)
        record(f'step_{step}_complete')
    report['completed'] = True
    record('complete')


def summarize_reference_only(report, *, minimum_steps=20):
    """Validate oracle completeness, never assert native or public exactness."""
    if (report.get('scope') != SCOPE or report.get('comparison_contract') != CONTRACT
        or report.get('reference_only') is not True or report.get('candidate_only') is not False
        or report.get('native_training_steps_executed') != 0
        or report.get('completed') is not True or report.get('stage') != 'complete'
        or report.get('reference_parameter_order') != 'model'
        or report.get('reference_execution') != 'host_checkpoint_layer_recompute'
        or report.get('bounded_lifetimes') is not True or 'safe_evolving_audit' in report):
        raise ValueError('not complete separate-process reference-only evidence')
    rows, audits = report.get('steps',[]), report.get('reference_evolving_audit',[])
    names = report.get('reference_parameter_names',[])
    if not names or len(names) != len(set(names)) or len(rows) < minimum_steps or len(rows) != len(audits):
        raise ValueError('incomplete reference-only trajectory/topology')
    buckets = report.get('physical_sequence_buckets') or [report['physical_sequence']]
    for index,(row,audit) in enumerate(zip(rows,audits),1):
        sequence = row.get('selected_sequence_bucket')
        if (row.get('step') != index or audit.get('step') != index or row.get('finite') is not True
            or not math.isfinite(row['loss']) or row['loss'] != audit.get('loss_value')
            or sequence not in buckets or row.get('reference_sequence_bucket') != sequence
            or row.get('worker_input_shape') != [1,sequence] or row.get('physical_tokens') != sequence):
            raise ValueError('invalid reference-only step/finite loss/geometry')
        hashes = [audit.get('loss')]
        for field in FIELDS:
            values = audit.get(field,{})
            if set(values) != set(names):
                raise ValueError('incomplete reference-only tensor category')
            hashes.extend(values.values())
        if any(not isinstance(v,str) or re.fullmatch('[0-9a-f]{64}',v) is None for v in hashes):
            raise ValueError('invalid typed tensor digest')
    return dict(scope=SCOPE,reference_steps=len(rows),reference_tensors_per_category=len(names),
                native_accepted=False,public_api_accepted=False,
                executed_sequence_buckets=sorted({row['selected_sequence_bucket'] for row in rows}))
