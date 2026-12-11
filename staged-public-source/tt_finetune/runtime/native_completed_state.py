"""Select existing singular/plural state transport from the sealed source ABI.

No device reads, numerical updates, dtype conversion or backend selection.
This consumes actual completed C++ reports and physical raw export files.
"""
import math
from pathlib import Path


def terminal_layout(layout):
    if 'source_typed_optimizer_lanes' not in layout:
        return None
    if any(key in layout for key in ('physical_optimizer_shape','state_dtype','regions')):
        raise ValueError('Source state layout mixes singular and plural optimizer authorities')
    from .dense_mixed_lane_update import MixedLaneTerminalLayout
    return MixedLaneTerminalLayout.from_document(layout['source_typed_optimizer_lanes'])


def typed_physical_sample_bindings(report, *, layout, program, state_identity):
    """Bind each actual physical sample to exactly one original lane export.

    Bank span is derived from the actual C++ sample extent and page count,
    rather than assuming that both original dtypes have the same tile bytes.
    This validates transport/ownership consistency, not an independent oracle.
    """
    terminal=terminal_layout(layout)
    if terminal is None:
        raise ValueError('Typed physical samples require the original plural source layout')
    manifest=terminal.document()
    count=report.get('model_training_steps')
    if type(count) is not int or count<=0:
        raise ValueError('Typed sample binding needs a completed positive update count')
    from .native_typed_terminal_program import final_source_body, CONTRACT
    authority=program.get('public_typed_optimizer_terminal_owners') or {}
    if (authority.get('contract')!=CONTRACT or 'public_optimizer_terminal_owners'in program
            or authority.get('source_final_bindings_preserved')is not True
            or authority.get('source_identity')!=manifest['source_identity']
            or authority.get('terminal_layout_sha256')!=manifest['sha256']):
        raise ValueError('Typed physical sample source ownership differs')
    owners=authority.get('lanes');samples=report.get('physical_optimizer_samples')
    evidence=state_identity.get('lanes');rows=manifest['lanes']
    if any(not isinstance(values,list) or len(values)!=len(rows) for values in (owners,samples,evidence)):
        raise ValueError('Typed physical sample omits or adds a source state lane')
    body=final_source_body(program,count)
    schedule=report.get('source_body_schedule')
    if (not isinstance(schedule,list) or schedule!=[final_source_body(program,i)for i in range(1,count+1)]):
        raise ValueError('Typed physical samples have a different actual evolving source schedule')
    final=program['experimental_owned_forward']['final_optimizer_state_cells']
    labels=set();result=[]
    for index,(source,owner,sample,record)in enumerate(zip(rows,owners,samples,evidence,strict=True)):
        if not all(isinstance(row,dict)for row in(owner,sample,record)):
            raise ValueError('Typed physical sample needs complete owner/receipt metadata')
        label=(owner.get('owners')or{}).get(body);raw_receipt=record.get('receipt')or{}
        width={'torch.bfloat16':2,'torch.float32':4}[source['dtype']]
        extent=math.prod(source['shape'])*width
        if (any(owner.get(key)!=source[key]for key in('lane','tensor_key','dtype','shape','parameter_names'))
                or type(label)is not int or label<0 or label in labels
                or not isinstance(final,list)or len(final)!=len(rows)or final[index]!=label
                or sample.get('lane')!=index or sample.get('tensor_key')!=source['tensor_key']
                or sample.get('dtype')!=source['dtype'] or sample.get('label')!=label
                or sample.get('terminal_layout_sha256')!=manifest['sha256']
                or raw_receipt.get('lane')!=index or raw_receipt.get('tensor_key')!=source['tensor_key']
                or raw_receipt.get('state_label')!=label
                or sample.get('actual_arena_bytes')!=extent or sample.get('page_bytes')!=1024*width
                or sample.get('initial_samples_unchanged_until_launch')is not True):
            raise ValueError('Typed physical sample lane/key/owner differs from completed state')
        groups=sample.get('sampled_bank_groups');size=sample.get('sample_bytes_each_generation')
        if (not isinstance(groups,list)or not groups or any(type(group)is not int or group<0 for group in groups)
                or groups!=sorted(set(groups))or type(size)is not int or size<=0 or size%len(groups)):
            raise ValueError('Typed physical sample bank groups differ')
        span=size//len(groups);page=sample['page_bytes']
        if span%page or extent%span or any((group+1)*span>extent for group in groups):
            raise ValueError('Typed physical sample exceeds its complete lane owner')
        labels.add(label);result.append(dict(lane=index,tensor_key=source['tensor_key'],state_label=label,
            path=record['path'],groups=groups,bytes_per_bank_group=span,sample_bytes=size,
            observed_bank_count=span//page,physical_bytes=extent))
    return result


def _verify_sample_words(directory,report,bindings):
    from .native_loss_ledger import decode_completed_losses
    compared=0
    with(Path(directory)/'NATIVE_STEP_WORDS.bin').open('rb')as stream:
        decode_completed_losses(stream,report['boundary_checks'],count=report['model_training_steps'])
        for binding in bindings:
            size=binding['sample_bytes'];span=binding['bytes_per_bank_group']
            if len(stream.read(size))!=size:
                raise ValueError('Typed physical BEFORE ownership sample is truncated')
            after=stream.read(size)
            if len(after)!=size:
                raise ValueError('Typed physical AFTER ownership sample is truncated')
            with Path(binding['path']).open('rb')as full:
                for offset,group in enumerate(binding['groups']):
                    full.seek(group*span);expected=full.read(span)
                    if len(expected)!=span or after[offset*span:(offset+1)*span]!=expected:
                        raise ValueError('Typed physical AFTER sample differs from its own complete lane export')
            compared+=size
        if stream.read(1):
            raise ValueError('Typed Native state transport contains undeclared trailing records')
    return dict(all_lane_sample_owners_bound=True,AFTER_signed_bytes_exact_to_own_lane_exports=compared,
                independent_numerical_acceptance=False)


def completed_state(directory,report,*,layout,program):
    terminal=terminal_layout(layout)
    if terminal is None:
        if report.get('terminal_state_exports')is not None:
            raise ValueError('Singular source layout cannot consume plural terminal exports')
        from .native_checkpoint import completed_state as singular_completed_state
        return singular_completed_state(directory,report)
    from .native_typed_checkpoint import decode_completed_typed_state
    states,losses,identity=decode_completed_typed_state(directory,report,terminal_layout=terminal)
    bindings=typed_physical_sample_bindings(report,layout=layout,program=program,state_identity=identity)
    identity['physical_sample_transport']=_verify_sample_words(directory,report,bindings)
    return states,losses,identity


def save_checkpoint(path,*,optimizer_state,layout,step,epoch,trainer_state,execution,save_optimizer_state=True):
    terminal=terminal_layout(layout)
    if terminal is None:
        from .native_checkpoint import save_checkpoint as singular_save_checkpoint
        return singular_save_checkpoint(path,optimizer_state=optimizer_state,layout=layout,step=step,epoch=epoch,
            trainer_state=trainer_state,execution=execution,save_optimizer_state=save_optimizer_state)
    from .native_typed_checkpoint import save_typed_checkpoint
    from .native_checkpoint_policy import _typed_optimizer_metadata
    return save_typed_checkpoint(path,optimizer_states=optimizer_state,terminal_layout=terminal,step=step,epoch=epoch,
        trainer_state=trainer_state,execution=execution,save_optimizer_state=save_optimizer_state,
        optimizer_metadata=_typed_optimizer_metadata(layout))
