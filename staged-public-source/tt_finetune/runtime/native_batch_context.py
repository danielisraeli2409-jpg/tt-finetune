"""Sequence-linear metadata for the shared native attention reader.

Encoding happens before launch. It performs no model arithmetic, RNG changes,
data commits or S×S construction. Segment ordinals preserve equality exactly.
"""
import torch

from ..text_data.planning import segment_isolation_required
from ..text_data.tokenization import padding_token_id


def compact_attention_context(batch):
    masks,segments=batch.attention_mask,batch.segment_ids
    if not masks or len(masks)!=len(segments):
        raise ValueError('Compact attention requires the actual batch rows')
    sequence=len(masks[0])
    if sequence<1 or sequence>=2**24:
        raise ValueError('Compact attention requires exact physical segment ordinals')
    result=torch.zeros((len(masks)*sequence,32),dtype=torch.float32)
    for index,(mask,segment) in enumerate(zip(masks,segments,strict=True)):
        if (len(mask)!=sequence or len(segment)!=sequence
                or any(type(x)is not int or x not in(0,1)for x in mask)
                or any(type(x)is not int or x<0 for x in segment)):
            raise ValueError('Compact attention metadata differs from physical B/S')
        start=index*sequence
        result[start:start+sequence,0]=torch.tensor(mask,dtype=torch.float32)
        if batch.boundary!='continuous':
            mapping={}
            ordinals=[mapping.setdefault(value,len(mapping))for value in segment]
            result[start:start+sequence,1]=torch.tensor(ordinals,dtype=torch.float32)
    return result


def geometry_cadence(shapes):
    """Shortest shape period of the observed finite invocation, without data bytes."""
    if not shapes:
        raise ValueError('Native geometry cadence needs actual input frames')
    prefix=[0]*len(shapes)
    for index in range(1,len(shapes)):
        matched=prefix[index-1]
        while matched and shapes[index]!=shapes[matched]:matched=prefix[matched-1]
        if shapes[index]==shapes[matched]:matched+=1
        prefix[index]=matched
    period=len(shapes)-prefix[-1]
    # Short requests have only finite-prefix evidence, never an implicit
    # authority for a different later dataset/shape order.
    return dict(contract='OBSERVED_PHYSICAL_GEOMETRY_CADENCE_V1',
                scope='finite_prefix'if len(shapes)<5 else'observed_period',
                shapes=[list(shape)for shape in(shapes if len(shapes)<5 else shapes[:period])])


def prepare_input_requirements(trainer,plan,*,original_streamed=False,stop_after=None):
    """Inspect the bounded invocation, leaving its committed cursor untouched."""
    from types import SimpleNamespace
    from .native_launch import launch_profile,candidate_allowed
    if (trainer._backend_name=='blackhole_xla' or launch_profile(trainer.args)is None
            or (not original_streamed and not candidate_allowed(trainer.args))):
        return
    from ..native_public import invocation_steps
    resume=getattr(trainer.data_config,'_native_resume_identity',None)
    initial,horizon,updates=invocation_steps(SimpleNamespace(args=trainer.args),
        SimpleNamespace(manifest=dict(initial_optimizer_step=resume['initial_optimizer_step']if resume else 0)),
        None,prepared_data=plan)
    eval_updates=min(updates,stop_after)if stop_after is not None else updates
    from .native_update_windows import epoch_windows
    # The full geometry plan is part of the saved checkpoint's input ABI.
    # Only evaluation events are restricted to the remaining update interval.
    remaining=horizon
    requirements=set();epoch=0;shapes=[];update_shapes=[];update_epochs=[];epoch_ends=[]
    all_tokens = True
    need_epoch_boundaries=(getattr(trainer,'eval_dataset',None)is not None and trainer.args.eval_strategy=='epoch')
    while remaining:
        consumed=0
        with plan.batches(epoch=epoch)as cursor:
            for window in epoch_windows(cursor,plan.accumulation):
                actual=[]
                for batch in window:
                    from .native_prepared_data import physical_native_batch
                    batch=physical_native_batch(batch,pad_id=padding_token_id(plan.tokenizer),logical_ceiling=plan.max_seq_length)
                    shape=(len(batch.input_ids),len(batch.input_ids[0]))
                    shapes.append(shape);actual.append(shape)
                    all_tokens = all_tokens and all(all(row) for row in batch.attention_mask)
                    if segment_isolation_required(batch) or any(mask!=sorted(mask,reverse=True)for mask in batch.attention_mask):
                        requirements.add('compact_attention_context_v1')
                    if any(live and position!=i for mask,positions in zip(batch.attention_mask,batch.position_ids,strict=True)
                           for i,(live,position)in enumerate(zip(mask,positions,strict=True))):
                        requirements.add('dynamic_position_ids_v1')
                    if len(batch.input_ids)!=plan.batch_size or any(len(row)!=plan.max_seq_length for row in batch.input_ids):
                        requirements.add('physical_geometry_variants_v1')
                update_shapes.append((len(actual),*(dimension for shape in actual for dimension in shape)))
                update_epochs.append(epoch)
                if need_epoch_boundaries:
                    from .native_epoch_boundaries import observed_epoch_end
                    epoch_ends.append(observed_epoch_end(cursor))
                consumed+=1;remaining-=1
                if not remaining:break
        if not consumed:
            raise ValueError('Native preparation requires at least one complete training batch')
        epoch+=1
    object.__setattr__(trainer.data_config,'_native_evaluation_events',False)
    object.__setattr__(trainer.data_config,'_native_evaluation_plan',None)
    object.__setattr__(trainer.data_config,'_native_evaluation_descriptor',None)
    has_evaluation=getattr(trainer,'eval_dataset',None)is not None and trainer.args.eval_strategy!='none'
    policy=dict(strategy=trainer.args.eval_strategy,steps=trainer.args.eval_steps,
                on_start=trainer.args.eval_on_start,on_end=trainer.args.eval_on_end)
    from .native_evaluation_schedule import evaluation_boundaries
    boundaries=(evaluation_boundaries(policy,initial=initial,steps=eval_updates,
                    epoch_ends=epoch_ends[initial:initial+eval_updates])
                if has_evaluation else [])
    if boundaries:
        event_policy=boundaries!=[(eval_updates,'end')]
        object.__setattr__(trainer.data_config,'_native_evaluation_events',event_policy)
        from itertools import islice
        from ..training_control import supervised_token_count
        evaluation=getattr(trainer,'_prepared_evaluation_data',None)
        if evaluation is None:
            from .native_batch_archive import prepare_bounded_native_evaluation
            evaluation=prepare_bounded_native_evaluation(trainer,trainer.prepare_data(split='eval'))
            trainer._prepared_evaluation_data=evaluation
        if (trainer.args.max_eval_batches is None and not evaluation.dataset.finite
                and evaluation.sample_limit is None and evaluation.token_limit is None):
            raise ValueError('Unbounded evaluation requires max_eval_batches or a finite data limit')
        eval_shapes=[]
        with evaluation.batches(epoch=0)as cursor:
            for batch in islice(cursor,trainer.args.max_eval_batches):
                from .native_prepared_data import physical_native_batch
                batch=physical_native_batch(batch,pad_id=padding_token_id(evaluation.tokenizer),
                    logical_ceiling=evaluation.max_seq_length)
                shape=(len(batch.input_ids),len(batch.input_ids[0]))
                eval_shapes.append(dict(geometry=list(shape),
                    supervised=bool(supervised_token_count({'labels':batch.labels}))))
                if segment_isolation_required(batch) or any(mask!=sorted(mask,reverse=True)for mask in batch.attention_mask):
                    requirements.add('compact_attention_context_v1')
                if any(live and position!=i for mask,positions in zip(batch.attention_mask,batch.position_ids,strict=True)
                       for i,(live,position)in enumerate(zip(mask,positions,strict=True))):
                    requirements.add('dynamic_position_ids_v1')
                if shape!=(plan.batch_size,plan.max_seq_length):
                    requirements.add('physical_geometry_variants_v1')
        if not any(row['supervised']for row in eval_shapes):
            raise ValueError('Evaluation dataset has no supervised next-token targets')
        trainer._prepared_evaluation_data=evaluation
        object.__setattr__(trainer.data_config,'_native_evaluation_plan',evaluation)
        short_windows = any(shape[0] != plan.accumulation for shape in update_shapes)
        object.__setattr__(trainer.data_config,'_native_evaluation_descriptor',dict(
            contract='NATIVE_PREPLANNED_HELDOUT_GEOMETRY_AND_SUPERVISION_V1',frames=eval_shapes,
            **(dict(record_after=boundaries[-1][0]) if short_windows and boundaries[-1][0] > 0 else {}),
            **(dict(policy=policy,boundaries=boundaries)if event_policy else{})))
    object.__setattr__(trainer.data_config,'_native_input_requirements',tuple(sorted(requirements)))
    object.__setattr__(trainer.data_config, "_native_all_training_tokens", all_tokens)
    object.__setattr__(trainer.data_config, "_native_physical_geometries", tuple(sorted(set(shapes))))
    varying=len(set(shapes))>1 or shapes[0]!=(plan.batch_size,plan.max_seq_length)
    object.__setattr__(trainer.data_config,'_native_geometry_cadence',geometry_cadence(shapes)if varying else None)
    cadence=geometry_cadence(update_shapes)if plan.accumulation>1 else None
    if cadence is not None:
        cadence=dict(contract='OBSERVED_OPTIMIZER_UPDATE_CADENCE_V1',scope=cadence['scope'],
            windows=[dict(divisor=shape[0],geometries=[shape[index:index+2]
                for index in range(1,len(shape),2)])for shape in cadence['shapes']])
    object.__setattr__(trainer.data_config,'_native_update_cadence',cadence)
    object.__setattr__(trainer.data_config,'_native_probe_updates',updates)
    epoch_signatures=[(*shape,int(complete))for shape,complete in
                      zip(update_shapes[initial:],epoch_ends[initial:],strict=True)]if need_epoch_boundaries else None
    object.__setattr__(trainer.data_config,'_native_evaluation_epoch_cadence',
        geometry_cadence(epoch_signatures)if epoch_signatures else None)


def bind_compact_context(executor,value):
    """Bind one input generation to every actual numerical attention consumer."""
    engine=executor.engine
    engines=getattr(engine,'segment_engines',(engine,))
    owners=[]
    for current in engines:
        chain=getattr(current,'chain',None)
        if chain is None:
            raise ValueError('Compact input needs the selected engine\'s actual layer ownership')
        for layer in chain.layers:
            attention=getattr(layer,'eager_attention',None)
            owner=getattr(attention,'owner',None)
            if owner is None:
                # Original-ordinal blocks own their typed two-axis attention
                # directly. Never infer support from the block or model name.
                direct=getattr(layer,'attention',None)
                if callable(getattr(direct,'bind_attention_context',None)):
                    owner=direct
            consumer=getattr(owner,'bind_attention_context',None)
            validator=getattr(owner,'validate_attention_context',None)
            if not callable(consumer)or not callable(validator):
                raise ValueError('Selected attention numerical owner needs its compact input consumer')
            if not any(previous is owner for previous in owners):owners.append(owner)
    if not owners:
        raise ValueError('Compact attention input had no decoder consumers')
    # A later layer's rejection must not leave earlier layers with a new mask
    # while the public generation flag still describes the previous batch.
    for owner in owners:owner.validate_attention_context(value)
    for owner in owners:owner.bind_attention_context(value)


def bind_prepared_attention_context(executor,prepared):
    """Rebind each actual input generation; canonical eval must not reuse a mask."""
    present='attention_context'in prepared
    if present or getattr(executor.engine,'_native_compact_inputs_bound',False):
        bind_compact_context(executor,prepared.get('attention_context'))
        executor.engine._native_compact_inputs_bound=present
