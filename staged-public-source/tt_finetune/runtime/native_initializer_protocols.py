"""Reconnect the existing source-declared streamed identity generator.

Adapted from the accepted all-step protocol verifier/certificate, not a tensor
value oracle. Full zero-tail validation belongs to bind_real_ports; every
selected creator is rechecked by emit before replacing its literal recipe.
"""
from collections import defaultdict


def streamed_recipes(plan,real):
    rows=[row for row in real['verified_original_HOST_initializers']
          if row['role']=='STREAMED_DESTINATION_IDENTITY_TAG_V1']
    if not rows:return {},{}
    events={event['call_id']:event for event in plan['events']}
    groups=defaultdict(lambda:defaultdict(list))
    for row in rows:
        assert row['all_bytes_after11_words_zero']is True
        groups[row['layer'],row['namespace']][row['step']].append(row)
    strides={};n=plan['source_training_steps']
    assert n>=5
    for owner,steps in groups.items():
        assert sorted(steps)==list(range(1,n+1)), 'STREAMED_SOURCE_OWNER_MISSING_OBSERVED_STEP'
        stride=len(steps[1]);assert stride>0
        first=[events[row['creator_call']]for row in steps[1]]
        shape=lambda e:(e['kind'],e['shape'],e['stride'],e['data_type_enum'],e['itemsize'])
        for step,values in steps.items():
            assert [row['serial']for row in values]==list(range((step-1)*stride+1,step*stride+1)), 'STREAMED_SOURCE_SERIAL_SEQUENCE'
            assert [shape(events[row['creator_call']])for row in values]==[shape(e)for e in first], 'STREAMED_SOURCE_OWNER_SITE_CHANGED'
        strides[owner]=stride
    recipes={row['creator_call']:dict(kind='source_defined_streamed_identity_v1',offset=0,
        layer=row['layer'],namespace=row['namespace'],serial_at_origin=row['serial'],
        runtime_step_origin=row['step'],serial_stride_per_step=strides[row['layer'],row['namespace']],
        data_type_enum=events[row['creator_call']]['data_type_enum'],itemsize=events[row['creator_call']]['itemsize'])for row in rows}
    proof=dict(contract='ALL_OBSERVED_SOURCE_STREAMED_IDENTITIES_V1',observed_steps=n,
        creators=len(rows),owners=len(groups),all_zero_tails_verified=True,
        every_owner_sequence_and_site_verified=True,source_protocol='STREAMED_DESTINATION_IDENTITY_TAG_V1',
        generator='EXISTING_modular_streamed_seed_words_001.h',captured_training_values_used=False,
        source_owner_strides=[dict(layer=owner[0],namespace=owner[1],stride=stride)for owner,stride in sorted(strides.items())])
    return recipes,proof


def periodic_streamed_recipes(plan,real,schedule):
    """Match exact source sites and complete owner sequences, never shapes alone."""
    tags={row['creator_call']:row for row in real['verified_original_HOST_initializers']
          if row['role']=='STREAMED_DESTINATION_IDENTITY_TAG_V1'}
    if not tags:return {},{}
    events={event['call_id']:event for event in plan['events']}
    rows=schedule['rows'];prefix=schedule['prefix'];period=schedule['period'];n=len(rows)
    assert n==plan['source_training_steps']and [row['step']for row in rows]==list(range(1,n+1))
    assert n-prefix>=2*period and period>0, 'STREAMED_PERIOD_NEEDS_TWO_COMPLETE_WITNESSES'
    assert schedule['symbolic_observed_expansion_exact']is True and schedule['all_observed_input_joins']>0 and schedule['wrong_phi_negative']
    by_owner=defaultdict(list)
    for call,tag in sorted(tags.items()):
        assert tag['all_bytes_after11_words_zero']is True
        by_owner[tag['layer'],tag['namespace']].append(tag)
    for owner,tags_in_order in by_owner.items():
        assert [tag['serial']for tag in tags_in_order]==list(range(1,len(tags_in_order)+1)), 'STREAMED_SOURCE_OWNER_OCCURRENCE_SEQUENCE'
    def site(call):
        event=events[call];payload,=event['host_payloads']
        return tuple(event[k]for k in('kind','shape','stride','data_type_enum','itemsize'))+(payload['bytes'],)
    stride=defaultdict(int)
    for row in rows[prefix:prefix+period]:
        for call in row['original_calls']:
            if call in tags:
                tag=tags[call];stride[tag['layer'],tag['namespace']]+=1
    recipes={};sites=0
    for phase in range(period):
        canonical=rows[prefix+phase];step=canonical['step']
        assert step==prefix+phase+1
        observed=rows[prefix+phase::period]
        assert len(observed)>=2
        expected_ordinals={i for i,call in enumerate(canonical['original_calls']) if call in tags}
        for row in observed:
            actual_ordinals={i for i,call in enumerate(row['original_calls']) if call in tags}
            assert actual_ordinals==expected_ordinals, 'STREAMED_SOURCE_TAGGED_SITE_SET_CHANGED'
        for ordinal,call in enumerate(canonical['original_calls']):
            if call not in tags:continue
            origin=tags[call];owner=origin['layer'],origin['namespace'];increment=stride[owner]
            assert increment>0
            for row in observed:
                actual_call=row['original_calls'][ordinal];actual=tags.get(actual_call)
                assert actual is not None and actual['step']==row['step']and (actual['layer'],actual['namespace'])==owner, 'STREAMED_SOURCE_SITE_OWNER_CHANGED'
                assert site(actual_call)==site(call), 'STREAMED_SOURCE_TYPED_SITE_CHANGED'
                assert actual['serial']==origin['serial']+((row['step']-step)//period)*increment, 'STREAMED_SOURCE_PERIOD_SERIAL_CHANGED'
            event=events[call]
            recipes[call]=dict(kind='source_defined_periodic_streamed_identity_v1',offset=0,
                layer=owner[0],namespace=owner[1],serial_at_origin=origin['serial'],runtime_step_origin=step,
                serial_stride_per_period=increment,runtime_step_period=period,source_site_ordinal=ordinal,source_body_phase=phase,
                data_type_enum=event['data_type_enum'],itemsize=event['itemsize'])
            sites+=1
    proof=dict(contract='ALL_OBSERVED_PERIODIC_STREAMED_IDENTITIES_V1',observed_steps=n,
        source_prefix=prefix,recurring_phase_period=period,all_zero_tails_verified=True,
        all_owner_sequences_and_typed_sites_verified=True,source_protocol='STREAMED_DESTINATION_IDENTITY_TAG_V1',
        selected_generator_recipes=sites,owners=len(by_owner),prefix_only_creators_preserved_literal=True,
        captured_training_values_used=False)
    return recipes,proof


def uniform_streamed_schedule(plan,real):
    """Choose the legacy protocol only for its actual uniform owner sites.

    This is structural selection, never catch-and-ignore invalid serials.
    Both selected protocols independently verify serials and all zero tails.
    """
    events={e['call_id']:e for e in plan['events']}
    owners=defaultdict(lambda:defaultdict(list))
    for row in real['verified_original_HOST_initializers']:
        if row['role']!='STREAMED_DESTINATION_IDENTITY_TAG_V1':continue
        event=events[row['creator_call']]
        owners[row['layer'],row['namespace']][row['step']].append(
            tuple(event[k] for k in ('kind','shape','stride','data_type_enum','itemsize')))
    return all(sorted(steps)==list(range(1,plan['source_training_steps']+1))
               and all(sites==steps[1] for sites in steps.values()) for steps in owners.values())
