"""Bind unchanged qualified MT producers to actual Source input layouts."""
from __future__ import annotations

import json
import math
from pathlib import Path

from .native_input_tape import digest
from .native_ordinal_inputs import CLOCK_CONTRACT, DIRECT_INPUTS, direct_ordinal_sites


KERNELS = (
    ('kernel', 'resident_original_ordinal_layout_kernel8536.cpp',
     'f6c20d825db61af97fb6f3b3ad94206346c449c26f0feeb8cb28e76e56f8df6e'),
    ('state_page_kernel', 'resident_original_probability_pages8850.cpp',
     '69f70ee601cb0244fa73c2fbad5e112ee1d1c2e5687fce228dee20bd187b1e94'),
)
COALESCED_LINEAR_KERNEL = (
    'kernel', 'resident_ordinal_reuse_twist_loads10459.cpp',
    'fa0a84549c41495be1d35fab85fa9e87e8a655e60971b7c8a55e82428daf74cb',
)


def pin(path):
    return dict(path=str(path), sha256=digest(path))


def _qualified_kernel_selection(bodies, *, original_scope=None):
    package=Path(__file__).resolve().parents[1]
    coalesced_linear = original_scope is None and any(row['row_major'] and row['semantic'] == 'LINEAR_ACTIVATION_COEFFICIENT'
                           for rows in bodies.values() for row in rows)
    kernels = (COALESCED_LINEAR_KERNEL, KERNELS[1]) if coalesced_linear else KERNELS
    kernel_pins={}
    for key,name,expected in kernels:
        path=package/'kernels'/name
        if digest(path)!=expected:
            raise ValueError('Qualified original ordinal kernel text changed')
        kernel_pins[key]=pin(path)
    if original_scope is not None and any(pin["sha256"] != original_scope[key]
                                          for key, pin in kernel_pins.items()):
        raise ValueError("Qualified device ordinal scope disagrees with the original kernel pair")
    reviews=[pin(package/'_resources/native_rng'/name)for name in (
        'SOURCE_ROW_MAJOR_ORDINAL_MODULE_REVIEW8548.json','SOURCE_PROBABILITY_STATE_PAGE_DEVICE_REVIEW8868.json')]
    if coalesced_linear:
        review = pin(package/'_resources/native_rng/ORDINAL_TWIST_READ_COMPONENT_REVIEW10463.json')
        if review['sha256'] != '6e84312588245a747e63c2787ec791458063cb11c453ea0cf21f5312cfe0926d':
            raise ValueError('Qualified original coalesced ordinal component review changed')
        reviews.append(review)
    return kernel_pins, reviews


def bind_device_producer(program, plan, directory, *, qualified_original_scope=None):
    """No numerical compilation or kernel changes; exact layout/role proof."""
    if 'ordinal_inputs' not in plan:
        return None
    from .dense_ordinal_probability_tiles import OrdinalProbabilityGeometry
    from .native_ordinal_replay import expand_source_ports, CONTRACT as REPLAY_CONTRACT

    receipt=plan['ordinal_inputs']
    if pin(receipt['path'])!=receipt:
        raise ValueError('Original ordinal source receipt changed')
    document=json.loads(Path(receipt['path']).read_text())
    direct = document.get("schema") == DIRECT_INPUTS
    if direct:
        if document["geometry"] != program["geometry"]:
            raise ValueError("Direct dropout program changed its original physical geometry")
        direct_sites = direct_ordinal_sites(document["controller"], document["geometry"])
        frame = dict(controller=document["controller"], actual_B=document["geometry"]["B"],
                     actual_S=document["geometry"]["S"])
    else:
        frames={(row['update'],row['micro']):row for row in document['frames']}
        ports={port['creator_call']:(port,frames[row['step'],port['microbatch_index']])
               for row in plan['dynamic_HOST_port_frames'] for port in expand_source_ports(row['ports']) if 'source_site'in port}
    modules={row['image']['binary_id']:json.loads(Path(row['metadata']['path']).read_text())
             for row in program['modules']}
    layouts={row['label']:row for row in program['layouts']}
    blocks=['first']+[row['block']for row in program['variant_schedule']['startup']+program['variant_schedule']['cycle']]
    bodies={};proof=[]
    for block in blocks:
        sequence=program['blocks'][block];bindings=[];roles={}
        if direct:
            from .native_update_contract import microbatch_role, split_microbatch_role

            micros = {split_microbatch_role(op["dynamic_role"])[0] for op in sequence
                      if op["kind"] in ("create_owned_host", "create_borrowed_host")
                      and split_microbatch_role(op.get("dynamic_role", ""))[1] == "input_ids"}
            expected_roles = {microbatch_role(micro, role) for micro in micros for role in direct_sites}
            if not micros or micros != set(range(len(micros))):
                raise ValueError("Direct dropout requires the actual contiguous data microbatches")
        for index, op in enumerate(sequence):
            role=op.get('dynamic_role','')
            if direct:
                micro, field = split_microbatch_role(role)
                if not field.startswith("ordinal_site_"):
                    continue
                site = direct_sites.get(field)
                if role not in expected_roles or site is None or any(op[key] != site[key]
                        for key in ("data_type_enum", "itemsize", "shape")):
                    raise ValueError("Direct dropout port differs from its actual compiler owner")
                source = dict(role=role, source_site=site, microbatch_index=micro, source_ordinal=site["ordinal"],
                              **{key:op[key] for key in ("shape","stride","data_type_enum","itemsize","bytes")})
            else:
                if op['source_call']not in ports:
                    continue
                source,frame=ports[op['source_call']]
            if source['role']!=role or op['kind']not in('create_owned_host','create_borrowed_host'):
                raise ValueError('Ordinal device creator differs from its exact Source role')
            root,=op['outputs']
            conversions=[row for row in sequence if row['kind']=='toLayout'and row['inputs']==[root]]
            if len(conversions)!=1:
                raise ValueError('Ordinal input needs exactly one actual device layout')
            conversion,=conversions;layout=layouts[conversion['layout']]
            descriptor=modules[layout['binary_id']]['programs'][layout['program']]['inputs'][layout['port']]['desc']
            memory=descriptor['layout']['memory_desc'];storage=memory['memory_config'];tile=memory['tile_shape']
            site=source['source_site'];probability=site['semantic']=='ATTENTION_PROBABILITY_MT_STATE_PAGES'
            if (descriptor['shape']!=source['shape'] or memory['storage_type']!='Device'
                    or memory['data_type']!=('Int32'if probability else'Float32')
                    or storage!={'tensor_memory_layout':'Interleaved','buffer_type':'DRAM'}
                    or (tile['y'],tile['x'])not in((1,1),(32,32))):
                raise ValueError('Ordinal source layout is not represented by the qualified device producer')
            micro=source['microbatch_index'];ordinal=source['source_ordinal']
            name='ordinal_site_'+format(ordinal,'06d');wire=name if micro==0 else f'micro{micro}.'+name
            if wire!=role:
                raise ValueError('Ordinal device producer renumbered the original site or microbatch')
            row=dict(input_role=role,original_site=site['source_path'],ordinal=ordinal,
                config_seed=frame['controller']['seed'],microbatch_index=micro,row_major=tile['y']==1,
                **{key:source[key]for key in('shape','stride','data_type_enum','itemsize','bytes')})
            if probability:
                geometry=OrdinalProbabilityGeometry(site['coefficient_shape'][1],frame['actual_S'],
                    site['probability'],batch_size=frame['actual_B'])
                if list(geometry.metadata_shape)!=source['shape']:
                    raise ValueError('Ordinal probability pages differ from actual Source geometry')
                row.update(semantic='ATTENTION_PROBABILITY_MT_STATE_PAGES',pages=geometry.pages,tokens=geometry.tokens)
            else:
                if len(source['shape'])!=3 or source['shape'][-1]%32:
                    raise ValueError('Ordinal linear producer needs its observed three-dimensional tiled-width input')
                geometry=OrdinalProbabilityGeometry(1,32,site['probability'])
                row.update(semantic='LINEAR_ACTIVATION_COEFFICIENT',rows=math.prod(source['shape'][:-1]),
                    columns=source['shape'][-1],keep_threshold=geometry.keep_threshold,gain_bits=geometry.gain_bits)
            replay=source.get('source_replay')
            if replay is not None:
                target=replay['targets'][source['source_replay_target_index']]
                if (replay['contract']!=REPLAY_CONTRACT or replay['ordinal_inputs']!=receipt
                        or target['creator_call']!=op['source_call']or target['wrapper']!=root
                        or target['conversion_call']!=conversion['source_call']
                        or target['conversion_output']!=conversion['outputs'][0]
                        or target['layout']!=conversion['layout']
                        or target['retain_option']!=conversion['retain_option']
                        or target['layout_source']['binary_id']!=layout['binary_id']
                        or target['layout_source']['program']!=layout['program']
                        or target['layout_source']['port']!=layout['port']):
                    raise ValueError('Ordinal repeated target differs from its exact original Source conversion')
                if role in roles:
                    prior=roles[role]
                    if {key:value for key,value in prior.items()if key not in('source_replay','source_replay_targets')}!=row:
                        raise ValueError('Ordinal repeated target changed its device producer geometry/site')
                    if prior['source_replay']!=replay:
                        raise ValueError('Ordinal repeated target changed its same-input source proof')
                    prior['source_replay_targets'].append(target)
                else:
                    row.update(source_replay=replay,source_replay_targets=[target])
                    roles[role]=row;bindings.append(row)
            else:
                if role in roles:
                    raise ValueError('Ordinal scheduled body has an unproven duplicate input role')
                roles[role]=row;bindings.append(row)
            origin = (dict(creator_instruction=index, coefficient_site=site["source_path"]) if direct else
                      dict(creator_call=op['source_call'], conversion_call=conversion['source_call'],
                           source_words_sha256=source['expected_HOST_bytes_sha256']))
            proof.append(dict(block=block,role=role,layout=layout,descriptor=descriptor,**origin,
                              **(dict(source_replay=replay)if replay is not None else{})))
        if not bindings or len({row['input_role']for row in bindings})!=len(bindings):
            raise ValueError('Ordinal scheduled body has missing or duplicate device input roles')
        if direct and set(roles) != expected_roles:
            raise ValueError("Direct dropout compiled body omits part of its original ordered roster")
        for row in bindings:
            if 'source_replay'in row and row['source_replay_targets']!=row['source_replay']['targets']:
                raise ValueError('Ordinal same-input target roster was omitted/reordered/duplicated')
        bodies[block]=bindings
    original_scope = qualified_original_scope(program['geometry'], bodies) if qualified_original_scope else None
    kernel_pins, reviews = _qualified_kernel_selection(bodies, original_scope=original_scope)
    path=Path(directory)/'ORDINAL_DEVICE_PORTS.json'
    path.write_text(json.dumps(dict(contract='EXACT_SOURCE_ORDINAL_DEVICE_PORT_LAYOUTS_V1',
        source_inputs=receipt,bindings=proof,component_authorities=reviews,
        whole_training_numerical_or_lifecycle_acceptance=False),indent=2)+'\n')
    resume=plan.get('resume_identity')
    result=dict(contract=('SOURCE_MIXED_ORDINAL_DEVICE_WORDS_V1'if any(row['semantic']=='ATTENTION_PROBABILITY_MT_STATE_PAGES'
        for rows in bodies.values()for row in rows)else'SOURCE_LINEAR_ORDINAL_DEVICE_WORDS_V1'),
        original_MT_seed_threshold_gain_literal=True,no_prestaged_per_epoch_device_mask_reset_sources=True,
        body_ports=bodies,ports=bodies['first'],source_port_layout_proof=pin(path),component_authorities=reviews,
        **(dict(source_replay_documents=list({item['path']:item
            for rows in bodies.values()for row in rows if 'source_replay'in row
            for item in(row['source_replay']['source_capture'],row['source_replay']['source_result'])}.values()))
           if any('source_replay'in row for rows in bodies.values()for row in rows)else{}),
        clock=dict(contract=CLOCK_CONTRACT,initial_completed_microsteps=resume['initial_micro_step']if resume else 0,
            divisor_authority='ACTUAL_VALIDATED_ORDERED_INPUT_FRAMES',source_inputs=receipt,
            source_windows=(plan.get('optimizer_update_windows')or{}).get('identity'),counter_word_bits=32),**kernel_pins)
    program['experimental_device_original_ordinal_rng']=result
    return result
