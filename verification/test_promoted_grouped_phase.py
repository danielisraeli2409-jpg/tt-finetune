import json
from types import SimpleNamespace

import pytest
import torch

from tt_finetune.runtime.dense_compiled_dropout import pack_threefry_state
from tt_finetune.runtime.dense_phased_dropout import (
    PhasedDropoutController, PhasedDropoutSite, PromotedProbabilityDropoutPlan, SeedPhase,
)
from tt_finetune.runtime.dense_promoted_dropout import OrdinalFP32DropoutController
from tt_finetune.runtime.native_input_tape import auxiliary_input_preparer
from tt_finetune.runtime.native_ordinal_inputs import DIRECT_INPUTS, direct_ordinal_sites
from tt_finetune.runtime.native_ordinal_producer import bind_device_producer, pin
from tt_finetune.runtime.native_threefry_inputs import direct_threefry_inputs


def test_distinct_promoted_rng_ports_share_the_speculative_update_frontier(tmp_path):
    batch, sequence, channels = 2, 32, 64
    geometry = dict(B=batch, S=sequence)
    seed = 3407
    ordinal = OrdinalFP32DropoutController({
        sequence: [dict(path=name,shape=(batch, sequence, channels),probability=.1)
                   for name in ('embedding.out','block.attention.out','block.mlp.out')],
    },seed=seed)
    site = PhasedDropoutSite('decoder.layer.0.attention.probability','forward',0,.1,
                            (batch,4,sequence,sequence),'f32','functional_dropout')
    phased=PromotedProbabilityDropoutPlan(101,3,(SeedPhase('forward',1),),(site,))
    identity = PhasedDropoutController(phased,model_seed=seed).provenance()
    with pytest.raises(ValueError):
        direct_threefry_inputs(identity,[site.identity],dict(geometry,S=64))
    threefry = direct_threefry_inputs(identity,[site.identity],geometry)
    receipt = tmp_path/'ordinal.json'
    receipt.write_text(json.dumps(dict(schema=DIRECT_INPUTS,controller=ordinal.provenance(),geometry=geometry)))
    pinned = pin(receipt)

    # The fixture is a minimal layout receipt for the existing producer.
    # Run the real layout binding and both production frame transports.
    sites = direct_ordinal_sites(ordinal.provenance(),geometry)
    layout = 'coefficient_fp32'
    metadata = tmp_path/'module.json'
    memory=dict(data_type='Float32',storage_type='Device',tile_shape={'x':32,'y':32},
                memory_config=dict(tensor_memory_layout='Interleaved',buffer_type='DRAM'))
    descriptor=dict(shape=[batch,sequence,channels],layout=dict(memory_desc=memory))
    metadata.write_text(json.dumps(dict(programs=[dict(inputs=[dict(desc=descriptor)])])))
    row = torch.empty(batch,sequence,channels,dtype=torch.float32)
    shape,stride,size = list(row.shape),list(row.stride()),row.numel()*row.element_size()
    body = [dict(kind='create_owned_host',dynamic_role='input_ids')]
    ports = []
    for index,name in enumerate(sites):
        body.extend((dict(kind='create_owned_host', dynamic_role=name, outputs=[f'host.{index}'],
                          shape=shape,stride=stride,bytes=size,itemsize=4,data_type_enum=0),
                     dict(kind='toLayout',inputs=[f'host.{index}'],layout=layout)))
        ports.append((name,0,4,shape,stride,size))
    key_role = 'threefry_state_000000'
    ports.append((key_role,12,4,(32,32),(32,1),4096))
    program = dict(geometry=geometry, ordinal_inputs=pinned,
        original_compiled_threefry_inputs=threefry, blocks={'first':body},
        variant_schedule=dict(startup=[],cycle=[]),
        modules=[dict(image=dict(binary_id='compiled_fixture'),metadata=dict(path=str(metadata)))],
        layouts=[dict(label=layout,binary_id='compiled_fixture',program=0,port=0)])
    bind_device_producer(program,dict(ordinal_inputs=pinned),tmp_path)
    active=SimpleNamespace(batch_size=batch,sequence_length=sequence,ports=ports)
    with pytest.raises(ValueError):
        auxiliary_input_preparer(dict(program,experimental_device_original_ordinal_rng={}),active)
    prepare=auxiliary_input_preparer(program,active)
    start=prepare.for_update({},active,optimizer_update=0,microbatch_index=0)
    retry=prepare.for_update({},active,optimizer_update=0,microbatch_index=0)
    next_update=prepare.for_update({},active,optimizer_update=1,microbatch_index=0)
    assert set(start)=={*sites,key_role}
    assert all(torch.count_nonzero(start[name])==0 for name in sites)
    assert all(torch.equal(start[name],retry[name]) for name in start)
    assert torch.equal(start[key_role],pack_threefry_state(phased.key(site,0)))
    assert torch.equal(next_update[key_role],pack_threefry_state(phased.key(site,1)))
    assert not torch.equal(start[key_role],next_update[key_role])
    assert ordinal.microstep==0
    with pytest.raises(ValueError):
        prepare.for_update({},active,optimizer_update=0,microbatch_index=1)
