"""Source-typed optimizer DATA, distinct from qualified fixed scalar math."""
from __future__ import annotations

import hashlib,json
from pathlib import Path


CONTRACT='NO_EXTERNAL_OPTIMIZER_SCALARS_V1'
ROLES=('optimizer_previous_step','optimizer_learning_rate')


def scheduled_optimizer_requested(args):
    return (args.lr_scheduler_type != "constant" or args.warmup_steps > 0 or args.warmup_ratio > 0
            or (args.adam_beta1, args.adam_beta2, args.adam_epsilon) != (.9, .999, 1e-8))


def direct_optimizer_uses_typed_inputs(args, *, adapter_type, use_dora, lora_plus_ratio, lora_dropout=0.0,
                                      trainable_modules=False):
    """Select the original typed optimizer used by these adapter contracts."""
    return (adapter_type in ("ia3", "token_rows") or use_dora or lora_plus_ratio is not None
            or lora_dropout > 0 or bool(trainable_modules)
            or scheduled_optimizer_requested(args))


def scheduled_parameter_multipliers(model, ratio):
    from ..worker import _lora_plus_parameter_groups

    named = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
    groups, _ = _lora_plus_parameter_groups(named, base_lr=1.0, ratio=ratio)
    by_id = {id(value): group["lr"] for group in groups for value in group["params"]}
    return {name: by_id[id(value)] for name, value in named}


def scheduled_adamw_inputs(prepared, *, initial_update, device):
    """Bind the original FP32 input tensors, including its literal first counter."""
    import torch
    from .scheduled_packed_adamw import ScheduledAdamWInputs

    previous = (torch.zeros((), dtype=torch.float32, device=device) if initial_update
                else prepared["optimizer_previous_step"][0])
    return ScheduledAdamWInputs(previous, prepared["optimizer_learning_rate"])


def source_values(previous_step,learning_rate):
    import math,torch
    if type(previous_step)is not int or not 0<=previous_step<2**24:
        raise ValueError('Optimizer previous step exceeds exact FP32 integer range')
    if type(learning_rate)not in(int,float)or not math.isfinite(learning_rate)or learning_rate<0:
        raise ValueError('Optimizer learning rate must be finite and nonnegative')
    return dict(zip(ROLES,(torch.full((32,),float(previous_step),dtype=torch.float32,device='cpu'),
                           torch.full((32,32),float(learning_rate),dtype=torch.float32,device='cpu')),strict=True))


def field_identity(role,value):
    raw=value.contiguous().view(__import__('torch').uint8).numpy().tobytes()
    return dict(role=role,shape=list(value.shape),stride=list(value.stride()),itemsize=4,
                data_type_enum=0,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def optimizer_auxiliary(program,active,*,optimizer_update,microbatch_index):
    """Use explicit absolute update clocks; never count callback invocations."""
    item=program.get('optimizer_data_inputs')
    names={port[0]for port in active.ports}&set(ROLES)
    if item is None:
        if names:raise ValueError('Optimizer data ports lack a bound source schedule')
        return {}
    from .native_input_tape import digest
    if digest(item['path'])!=item['sha256']:raise ValueError('Optimizer source schedule changed')
    document=json.loads(Path(item['path']).read_text())
    if document['contract']!=CONTRACT:raise ValueError('Unknown optimizer data-input contract')
    if type(microbatch_index)is not int or microbatch_index<0:
        raise ValueError('Optimizer auxiliary data requires its actual microbatch index')
    if microbatch_index:
        if names:raise ValueError('Optimizer inputs must belong to the first actual microbatch only')
        return {}
    if names!=set(ROLES)or type(optimizer_update)is not int or not 0<=optimizer_update<len(document['learning_rates']):
        raise ValueError('Optimizer auxiliary inputs require their explicit absolute update and both source ports')
    values=source_values(optimizer_update,document['learning_rates'][optimizer_update])
    for name,code,width,shape,stride,size in active.ports:
        if name not in values:continue
        value=values[name]
        if (code,width,tuple(shape),tuple(stride),size)!=(0,4,tuple(value.shape),tuple(value.stride()),value.numel()*4):
            raise ValueError('Optimizer data input differs from its observed Source ABI')
    return values


def bind_source_fields(plan,source,document,markers,*,step,micro):
    if micro:return [],set()
    rows=[row for row in document['updates']if row['step']==step]
    if len(rows)!=1:raise ValueError('Source optimizer inputs require exactly one declaration per update')
    row,=rows;absolute=plan.get('initial_optimizer_step',0)+step-1
    if row['previous_optimizer_step']!=absolute or row['literal_first_counter']!=(absolute==0):
        raise ValueError('Source optimizer input counter differs from its absolute update')
    expected=source_values(absolute,document['learning_rates'][absolute])
    if [field['role']for field in row['fields']]!=list(ROLES):
        raise ValueError('Source optimizer field declaration order changed')
    ports=[];selected=set()
    for field in row['fields']:
        role=field['role']
        if field!=field_identity(role,expected[role]):raise ValueError('Source optimizer field words differ from its declared schedule')
        begin=markers[f'step{step}_{role}_begin'];end=markers[f'step{step}_{role}_end']
        candidates=[event for event in plan['events']if begin<=event['call_id']<end
                    and event['kind']in('create_borrowed_host','create_owned_host')]
        if len(candidates)!=1:raise ValueError('Source optimizer field needs its unique marked creator')
        event,=candidates;payload,=event['host_payloads']
        if any(payload[key]!=field[key]for key in('shape','stride','itemsize','data_type_enum','bytes')):
            raise ValueError('Source optimizer field changed its complete typed ABI')
        source.seek(payload['offset']);raw=source.read(payload['bytes'])
        if hashlib.sha256(raw).hexdigest()!=field['sha256']:
            raise ValueError('Source optimizer creator does not contain its exact scheduled data')
        selected.add(event['call_id'])
        ports.append(dict(role=role,creator_call=event['call_id'],wrapper=event['outputs'][0],
            **{key:payload[key]for key in('shape','stride','itemsize','data_type_enum','bytes')},
            expected_HOST_bytes_sha256=field['sha256']))
    return ports,selected


def attach_optimizer_auxiliary(program,ordinary):
    if 'optimizer_data_inputs'not in program:return ordinary
    previous_update=getattr(ordinary,'for_update',None)
    def for_update(batch,active,*,optimizer_update,microbatch_index):
        if previous_update is not None:
            values=dict(previous_update(batch,active,optimizer_update=optimizer_update,microbatch_index=microbatch_index))
        else:
            values=dict(ordinary.for_contract(batch,active)if hasattr(ordinary,'for_contract')else ordinary(batch))
        values.update(optimizer_auxiliary(program,active,optimizer_update=optimizer_update,
            microbatch_index=microbatch_index))
        return values
    # Keep existing preparation behavior; add the explicit clocked protocol.
    ordinary.for_update=for_update
    return ordinary
