"""Explicit public optimizer grouping and optional Source graph boundaries.

The canonical physical p/m/v arenas, global clipping order, precision and
mandatory ownership boundaries never change. Only requested nondefault
policies enter the additional grouping owner; defaults keep their old calls.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
import math

_ACTIVE=ContextVar('tt_finetune_native_execution_policy',default=None)


@dataclass(frozen=True)
class NativeExecutionPolicy:
    optimizer_layout:str='auto'
    optimizer_pack_bytes:int=1024*1024
    optimizer_packing_strategy:str='contiguous'
    execution_graph_layout:str='auto'
    experimental_fx_fusion:bool=False

    def __post_init__(self):
        if self.optimizer_layout not in ('auto','tile_packed','per_parameter'):
            raise ValueError('Unknown Native optimizer layout')
        if type(self.optimizer_pack_bytes)is not int or self.optimizer_pack_bytes<=0:
            raise ValueError('Native optimizer pack bytes must be positive')
        if self.optimizer_packing_strategy not in ('contiguous','shape_grouped'):
            raise ValueError('Unknown Native optimizer packing strategy')
        if self.execution_graph_layout not in ('auto','phase_split','monolithic'):
            raise ValueError('Unknown Native graph layout')
        if type(self.experimental_fx_fusion)is not bool:
            raise ValueError('Native FX fusion selection must be boolean')

    @property
    def custom_optimizer(self):
        return (self.optimizer_layout!='auto' or self.optimizer_pack_bytes!=1024*1024
            or self.optimizer_packing_strategy!='contiguous')

    @classmethod
    def from_config(cls,config):
        return cls(**{key:getattr(config,key,default)for key,default in (
            ('optimizer_layout','auto'),('optimizer_pack_bytes',1024*1024),
            ('optimizer_packing_strategy','contiguous'),('execution_graph_layout','auto'))},
            experimental_fx_fusion=bool(getattr(config,'tt_enable_torch_fx_fusion_pass',False)))

    def pack_granularity(self,itemsize):
        if type(itemsize)is not int or itemsize not in (2,4):
            raise ValueError('Native optimizer state must preserve its BF16/FP32 element width')
        tile_bytes=1024*itemsize
        effective=max(tile_bytes,(self.optimizer_pack_bytes//tile_bytes)*tile_bytes)
        return dict(requested_pack_bytes=self.optimizer_pack_bytes,
            effective_pack_bytes=effective,indivisible_parameter_tile_bytes=tile_bytes,
            minimum_tile_roundup=self.optimizer_pack_bytes<tile_bytes,
            scope='ONE_PARAMETER_PLANE_TILE_PAYLOAD_NOT_TOTAL_PHYSICAL_DRAM',
            actual_bank_alignment_private_buffers_and_capacity_guards_unchanged=True)

    def groups(self,regions,*,itemsize,physical):
        """Actual bounded groups, retaining source order within equal shapes.

        Physical segments are canonical page ranges; logical segments are
        (parameter_name, flat_begin, element_count). No numerical reduction is
        regrouped. per_parameter deliberately does not combine parameters.
        """
        tile=1024
        capacity=self.pack_granularity(itemsize)['effective_pack_bytes']//itemsize
        entries=[]
        for region in regions:
            name=region.parameter_name
            if not physical and name is None:continue
            key=tuple(region.logical_shape) if name is not None else ('inactive_padding',)
            count=(region.page_count*tile if physical else math.prod(region.logical_shape))
            entries.append((key,name,region.page_offset*tile if physical else 0,count))
        partitions=[]
        if self.optimizer_layout=='per_parameter':partitions=[[entry]for entry in entries]
        elif self.optimizer_packing_strategy=='shape_grouped':
            groups={}
            for entry in entries:groups.setdefault(entry[0],[]).append(entry)
            partitions=[groups[key]for key in sorted(groups,key=lambda key:(0,key)if all(type(n)is int for n in key)else(1,()))]
        else:partitions=[entries]
        result=[]
        for partition in partitions:
            pending=[];used=0
            for _,name,begin,count in partition:
                # Per-parameter mode keeps the actual original parameter
                # boundary, while allowing a large tensor to span safe packs.
                while count:
                    take=min(count,capacity-used)
                    pending.append((name,begin,take));used+=take;begin+=take;count-=take
                    if used==capacity:result.append(tuple(pending));pending=[];used=0
            if pending:result.append(tuple(pending))
        return tuple(result)


def current_policy():
    return _ACTIVE.get() or NativeExecutionPolicy()


def native_source_policy(function):
    @wraps(function)
    def run(*args,**kwargs):
        policy=NativeExecutionPolicy.from_config(kwargs['config'])
        token=_ACTIVE.set(policy)
        from .native_frontend_fx import source_fx_scope
        try:
            with source_fx_scope(policy.experimental_fx_fusion):
                return function(*args,**kwargs)
        finally:_ACTIVE.reset(token)
    return run


def compile_options(options,config):
    """Keep frontend-only controls out of the raw XLA/PJRT option surface."""
    if 'tt_enable_torch_fx_fusion_pass' in options:
        return {key:value for key,value in options.items()if key!='tt_enable_torch_fx_fusion_pass'}
    return options


def source_worker_options(config):
    """Preserve the old auto ABI; real Resident owners also consume config."""
    policy=NativeExecutionPolicy.from_config(config)
    if policy.execution_graph_layout=='monolithic':
        result=dict(fuse_step=True)
    else:
        result=dict(split_clip_optimizer=True,split_optimizer_phases=True,
            split_after_loss=True,**({'split_after_forward':True}if policy.execution_graph_layout=='phase_split'
                else{'auto_split_after_forward':True}))
    result['optimizer_tile_packed']=policy.optimizer_layout!='per_parameter'
    if policy.optimizer_pack_bytes!=1024*1024:result['optimizer_pack_bytes']=policy.optimizer_pack_bytes
    if policy.optimizer_packing_strategy!='contiguous':result['optimizer_packing_strategy']=policy.optimizer_packing_strategy
    return result


@dataclass(frozen=True)
class AdamWPageGroupPlan:
    """NoC page routing around the unchanged four accepted AdamW phases."""
    full_rows:int
    gradient_prefix_pages:int
    page_groups:tuple
    granularity:int=1

    def __post_init__(self):
        if (type(self.full_rows)is not int or self.full_rows<=0 or self.full_rows%32
                or type(self.gradient_prefix_pages)is not int or self.gradient_prefix_pages<0
                or type(self.granularity)is not int or self.granularity!=1 or not self.page_groups
                or 4*self.full_pages>=2**31 or self.gradient_prefix_pages+self.full_pages>=2**31):
            raise ValueError('Native page groups require exact original page geometry')
        ranges=[]
        for group in self.page_groups:
            if not group:raise ValueError('Native optimizer group is empty')
            for begin,pages in group:
                if type(begin)is not int or type(pages)is not int or begin<0 or pages<=0:
                    raise ValueError('Native optimizer group has invalid pages')
                ranges.append((begin,begin+pages))
        cursor=0
        for begin,end in sorted(ranges):
            if begin!=cursor:raise ValueError('Every original physical page must be covered exactly once')
            cursor=end
        if cursor!=self.full_pages:raise ValueError('Native optimizer groups do not cover the whole original arena')

    @property
    def full_pages(self):return self.full_rows//32
    @property
    def private_rows(self):return max(sum(count for _,count in group)*32 for group in self.page_groups)
    @property
    def state_shape(self):return self.full_rows*3,32
    @property
    def gradient_shape(self):return (self.gradient_prefix_pages+self.full_pages)*32,32
    @property
    def ranges(self):return tuple((index,sum(count for _,count in group)*32)for index,group in enumerate(self.page_groups))

    def page(self,index,local):
        for begin,count in self.page_groups[index]:
            if local<count:return begin+local
            local-=count
        raise ValueError('Local optimizer page is outside its group')

    def state_page(self,index,rows,page):
        count=rows//32
        if (index,rows)not in self.ranges or type(page)is not int or not 0<=page<3*count:
            raise ValueError('State page is outside its original p/m/v group')
        plane,local=divmod(page,count)
        return plane*self.full_pages+self.page(index,local)

    def page_expression(self,index,local):
        cursor=0;parts=[]
        for begin,count in self.page_groups[index]:
            parts.append((cursor+count,f'({begin}u + ({local}) - {cursor}u)'));cursor+=count
        result=parts[-1][1]
        for end,value in reversed(parts[:-1]):result=f'(({local}) < {end}u ? {value} : {result})'
        return result


def physical_page_plan(packed,policy):
    # A requested pack size is an upper bound. Preserve any independently
    # selected existing private-workspace limit by choosing smaller packs.
    from dataclasses import replace
    from .adamw_range_storage import selected_range_rows
    safe_rows=selected_range_rows(packed.trainable_pages.shape[0],granularity=1)
    if safe_rows is not None:
        policy=replace(policy,optimizer_pack_bytes=min(policy.optimizer_pack_bytes,
            safe_rows*32*packed.trainable_pages.element_size()))
    groups=policy.groups(packed.regions,itemsize=packed.trainable_pages.element_size(),physical=True)
    return AdamWPageGroupPlan(packed.trainable_pages.shape[0],packed.gradient_plan.scratch_pages,
        tuple(tuple((begin//1024,count//1024)for _,begin,count in group)for group in groups))
