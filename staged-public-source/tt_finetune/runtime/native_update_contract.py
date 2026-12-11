"""Typed input ABI for an ordered optimizer-update window.

Microbatch zero keeps legacy role names. Later microbatches have explicit
namespaced wire roles; no inactive/dummy microbatch is silently executed.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from ..text_data.core import EngineIntegrationError, identity


def microbatch_role(index, role):
    if type(index) is not int or index < 0:
        raise EngineIntegrationError('Native microbatch index must be nonnegative')
    return role if index == 0 else f'micro{index}.'+role


def split_microbatch_role(role):
    if not isinstance(role, str):
        raise EngineIntegrationError('Native input role must be a string')
    match = re.fullmatch(r'micro([1-9][0-9]*)\.(.+)', role)
    if match:
        return int(match[1]), match[2]
    if re.match(r'micro[0-9]+\.', role):
        raise EngineIntegrationError('Native microbatch wire role is not canonical')
    return 0, role


@dataclass(frozen=True)
class NativeUpdateContract:
    microbatches: tuple
    ports: tuple

    @property
    def geometries(self):
        return tuple((item.batch_size,item.sequence_length) for item in self.microbatches)

    @property
    def divisor(self):
        return len(self.microbatches)

    @property
    def fingerprint(self):
        return identity(dict(contract='ORDERED_NATIVE_OPTIMIZER_UPDATE_INPUTS_V1',
            microbatches=[item.fingerprint for item in self.microbatches], ports=self.ports))


@dataclass(frozen=True)
class NativeUpdateContracts:
    batch_size: int
    sequence_length: int
    accumulation: int
    contracts: tuple

    @classmethod
    def from_program(cls, program, *, attention_mask, capabilities=()):
        from .native_prepared_data import NativeDataContract
        envelope=program['geometry']
        from .native_adapter_geometry import validate_rank
        try:validate_rank(envelope.get('R'),program.get('adapter_geometry'))
        except ValueError as error:raise EngineIntegrationError(str(error))from error
        if (set(envelope)!={'R','B','S'} or any(type(envelope[axis])is not int
                or envelope[axis]<1 for axis in ('B','S')) or envelope['S']<2):
            raise EngineIntegrationError('Native update envelope requires actual positive R/B/S')
        accumulation=program.get('gradient_accumulation_steps')
        rows=program['input_window_variants']
        if (type(accumulation) is not int or accumulation<1 or not isinstance(rows,list) or not rows):
            raise EngineIntegrationError('Native optimizer-window variants require actual accumulation and ports')
        contracts=[];seen=set()
        for row in rows:
            if set(row)!={'microbatch_geometries','ports'}:
                raise EngineIntegrationError('Native optimizer-window variant contains unknown or missing fields')
            geometries=row['microbatch_geometries']
            if not isinstance(geometries,list) or not 1<=len(geometries)<=accumulation:
                raise EngineIntegrationError('Native optimizer-window count exceeds its accumulation contract')
            grouped=[[] for _ in geometries];last_index=0
            for port in row['ports']:
                index,role=split_microbatch_role(port['role'])
                if index>=len(geometries) or index<last_index:
                    raise EngineIntegrationError('Native microbatch wire ports are missing or reordered')
                last_index=index
                grouped[index].append({**port,'role':role})
            micros=[]
            for geometry,ports in zip(geometries,grouped,strict=True):
                if (set(geometry)!={'R','B','S'} or geometry['R']!=envelope['R']
                        or any(type(geometry[axis])is not int or not 0<geometry[axis]<=envelope[axis]
                               for axis in ('B','S'))):
                    raise EngineIntegrationError('Native microbatch geometry exceeds its actual envelope')
                micros.append(NativeDataContract.from_program(dict(geometry=geometry,ports=ports),
                    attention_mask=attention_mask,capabilities=capabilities))
            key=tuple((item.batch_size,item.sequence_length)for item in micros)
            if key in seen:
                raise EngineIntegrationError('Native optimizer-window geometry is ambiguous or duplicated')
            seen.add(key)
            ports=tuple((microbatch_role(index,port[0]),*port[1:])
                for index,item in enumerate(micros) for port in item.ports)
            # Validate the complete wire namespace with the same length/ASCII
            # constraints as legacy ports, including longer microN prefixes.
            if any(not name.isascii() or '\0'in name or not 0<len(name)<64 for name,*_ in ports):
                raise EngineIntegrationError('Native microbatch wire role exceeds its exact C ABI')
            contracts.append(NativeUpdateContract(tuple(micros),ports))
        return cls(envelope['B'],envelope['S'],accumulation,tuple(contracts))

    @property
    def fingerprint(self):
        return identity(dict(contract='EXACT_NATIVE_UPDATE_WINDOW_ABI_VARIANTS_V2_CANONICAL_ROSTER',
            B=self.batch_size,S=self.sequence_length,accumulation=self.accumulation,
            variants=sorted(item.fingerprint for item in self.contracts)))

    @property
    def attention_mask(self):
        return self.contracts[0].microbatches[0].attention_mask

    @property
    def capabilities(self):
        return self.contracts[0].microbatches[0].capabilities

    def for_geometries(self, geometries):
        key=tuple(tuple(shape)for shape in geometries)
        found=[item for item in self.contracts if item.geometries==key]
        if len(found)!=1:
            raise EngineIntegrationError('Actual Native update window has no compiled ordered ABI')
        return found[0]

    def for_window(self,batches):
        return self.for_geometries([(len(batch.input_ids),len(batch.input_ids[0]))for batch in batches])


def update_window_abi(real, *, rank, envelope=None,adapter_geometry=None):
    """Emit only actual ordered Source windows, with a shared role registry."""
    accumulation=real['gradient_accumulation_steps']
    variants=[];seen={};frames=[];registry={}
    for index,frame in enumerate(real['frames'],1):
        geometries=frame.get('microbatch_geometries')
        if (frame.get('step')!=index or not isinstance(geometries,list) or not geometries
                or frame.get('loss_divisor')!=len(geometries)):
            raise EngineIntegrationError('Native ABI requires consecutive actual Source optimizer windows')
        ports=[{key:port[key]for key in ('role','bytes','itemsize','data_type_enum','shape','stride')}
               for port in frame['ports']]
        key=tuple(tuple(shape)for shape in geometries)
        row=dict(microbatch_geometries=[dict(R=rank,B=shape[0],S=shape[1])for shape in geometries],ports=ports)
        if key in seen:
            slot=seen[key]
            if variants[slot]!=row:
                raise EngineIntegrationError('Same Native update signature changed its typed port layout')
        else:
            slot=len(variants);seen[key]=slot;variants.append(row)
        for port in ports:
            old=registry.setdefault(port['role'],port)
            if (old['itemsize'],old['data_type_enum'])!=(port['itemsize'],port['data_type_enum']):
                raise EngineIntegrationError('Native input role changed precision across update windows')
        frames.append(dict(step=index,variant=slot))
    if not variants:
        raise EngineIntegrationError('Native window ABI requires actual Source frames')
    actual=dict(R=rank,B=max(g['B']for row in variants for g in row['microbatch_geometries']),
                S=max(g['S']for row in variants for g in row['microbatch_geometries']))
    result=dict(geometry=actual if envelope is None else dict(envelope),
        gradient_accumulation_steps=accumulation,input_window_variants=variants,
        source_input_window_frames=frames,
        **(dict(adapter_geometry=adapter_geometry)if adapter_geometry is not None else{}))
    NativeUpdateContracts.from_program(result,attention_mask='explicit',
        capabilities={'compact_attention_context_v1','attention_mask_v1'})
    result['input_port_registry']=list(registry.values())
    return result
