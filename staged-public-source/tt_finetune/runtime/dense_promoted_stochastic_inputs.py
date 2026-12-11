"""Experimental shape-owned FP32 stochastic inputs; no RNG or model arithmetic.

Stage the existing CPU coefficient words in their actual consumer shapes. The
qualified compiler can lower a device-side flat slice/reshape through BF16 even
when its logical type is FP32. Do not repair that by rounding the reference.
"""
from dataclasses import dataclass
import math
import torch
import torch.nn.functional as F


def symbolic_ordinal_linear_inputs(sites):
    """Publish original FP32 coefficients with their unfiltered ordinals."""
    from .segmented_resident_engine import symbolic_frame_input

    return {row['path']: symbolic_frame_input(f'ordinal_site_{ordinal:06d}', row['shape'], torch.float32)
            for ordinal, row in enumerate(sites) if row['role'] != 'probability'}


def frozen_promoted_lookup(plan, index, input_ids, *, embedding_weight, device, boundary):
    """Bind a frozen lookup at its original device upload boundary."""
    from .segmented_resident_engine import (building_symbolic_streamed_graph,
                                            stream_fixed_lookup_input, symbolic_frame_input)

    _, weight, fixed = plan.lookups[index]
    if weight.requires_grad:
        raise ValueError('Promoted input lookup must actually be frozen')
    if fixed is None and building_symbolic_streamed_graph():
        if (weight.data_ptr(), weight.shape, weight.stride(), weight.dtype) != (
                embedding_weight.data_ptr(), embedding_weight.shape,
                embedding_weight.stride(), embedding_weight.dtype):
            raise ValueError('Ordinal token lookup must use the actual frozen embedding owner')
        return symbolic_frame_input('token_lookup_rows', (*input_ids.shape, weight.shape[1]), weight.dtype)
    value = F.embedding(input_ids if fixed is None else fixed, weight)
    lookup = value.to(device) if fixed is None else stream_fixed_lookup_input(plan, index, value, device)
    return boundary((lookup,))[0]


@dataclass(frozen=True)
class PreparedStochasticInputs:
    generation: int
    values: tuple


class StochasticInputStager:
    def __init__(self, sites, *, device, stage, chunk_size=4):
        self.device = torch.device(device)
        if type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError('stochastic staging needs a positive bounded chunk')
        self.chunk_size, self.stage = chunk_size, stage
        rows, paths, cursor = [], set(), 0
        for site in sites:
            path, shape = site['path'], tuple(site['shape'])
            elements, start = site['elements'], site['packed_start']
            if (not isinstance(path, str) or not path or path in paths or not shape
                    or any(type(n) is not int or n <= 0 for n in shape)
                    or type(start) is not int or start != cursor
                    or type(elements) is not int or elements != math.prod(shape)):
                raise ValueError('stochastic sites need unique complete contiguous physical geometry')
            rows.append((path, shape, start, elements))
            paths.add(path)
            cursor += elements
        if not rows:
            raise ValueError('stochastic staging needs actual observed sites')
        self.rows, self.elements = tuple(rows), cursor
        self.generation, self.pending = 0, None

    @torch.no_grad()
    def prepare(self, coefficient):
        if self.pending is not None:
            raise RuntimeError('unconsumed stochastic input generation')
        if (coefficient.device.type != 'cpu' or coefficient.dtype != torch.float32
                or coefficient.shape != (self.elements,) or coefficient.requires_grad
                or not bool(torch.isfinite(coefficient).all())):
            raise ValueError('stochastic staging requires complete finite CPU FP32 input words')
        return self.prepare_generated((path, coefficient[offset:offset + elements].reshape(shape).contiguous())
            for path, shape, offset, elements in self.rows)

    @torch.no_grad()
    def prepare_generated(self, inputs):
        """Bounded original-generator inputs, without a duplicate flat frame."""
        if self.pending is not None:
            raise RuntimeError('unconsumed stochastic input generation')
        inputs = iter(inputs)
        result = []
        for start in range(0, len(self.rows), self.chunk_size):
            rows = self.rows[start:start + self.chunk_size]
            host = []
            for path, shape, _, _ in rows:
                try:
                    name, value = next(inputs)
                except StopIteration as error:
                    raise ValueError('stochastic generator omitted an actual consumer') from error
                if (name != path or not isinstance(value, torch.Tensor) or value.device.type != 'cpu'
                        or value.dtype != torch.float32 or tuple(value.shape) != shape
                        or value.requires_grad or not bool(torch.isfinite(value).all())):
                    raise ValueError('stochastic generator changed actual finite CPU FP32 consumer inputs')
                host.append(value.contiguous())
            actual = tuple(self.stage(tuple(host)))
            if len(actual) != len(rows):
                raise ValueError('stochastic stage changed physical leaf count')
            for (path, shape, _, _), value in zip(rows, actual, strict=True):
                if value.shape != shape or value.dtype != torch.float32 or value.device != self.device:
                    raise ValueError('stochastic stage changed FP32 consumer geometry or device')
                result.append((path, value))
        if next(inputs, None) is not None:
            raise ValueError('stochastic generator added an unowned consumer')
        self.generation += 1
        self.pending = PreparedStochasticInputs(self.generation, tuple(result))
        return self.pending

    def consume(self, prepared):
        if prepared is not self.pending or not isinstance(prepared, PreparedStochasticInputs):
            raise RuntimeError('stochastic input owner/generation mismatch or repeated consumption')
        self.pending = None
        return dict(prepared.values)

