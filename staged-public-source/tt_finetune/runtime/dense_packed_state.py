"""Variable-role logical/physical adapter state for a future dense owner.

The accepted seven-projection ABI is untouched. Fused-QKV and ordinary MLPs
need their real parameter set, not fake gate slots or split adapter factors.
This component owns packing only: native execution/admission is separate.
Frozen operands remain zero-copy handles in DenseCanonicalState.
"""
from dataclasses import dataclass
import hashlib
import json
from typing import Mapping

import torch
import torch.nn.functional as F

from .dense_state import DenseCanonicalState, frozen_projection_only
from .packed_state import PackedStateRegion, _stream_packed_tile_pages
from tt_finetune.kernels.optimizer_gradient_arena_planner import GradientArenaSlice


@dataclass(frozen=True)
class DenseVectorStateRegion(PackedStateRegion):
    """Original vector shape beside its explicit tiled matrix representation.

    Legacy matrix-region serialization and offsets stay unchanged. A vector
    is not an invented LoRA factor and retains its source shape at every API.
    """
    parameter_shape: tuple[int,...]
    semantic_role: str


@dataclass(frozen=True)
class DenseGradientLayout:
    slices: tuple[GradientArenaSlice, ...]
    total_pages: int
    scratch_pages: int = 0
    row_norm_indices: tuple[int,...] = ()

    def __post_init__(self):
        cursor = self.scratch_pages
        if (isinstance(cursor,bool) or not isinstance(cursor,int) or cursor < 0 or not self.slices
                or isinstance(self.total_pages,bool) or not isinstance(self.total_pages,int)
                or self.total_pages <= cursor):
            raise ValueError('dense gradient layout requires a nonnegative prefix and actual regions')
        names = set()
        for region in self.slices:
            rows,columns = region.logical_shape
            if (not isinstance(region.name,str) or not region.name or region.name in names
                    or isinstance(region.page_offset,bool) or not isinstance(region.page_offset,int)
                    or isinstance(region.page_count,bool) or not isinstance(region.page_count,int)
                    or region.page_offset != cursor
                    or any(isinstance(v,bool) or not isinstance(v,int) or v <= 0 or v%32 for v in (rows,columns))
                    or region.page_count != rows*columns//1024):
                raise ValueError('dense gradient regions must be unique, tiled and form a dense stream')
            names.add(region.name)
            cursor = region.page_stop
        if cursor != self.total_pages:
            raise ValueError('dense gradient layout does not match its complete page stream')
        if (type(self.row_norm_indices)is not tuple or any(type(i)is not int or not 0<=i<len(self.slices)
                or self.slices[i].logical_shape[0]!=32 for i in self.row_norm_indices)
                or self.row_norm_indices!=tuple(sorted(set(self.row_norm_indices)))):
            raise ValueError('vector norms require unique actual one-row tile regions')

    @property
    def gradient_pages(self):
        return self.total_pages-self.scratch_pages

    @property
    def sha256(self):
        value = dict(prefix=self.scratch_pages,total=self.total_pages,
            regions=[(r.name,r.page_offset,r.page_count,r.logical_shape) for r in self.slices])
        if self.row_norm_indices:value['source_rank_one_norm_indices']=self.row_norm_indices
        return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

    @property
    def physical_shape(self):
        return self.total_pages*32,32


@dataclass(frozen=True)
class DenseAdapterGeometry:
    layers: int
    batch_size: int
    sequence_length: int
    hidden_features: int
    intermediate_features: int
    query_features: int
    kv_features: int
    physical_rank: int | None
    logical_ranks: tuple[int,...]


@dataclass(frozen=True)
class DensePackedAdapters:
    canonical: DenseCanonicalState
    trainable_pages: torch.Tensor
    regions: tuple[PackedStateRegion, ...]
    gradient_plan: DenseGradientLayout
    abi_version: str = 'dense_adapters_v1'
    execution_shape: DenseAdapterGeometry | None = None

    @property
    def shape(self):
        if self.execution_shape is None:
            raise ValueError('dense execution requires an explicit actual physical bucket')
        return self.execution_shape

    @property
    def norm_parameter_order(self):
        return self.canonical.parameter_order

    def global_norm_scalar_order(self):
        indices = {r.parameter_name:i for i,r in enumerate(self.regions)if r.parameter_name is not None}
        if set(indices) != set(self.norm_parameter_order) or len(indices) != sum(r.parameter_name is not None for r in self.regions):
            raise ValueError('dense global norm requires every actual trainable exactly once')
        return tuple(indices[name] for name in self.norm_parameter_order)

    def logical_state(self, pages=None):
        pages = self.trainable_pages if pages is None else pages
        self._validate_pages(pages)
        return self._unpack_parameters(pages)

    def logical_optimizer_parameters(self, state):
        """Read each parameter directly from the device AdamW arena's first plane."""
        rows, columns = self.trainable_pages.shape
        if state.shape != (3 * rows, columns) or state.dtype != self.trainable_pages.dtype:
            raise ValueError('dense AdamW arena differs from its parameter and moment planes')
        return self._unpack_parameters(state)

    def _unpack_parameters(self, pages):
        result = {}
        for region in self.regions:
            if region.parameter_name is None:continue
            rows,columns = region.physical_shape
            tiles = pages[region.page_offset*32:(region.page_offset+region.page_count)*32]
            matrix = tiles.reshape(rows//32,columns//32,32,32).permute(0,2,1,3).reshape(rows,columns)
            logical_rows,logical_columns = region.logical_shape
            value=matrix[:logical_rows,:logical_columns]
            result[region.parameter_name] = value.reshape(region.parameter_shape)if isinstance(region,DenseVectorStateRegion)else value
        return result

    logical_gradients = logical_state

    def _validate_pages(self, pages):
        if pages.shape != self.trainable_pages.shape or pages.dtype != self.trainable_pages.dtype:
            raise ValueError('dense pages have incompatible physical geometry or dtype')

    def pack_logical_gradients(self, values: Mapping[str,torch.Tensor]):
        if set(values) != {r.parameter_name for r in self.regions if r.parameter_name is not None}:
            raise ValueError('dense gradients must represent the exact current parameter set')
        matrices = []
        first_device = next(iter(values.values())).device
        for region in self.regions:
            if region.parameter_name is None:
                matrices.append(torch.zeros(region.physical_shape,dtype=self.trainable_pages.dtype,device=first_device))
                continue
            value = values[region.parameter_name]
            shape=region.parameter_shape if isinstance(region,DenseVectorStateRegion)else region.logical_shape
            if value.shape != shape or value.dtype != self.trainable_pages.dtype:
                raise ValueError('dense gradient logical shape/dtype differs from its parameter')
            first_device = value.device if first_device is None else first_device
            if value.device != first_device:
                raise ValueError('dense gradients must share one device')
            rows,columns = region.logical_shape
            value=value.reshape(rows,columns)
            physical_rows,physical_columns = region.physical_shape
            matrices.append(F.pad(value,(0,physical_columns-columns,0,physical_rows-rows)))
        # CPU direct copies are intentionally not used for lazy XLA gradients:
        # their functional concatenate has no mutable alias/DPS assumption.
        if first_device.type in ('cpu','meta'):
            return _stream_packed_tile_pages(matrices)
        tiled = [v.reshape(v.shape[0]//32,32,v.shape[1]//32,32).permute(0,2,1,3).reshape(-1,32)
                 for v in matrices]
        return torch.cat(tiled)


def pack_dense_adapters(canonical: DenseCanonicalState,*,sequence_length=None,batch_size=1,
                        global_observation=None,functional_forward=None,promoted_profile=None):
    if global_observation is not None and (sequence_length is None or any(
            p.ia3_scale is not None or p.lora_dropout_source_module is not None for p in canonical.projections)):
        raise ValueError('global edge packing requires its plain LoRA execution geometry')
    if (any(p.lora_dropout_source_module is not None for p in canonical.projections)
            and any(value.dtype==torch.float32 for value in canonical.logical_state().values())):
        from dataclasses import replace
        from .dense_typed_state import pack_dense_matrix_parameters
        values=canonical.logical_state()
        if any(value.dtype!=torch.float32 or value.ndim!=2 for value in values.values()):
            raise ValueError('FP32 LoRA dropout needs actual homogeneous matrix state;typed mixed/vector state remains separate')
        packed=pack_dense_matrix_parameters(values,parameter_order=canonical.parameter_order)
        execution_shape=None
        if sequence_length is not None:
            from .dense_batch_geometry import compiled_dense_batch_candidate
            if (type(sequence_length)is not int or sequence_length<=0 or sequence_length%32
                    or not compiled_dense_batch_candidate(canonical,batch_size)):
                raise ValueError('FP32 LoRA dropout requires its actual represented physical bucket')
            d=canonical.architecture;ranks=tuple(p.logical_rank for p in canonical.projections)
            from .physical_geometry import RankGeometry
            execution_shape=DenseAdapterGeometry(len(canonical.layers),batch_size,sequence_length,
                d.hidden_size,d.intermediate_size,d.attention_heads*d.head_dimension,
                d.kv_heads*d.head_dimension,RankGeometry(max(ranks)).physical_rank,ranks)
        return replace(packed,canonical=canonical,execution_shape=execution_shape)
    if any(p.ia3_scale is not None for p in canonical.projections):
        from dataclasses import replace
        from .dense_typed_state import pack_dense_matrix_parameters
        if any(p.lora_a is not None or p.lora_b is not None for p in canonical.projections):
            raise ValueError('Homogeneous IA3 packing cannot invent or merge LoRA slots')
        values=canonical.logical_state()
        packed=pack_dense_matrix_parameters(values,parameter_order=canonical.parameter_order)
        typed=[]
        for region in packed.regions:
            typed.append(region if region.parameter_name is None else DenseVectorStateRegion(
                **vars(region),parameter_shape=tuple(values[region.parameter_name].shape),semantic_role='ia3_scale'))
        execution_shape=None
        if sequence_length is not None:
            from .dense_batch_geometry import compiled_dense_batch_candidate
            if (type(sequence_length)is not int or sequence_length<=0 or sequence_length%32
                    or not compiled_dense_batch_candidate(canonical,batch_size)):
                raise ValueError('Typed dense execution requires its actual represented physical bucket')
            d=canonical.architecture
            execution_shape=DenseAdapterGeometry(len(canonical.layers),batch_size,sequence_length,
                d.hidden_size,d.intermediate_size,d.attention_heads*d.head_dimension,
                d.kv_heads*d.head_dimension,None,())
        return replace(packed,canonical=canonical,regions=tuple(typed),execution_shape=execution_shape)
    from .dense_batch_geometry import compiled_dense_batch_candidate
    from .dense_compiled_dropout_selection import verify_functional_forward_geometry
    verified_functional=verify_functional_forward_geometry(
        functional_forward,canonical,batch_size,sequence_length)
    verified_promoted=False
    if promoted_profile is not None:
        from .dense_ordinal_affine_engine import verify_promoted_ordinal_geometry
        verified_promoted=verify_promoted_ordinal_geometry(promoted_profile,canonical,batch_size,sequence_length)
    execution_shape = None
    if sequence_length is not None:
        if global_observation is not None:
            # An exact global caller proves shape for packing. The decoder
            # chain still needs its own numerical and physical admission.
            from .dense_global_causal_edges import validate_global_observation
            validate_global_observation(canonical,global_observation,batch_size=batch_size,
                sequence_length=sequence_length)
        if (isinstance(sequence_length,bool) or not isinstance(sequence_length,int)
                or sequence_length <= 0 or sequence_length%32 or type(batch_size)is not int or batch_size<=0
                or global_observation is None and not (verified_functional or verified_promoted)
                and not compiled_dense_batch_candidate(canonical,batch_size)):
            raise ValueError('dense adapter execution requires actual tiled sequence and represented batch')
        d = canonical.architecture
        ranks = tuple(p.logical_rank for p in canonical.projections if not frozen_projection_only(p))
        from .physical_geometry import RankGeometry
        execution_shape = DenseAdapterGeometry(len(canonical.layers),batch_size,sequence_length,
            d.hidden_size,d.intermediate_size,d.attention_heads*d.head_dimension,d.kv_heads*d.head_dimension,
            RankGeometry(max(ranks)).physical_rank,ranks)
    matrices,regions,slices,row_norm_indices = [],[],[],[]
    cursor = 0
    groups = tuple((layer.index,layer.projections) for layer in canonical.layers)
    if canonical.global_projections:
        groups += ((-1,canonical.global_projections),)
    for layer_index,projections in groups:
        for projection in projections:
            if frozen_projection_only(projection):
                continue
            for side,name,value in (('a',projection.a_parameter_name,projection.lora_a),
                                    ('b',projection.b_parameter_name,projection.lora_b)):
                rows,columns = value.shape
                physical_rows,physical_columns = ((v+31)//32*32 for v in (rows,columns))
                matrix = F.pad(value,(0,physical_columns-columns,0,physical_rows-rows))
                pages = physical_rows*physical_columns//1024
                short_name = projection.role+'_'+side
                regions.append(PackedStateRegion(layer_index,short_name,name,tuple(value.shape),
                    (physical_rows,physical_columns),cursor,pages))
                slices.append(GradientArenaSlice(f'layer{layer_index}.{short_name}',cursor,pages,
                    (physical_rows,physical_columns)))
                matrices.append(matrix)
                cursor += pages
    # Append new typed slots after all historical A/B slots. Source norm order
    # remains canonical.parameter_order, independently of physical placement.
    for layer_index,projections in groups:
        for projection in projections:
            name=projection.trainable_bias_parameter_name
            if name is None:continue
            value=projection.bias
            if value is None or value.ndim!=1 or value.dtype!=torch.bfloat16:
                raise ValueError('trainable bias region requires its observed BF16 vector')
            columns=value.numel();physical_columns=(columns+31)//32*32
            matrix=F.pad(value.reshape(1,-1),(0,physical_columns-columns,0,31))
            pages=physical_columns//32;short_name=projection.role+'_bias'
            regions.append(DenseVectorStateRegion(layer_index,short_name,name,(1,columns),(32,physical_columns),
                cursor,pages,tuple(value.shape),'projection_bias'))
            row_norm_indices.append(len(slices))
            slices.append(GradientArenaSlice(f'layer{layer_index}.{short_name}',cursor,pages,(32,physical_columns)))
            matrices.append(matrix);cursor+=pages
    for layer_index,projections in groups:
        for projection in projections:
            name=projection.dora_magnitude_parameter_name
            if name is None:continue
            value=projection.dora_magnitude
            if value is None or value.ndim!=1 or value.dtype!=torch.bfloat16:
                raise ValueError('DoRA magnitude region requires its observed BF16 vector')
            columns=value.numel();physical_columns=(columns+31)//32*32
            matrix=F.pad(value.reshape(1,-1),(0,physical_columns-columns,0,31))
            pages=physical_columns//32;short_name=projection.role+'_magnitude'
            regions.append(DenseVectorStateRegion(layer_index,short_name,name,(1,columns),(32,physical_columns),
                cursor,pages,tuple(value.shape),'dora_magnitude'))
            row_norm_indices.append(len(slices))
            slices.append(GradientArenaSlice(f'layer{layer_index}.{short_name}',cursor,pages,(32,physical_columns)))
            matrices.append(matrix);cursor+=pages
    if row_norm_indices and cursor%8:
        pages=8-cursor%8;shape=(pages*32,32)
        regions.append(PackedStateRegion(-1,'state_alignment',None,shape,shape,cursor,pages))
        slices.append(GradientArenaSlice('state_alignment',cursor,pages,shape))
        matrices.append(torch.zeros(shape,dtype=matrices[0].dtype,device=matrices[0].device));cursor+=pages
    if not matrices:
        raise ValueError('dense packed adapters require actual trainable projections')
    packed = DensePackedAdapters(canonical,_stream_packed_tile_pages(matrices),tuple(regions),
                                DenseGradientLayout(tuple(slices),cursor,row_norm_indices=tuple(row_norm_indices)),execution_shape=execution_shape)
    packed.global_norm_scalar_order()
    return packed
