"""Cached TTNN tiled-reshape mapping storage, not tensor or attention data.

Mirror the qualified reshape_view mapping algorithm and its segment-padding
spelling. Width-preserving batch/row merges need only a bounded set of row
alignment classes, not enumeration of the vocabulary or every output tile.
No runtime loading, tensor allocation, operator change or model-name routing.
"""
from dataclasses import dataclass
from functools import cached_property
import math

from .interleaved_dram import interleaved_dram_bytes


def _face_offset(row, column):
    row %= 32;column %= 32
    return ((row//16)*2+column//16)*256+(row%16)*16+column%16


def _page_segments(input_shape, output_shape, channel, row, column):
    """Length of the runtime's per-input-page-padded segment map for one tile."""
    _ic,ih,width=input_shape;_oc,oh,_ow=output_shape
    tiles_w=(width+31)//32;tiles_h=(ih+31)//32
    counts={};previous=None
    for h in range(row,min(row+32,oh)):
        global_row=channel*oh+h;ci,hi=divmod(global_row,ih)
        for w in range(column,min(column+32,width)):
            page=ci*tiles_h*tiles_w+(hi//32)*tiles_w+w//32
            source,destination=_face_offset(hi,w),_face_offset(h,w)
            if previous is None or previous!=(page,source-1,destination-1):
                counts[page]=counts.get(page,0)+1
            previous=(page,source,destination)
    return max(counts.values())*len(counts)


@dataclass(frozen=True)
class TiledReshapeMappingPlan:
    input_shape:tuple[int,int,int]
    output_shape:tuple[int,int,int]
    bank_count:int=8
    dram_alignment_bytes:int=64
    l1_alignment_bytes:int=16

    def __post_init__(self):
        if (any(type(s) is not tuple or len(s)!=3 or any(type(n) is not int or n<=0 for n in s)
                for s in (self.input_shape,self.output_shape))
                or math.prod(self.input_shape)!=math.prod(self.output_shape)
                or self.input_shape[-1]!=self.output_shape[-1]
                or any(type(n) is not int or n<=0 for n in
                    (self.bank_count,self.dram_alignment_bytes,self.l1_alignment_bytes))):
            raise ValueError('reshape memory needs equal-volume width-preserving rank3 geometry and positive hardware alignment')
        if self.input_shape!=self.output_shape and min(self.input_shape[0],self.output_shape[0])!=1:
            raise NotImplementedError('reshape mapping memory currently represents an actual batch/row merge or split')

    @property
    def mapping_required(self):
        return (self.input_shape!=self.output_shape
            and not (self.input_shape[1]%32==self.output_shape[1]%32==0))

    def representative_pages(self):
        """Cover all boundary/interior phases modulo the physical tile height."""
        ic,ih,width=self.input_shape;oc,oh,_=self.output_shape
        columns={0,((width-1)//32)*32}
        pages=set()
        if oc==1:
            cycle=32//math.gcd(ih,32)
            rows={0,((oh-1)//32)*32}
            for channel in range(min(ic,cycle+1)):
                boundary=channel*ih
                for delta in (-32,0,32,64):
                    row=((boundary+delta)//32)*32
                    if 0<=row<oh:rows.add(row)
            for row in rows:
                for column in columns:pages.add((0,row,column))
        else:
            cycle=32//math.gcd(oh,32)
            channels=set(range(min(oc,cycle)))|{oc-1}
            rows={0,((oh-1)//32)*32}
            if oh>32:rows.add(32)
            for channel in channels:
                for row in rows:
                    for column in columns:pages.add((channel,row,column))
        return tuple(sorted(pages))

    @cached_property
    def maximum_segments(self):
        if not self.mapping_required:return 0
        return max(_page_segments(self.input_shape,self.output_shape,*p)
            for p in self.representative_pages())

    @property
    def padded_segments(self):
        segments=self.maximum_segments
        # Deliberately reproduce the qualified runtime, NOT a substituted ceil.
        return segments+segments%self.l1_alignment_bytes

    @property
    def output_pages(self):
        c,h,w=self.output_shape
        return c*((h+31)//32)*((w+31)//32)

    @property
    def page_bytes(self):return 4*4*self.padded_segments  # four uint32 words/segment

    @property
    def physical_bytes(self):
        if not self.mapping_required:return 0
        return interleaved_dram_bytes(self.output_pages*self.page_bytes,self.page_bytes,
            bank_count=self.bank_count,alignment_bytes=self.dram_alignment_bytes)

    def provenance(self):
        return dict(contract='ttnn_width_preserving_tiled_reshape_cached_mapping_v1',
            input_shape=list(self.input_shape),output_shape=list(self.output_shape),
            dtype='torch.int32',layout='ROW_MAJOR',tile=[32,32],face=[16,16],
            mapping_required=self.mapping_required,output_pages=self.output_pages,
            maximum_segments_per_output_page=self.maximum_segments,
            padded_segments_per_output_page=self.padded_segments,mapping_page_bytes=self.page_bytes,
            physical_DRAM_bytes=self.physical_bytes,interleaved_banks=self.bank_count,
            dram_alignment_bytes=self.dram_alignment_bytes,l1_alignment_bytes=self.l1_alignment_bytes,
            qualified_runtime_segment_padding_NOT_rewritten=True,
            lifetime='cached_workload_descriptor_until_eviction',
            mapping_metadata_NOT_attention_scores_or_probabilities=True,
            estimate_NOT_measured_allocation=True)
