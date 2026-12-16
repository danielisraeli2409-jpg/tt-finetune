"""Physical bank spread for interleaved device buffers, not tensor payload.

Mirror TT-Metal's calculate_bank_size_spread: every bank reserves the same
number of aligned pages, including banks with fewer useful tensor pages.
This is an allocation-size calculation, not a measured high-water mark.
"""


def interleaved_dram_bytes(size_bytes, page_bytes, *, bank_count, alignment_bytes):
    if (type(size_bytes) is not int or size_bytes < 0
            or any(type(value) is not int or value <= 0
                   for value in (page_bytes, bank_count, alignment_bytes))
            or size_bytes % page_bytes):
        raise ValueError('interleaved DRAM requires whole pages and positive actual bank/alignment geometry')
    pages = size_bytes // page_bytes
    pages_per_bank = (pages + bank_count - 1) // bank_count
    aligned_page = ((page_bytes + alignment_bytes - 1) // alignment_bytes) * alignment_bytes
    return pages_per_bank * aligned_page * bank_count


def physical_tensor_bytes(shape,dtype):
    import math
    import torch

    sizes={torch.bfloat16:2,torch.float32:4,torch.int32:4,torch.int64:8}
    if (not isinstance(shape,tuple) or len(shape)<2 or any(type(n) is not int or n<=0 for n in shape)
            or dtype not in sizes):
        raise ValueError('frozen-score physical storage needs actual tiled tensor shape/dtype')
    return math.prod(shape[:-2])*((shape[-2]+31)//32)*((shape[-1]+31)//32)*1024*sizes[dtype]


def tiled_interleaved_dram_bytes(shape,dtype,*,bank_count,alignment_bytes):
    """Reserve complete bank-aligned TILE buffers, not just useful tile bytes."""
    payload=physical_tensor_bytes(shape,dtype)
    page=physical_tensor_bytes((32,32),dtype)
    return interleaved_dram_bytes(payload,page,bank_count=bank_count,alignment_bytes=alignment_bytes)
