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
