"""Source-word-exact logical parameter packing on the existing32-wide ABI.

Only pad/copy/view geometry changes. Arithmetic, dtype, parameter order and
all source numerical operations remain unchanged. Rank1 TILE padding that
expands physical width cannot be represented by an alias-only SDK view.
"""
import torch


def pack_source_optimizer_parameter(value,extent):
    count=value.numel()
    if (value.dtype not in(torch.bfloat16,torch.float32)or count<1
            or type(extent)is not int or extent<count or extent%1024):
        raise ValueError('Source optimizer packing requires original typed positive logical words and whole tile extent')
    if extent==count:
        # Preserve the already accepted whole-page program spelling.
        return torch.nn.functional.pad(value.reshape(-1),(0,0)).reshape(-1,32)
    remainder=count%32
    if remainder:
        # Only the <=31 real tail words enter a small rank2 border fill.
        # Do not expand the whole logical vector to a 32-by-N tile strip.
        flat=value.reshape(-1)
        prefix=count-remainder
        tail=torch.nn.functional.pad(flat[prefix:].reshape(1,remainder),(0,32-remainder))
        matrix=(torch.cat((flat[:prefix].reshape(-1,32),tail),dim=0)
                if prefix else tail)
    else:
        matrix=value.reshape(-1,32)
    rows=extent//32-matrix.shape[0]
    # Physical 32-wide rows, never an expanding rank1 TILE view.
    return torch.nn.functional.pad(matrix,(0,0,0,rows)).reshape(-1,32)
