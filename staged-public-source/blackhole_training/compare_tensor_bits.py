"""Strict host-side tensor evidence, including signed-zero distinctions."""
import torch


def compare(actual,expected):
    same_metadata = actual.dtype == expected.dtype and actual.shape == expected.shape
    if actual.device.type != 'cpu' or expected.device.type != 'cpu':
        raise ValueError('comparison must receive captured CPU tensors, outside device execution')
    finite = bool(actual.isfinite().all() and expected.isfinite().all())
    if not same_metadata:
        return dict(exact=False,bit_exact=False,value_exact=False,mismatches=None,
                    bit_mismatches=None,finite=finite,max_abs=None)
    left = actual.contiguous().reshape(-1).view(torch.uint8)
    right = expected.contiguous().reshape(-1).view(torch.uint8)
    different = (left!=right).reshape(-1,actual.element_size()).any(dim=1)
    bit_exact = not bool(different.any())
    return dict(exact=bit_exact,bit_exact=bit_exact,value_exact=torch.equal(actual,expected),
        mismatches=int(different.sum()),bit_mismatches=int(different.sum()),finite=finite,
        max_abs=float((actual.float()-expected.float()).abs().max()) if actual.numel() else 0.0)
