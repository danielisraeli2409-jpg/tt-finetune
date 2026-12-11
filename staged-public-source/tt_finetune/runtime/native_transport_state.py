"""Signed-word compiler transport checks for actual source optimizer arenas.

This validates exported storage and owner receipts, not an independent
numerical reference. It performs no training arithmetic or dtype conversion.
"""
from pathlib import Path


def physical_sample_spans(sample, *, arena_bytes, itemsize):
    """Actual tensor pages in each sampled bank group, including its tail."""
    page = sample['page_bytes']
    groups = sample['sampled_bank_groups']
    if (page != 1024 * itemsize or type(arena_bytes) is not int or arena_bytes <= 0
            or arena_bytes % page or sample['actual_arena_bytes'] != arena_bytes
            or not groups or any(type(group) is not int or group < 0 for group in groups)
            or groups != sorted(set(groups))
            or sample['initial_samples_unchanged_until_launch'] is not True):
        raise ValueError('Cold Native physical sample layout differs')
    span = 8 * page  # Existing qualified eight-bank physical ABI.
    result = []
    for group in groups:
        offset = group * span
        if offset >= arena_bytes:
            raise ValueError('Cold Native sample exceeds its actual physical owner')
        result.append((offset, min(span, arena_bytes - offset)))
    if sample['sample_bytes_each_generation'] != sum(count for _, count in result):
        raise ValueError('Cold Native physical sample byte count differs')
    return result


def transport_state_arenas(source, actual, physical):
    import torch
    expected = source['optimizer_state_dict']
    observed = actual['optimizer_state_dict']
    if 'optimizer_state_lanes' not in expected:
        left, right = expected['optimizer_state'], observed['optimizer_state']
        if (right.shape != left.shape or right.dtype != left.dtype
                or not torch.equal(right.view(torch.uint8), left.view(torch.uint8))):
            raise ValueError('Cold Native compiler changed full physical optimizer state')
        return [dict(value=left, path=Path(physical['path']))]
    from .dense_mixed_lane_update import MixedLaneTerminalLayout
    manifest = expected['native_typed_terminal_layout']
    layout = MixedLaneTerminalLayout.from_document(manifest)
    if (observed.get('native_typed_terminal_layout') != manifest
            or physical.get('terminal_layout') != manifest
            or 'optimizer_state' in expected or 'optimizer_state' in observed):
        raise ValueError('Cold Native plural state source layout or precision differs')
    left = layout.restore_payload(expected['optimizer_state_lanes'], saved_manifest=manifest)
    right = layout.restore_payload(observed['optimizer_state_lanes'], saved_manifest=manifest)
    records = physical.get('lanes')
    if not isinstance(records, list) or len(records) != len(left):
        raise ValueError('Cold Native physical exports omit an original state lane')
    arenas = []
    for lane, before, after, record in zip(manifest['lanes'], left, right, records, strict=True):
        if not torch.equal(before.contiguous().view(torch.uint8), after.contiguous().view(torch.uint8)):
            raise ValueError('Cold Native compiler changed full physical optimizer lane words')
        receipt = record['receipt']
        if (any(receipt.get(key) != lane[key] for key in ('lane', 'tensor_key', 'dtype', 'shape'))
                or type(receipt.get('state_label')) is not int):
            raise ValueError('Cold Native physical state receipt changes lane identity or owner')
        path = Path(record['path'])
        if path.is_symlink() or path.stat().st_size != before.numel()*before.element_size():
            raise ValueError('Cold Native physical state lane is truncated or redirected')
        arenas.append(dict(value=before, path=path, lane=lane['lane'], tensor_key=lane['tensor_key'],
                           dtype=lane['dtype'], label=receipt['state_label'],
                           terminal_layout_sha256=manifest['sha256']))
    return arenas


def physical_sample_arena(sample, arenas):
    if 'lane' not in arenas[0]:
        return arenas[0]
    matches = [arena for arena in arenas if all(sample.get(key) == arena[key]
               for key in ('lane', 'tensor_key', 'dtype', 'label', 'terminal_layout_sha256'))]
    if len(matches) != 1:
        raise ValueError('Cold Native ownership sample lacks its exact source lane and completed owner')
    return matches[0]
