"""Seal finite one-shot source rows before deriving an epoch training horizon.

Cache rows before epoch shuffle, tokenization and packing. Replaying final
epoch-zero batches would silently change later epochs' preparation semantics.
This is bounded HOST input preparation; it adds no device execution path.
"""
from copy import copy
import json
from pathlib import Path
import shutil

from ..text_data.core import DataContractError, atomic_file, dumps, write_json
from ..text_data.sources import TextDataset
from .native_input_tape import digest


def seal_finite_source(plan, directory, *, max_bytes):
    if plan.dataset.replayable:
        return plan
    if not (plan.dataset.finite or plan.sample_limit is not None):
        raise DataContractError('Epoch training needs a finite source or an explicit sample limit')
    if type(max_bytes) is not int or max_bytes < 1:
        raise DataContractError('Finite source staging requires a positive disk byte budget')
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    original = dict(plan=plan.fingerprint, source=plan.dataset.fingerprint,
                    contract=plan.contract)
    rows = plan.dataset if plan.sample_limit is None else plan.dataset.take(plan.sample_limit)
    payload = directory / 'source.jsonl'
    count = size = 0
    with atomic_file(payload, overwrite=False) as stream:
        for row in rows:
            encoded = dumps(row) + '\n'
            extent = len(encoded.encode())
            size += extent
            if size > max_bytes:
                raise OSError('HOST RESOURCE LIMIT: finite source rows exceed the input archive disk budget')
            if shutil.disk_usage(directory).free < extent + 1024**3:
                raise OSError('HOST RESOURCE LIMIT: finite source staging requires 1 GiB free disk reserve')
            stream.write(encoded)
            count += 1
    if count == 0:
        raise DataContractError('Finite source has no actual rows for epoch training')
    receipt = dict(schema='tt-native-finite-source-v1', origin=original,
                   records=count, payload=dict(path=payload.name, bytes=payload.stat().st_size,
                                               sha256=digest(payload)),
                   frozen_before_epoch_shuffle_tokenization_and_packing=True,
                   original_external_source_recreated=False)
    document = dumps(receipt) + '\n'
    extent = len(document.encode())
    if size + extent > max_bytes or shutil.disk_usage(directory).free < extent + 1024**3:
        raise OSError('HOST RESOURCE LIMIT: finite source receipt exceeds safe disk headroom')
    manifest = directory / 'source.json'
    write_json(manifest, receipt, overwrite=False)
    seal = dict(path=str(manifest.resolve()), sha256=digest(manifest))

    def replay():
        if (manifest.is_symlink() or payload.is_symlink() or digest(manifest) != seal['sha256']
                or payload.stat().st_size != size or digest(payload) != receipt['payload']['sha256']):
            raise DataContractError('Finite Native source archive changed before epoch preparation')
        with payload.open() as stream:
            for line in stream:
                yield json.loads(line)

    cached = copy(plan)
    cached.dataset = TextDataset(replay, dict(native_finite_source=seal,
        original_source=original['source']), replayable=True, finite=True, count=count,
        composition=plan.dataset.composition)
    cached.native_finite_source = seal
    return cached
