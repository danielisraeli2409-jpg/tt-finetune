from dataclasses import replace
from types import SimpleNamespace

import pytest

from tt_finetune.runtime.public_attention_memory_policy import public_native_attention_memory_scope
from tt_finetune.runtime.streamed_compiled_replay import HEAD_RMS_SAFE_STREAMED_CONTRACT, streamed_numerical_memory_selection
from tt_finetune.runtime.streamed_memory import StreamedStorageGeometry
from tt_finetune.runtime.streamed_memory_admission import estimate_streamed_memory


def test_completed_bucket_replay_does_not_retain_its_private_allowance():
    geometry = StreamedStorageGeometry(layers=36, hidden_features=4096, intermediate_features=12288,
        query_features=4096, kv_features=1024, head_dimension=128, logical_rank=75, physical_rank=96,
        sequence_length=3168, batch_size=1, norm_kind='rms_norm', qk_norm=True, rotary_layers=36)
    buckets = (512, 1088, 2112, 3168)
    with public_native_attention_memory_scope(SimpleNamespace(use_tt=True, lora_backend='native_experimental')):
        variants = [
            streamed_numerical_memory_selection(replace(geometry, sequence_length=sequence),
                HEAD_RMS_SAFE_STREAMED_CONTRACT, buckets, numerical_family='original_tt')
            for sequence in buckets
        ]
    reserves = tuple((sequence, variant.additional_reserved_bytes)
                     for sequence, variant in zip(buckets, variants, strict=True))
    total = sum(size for _, size in reserves)
    args = dict(physical_sequences=buckets, vocabulary_size=151936, embedding_head_tied=False,
        additional_reserved_bytes=total, layerwise_local_replay=True,
        replay_memory_schedule=variants[0].replay_memory_schedule, public_loss_contract='public_logits')
    previous = estimate_streamed_memory(geometry, **args)
    attributed = estimate_streamed_memory(geometry, **args, bucket_replay_reservations=reserves)

    assert previous.unattributed_additional_reservation == sum(size for _, size in reserves[:-1])
    assert attributed.unattributed_additional_reservation == 0
    assert previous.estimated_peak_bytes - attributed.estimated_peak_bytes == previous.unattributed_additional_reservation
    assert not attributed.admitted
    assert attributed.loss_private_bucket_reservations() == previous.loss_private_bucket_reservations()
    assert attributed.local_replay_additional_reservations() == previous.local_replay_additional_reservations()
    external = replace(attributed, additional_reserved_bytes=total + 64)
    assert external.unattributed_additional_reservation == 64
    with pytest.raises(ValueError, match='exact physical buckets or total'):
        replace(attributed, bucket_replay_reservations=reserves[1:])
