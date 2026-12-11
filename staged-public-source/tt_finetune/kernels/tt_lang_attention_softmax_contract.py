"""Qualified TTNN FP32 attention-softmax reduction epochs, not a new oracle.

Port the no-mask/numeric-stable branch of the bundled
softmax_program_factory_attention_optimized.cpp. The where mask is already
in the scores. Total worker L1 is MEM_L1_SIZE in Blackhole dev_mem_map.h;
this is the SDK selector's total, NOT the available native scratch budget.
An epoch changes reduction/rounding order, never native score-tile capacity.
"""
from dataclasses import dataclass

BLACKHOLE_WORKER_L1_BYTES = 1536 * 1024

@dataclass(frozen=True)
class FP32AttentionSoftmaxReduction:
    tokens: int
    worker_l1_bytes: int = BLACKHOLE_WORKER_L1_BYTES

    def __post_init__(self):
        if (type(self.tokens) is not int or self.tokens <= 0 or self.tokens % 32
                or type(self.worker_l1_bytes) is not int or self.worker_l1_bytes <= 0):
            raise ValueError('FP32 attention softmax needs tiled width and actual positive total worker L1')

    @property
    def width_tiles(self): return self.tokens // 32

    @property
    def block_tiles(self):
        return max(v for v in range(1, 5) if self.width_tiles % v == 0)

    @property
    def reference_small_cb_bytes(self):
        # in0=Wt, exps=Wt, out0=2*block, five singleton FP32 CBs.
        return (2 * self.width_tiles + 2 * self.block_tiles + 5) * 4096

    @property
    def large(self):
        return 10 * self.reference_small_cb_bytes > 9 * self.worker_l1_bytes

    @property
    def pass_tiles(self):
        return (80 // self.block_tiles) * self.block_tiles if self.large else self.width_tiles

    def provenance(self):
        return dict(contract='qualified_TTNN_FP32_attention_softmax_resource_epochs_v1',
            width_tiles=self.width_tiles,block_tiles=self.block_tiles,total_worker_l1_bytes=self.worker_l1_bytes,
            reference_small_cb_bytes=self.reference_small_cb_bytes,large_kernel=self.large,
            reference_reduction_pass_tiles=self.pass_tiles,native_score_tile=[32,32],
            native_additional_statistics_tiles=2 if self.large else 0,
            reference_L1_estimate_NOT_native_allocation=True,source_derived_NOT_numerical_acceptance=True)
