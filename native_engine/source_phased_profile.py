"""Original628/655 phased output-row selection, shared by all requests."""
from pathlib import Path

from .numerical_owners import attention


def install():
    root = Path(attention.__file__).resolve().parent
    # Original628 validates these literal builders on import. Refuse a missing
    # resource before importing: its historical generation branch must never
    # write into the packaged source tree during normal preparation.
    for suffix in ('forward', 'backward'):
        if not (root / f'phased_output_tile_builder_632_{suffix}.py').is_file():
            raise RuntimeError('Original phased output-row builder resource is absent')
    from .numerical_owners.attention.phased_output_tile_candidate_628 import (
        OutputTileMixedForwardPlan, OutputTileMixedBackwardPlan)
    from tt_finetune.kernels import tt_lang_two_axis_head_parallel_phased as plans
    plans.HeadParallelMixedForwardPlan = OutputTileMixedForwardPlan
    plans.HeadParallelMixedBackwardPlan = OutputTileMixedBackwardPlan
    # Original655 selected these classes before the runtime imported them.
    # Public preparation may have imported the runtime already; bind its same
    # original aliases as well, preserving the original strict builder guard.
    from tt_finetune.runtime import dense_two_axis_phased_attention as runtime
    runtime.HeadParallelMixedForwardPlan = OutputTileMixedForwardPlan
    runtime.HeadParallelMixedBackwardPlan = OutputTileMixedBackwardPlan
