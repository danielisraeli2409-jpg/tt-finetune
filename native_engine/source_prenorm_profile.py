"""Select the original bounded whole-head Source owner for its affine contract."""

from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path

from .compile_context import (
    original_fused_source_worker_options,
    original_wide_affine_prenorm_compile_inputs,
)
from .structural import pin


def original_prenorm_attention_identity(config, geometry):
    if (
        not original_wide_affine_prenorm_compile_inputs(config.model_name, geometry)
        or original_fused_source_worker_options(config, geometry) is None
    ):
        return None
    files = []
    for name in ('native_prenorm_padded_bounded_2024',
                 'native_prenorm_bounded_attention_1980', 'native_bf16_whole_heads_1855'):
        spec = find_spec(name)
        if spec is None or spec.origin is None:
            raise RuntimeError('Original bounded Source attention is missing: ' + name)
        files.append(pin(Path(spec.origin).resolve(strict=True)))
    from tt_finetune.runtime import dense_compiled_affine_caller

    return dict(contract='ORIGINAL_PRENORM_BOUNDED_WHOLE_HEAD_ATTENTION_V1',
                sources=files, affine_destination_lifetime=dict(
                    policy='RETAIN_ORIGINAL_FP32_LINEAR_DESTINATION_ACROSS_UPDATES',
                    source=pin(Path(dense_compiled_affine_caller.__file__).resolve(strict=True))))


@contextmanager
def original_prenorm_attention_scope(identity):
    if identity is None:
        yield
        return
    from native_prenorm_padded_bounded_2024 import install
    from tt_finetune.runtime.dense_compiled_affine_caller import original_affine_destination_scope
    from tt_finetune.runtime.dense_compiled_prenorm_profile import CompiledTTPreNormDropoutController

    original_factory = CompiledTTPreNormDropoutController.build_attention
    try:
        install()
        with original_affine_destination_scope():
            yield
    finally:
        CompiledTTPreNormDropoutController.build_attention = original_factory
