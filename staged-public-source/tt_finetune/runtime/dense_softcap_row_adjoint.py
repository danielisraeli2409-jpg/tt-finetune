"""Bound only the existing literal pointwise output adjoint's row storage.

The caller retains its full-shape head GEMMs and full-HW scalar loss. Every
physical row, including causal tails, is transported unchanged. This owner
does not grant model acceptance or any planner reservation by itself.
"""
import torch

from tt_finetune.kernels.tt_lang_matrix_row_words import MatrixRowWordsPlan, build_matrix_row_words
from tt_finetune.runtime.dense_four_norm_compiled_math import SoftcapAdjoint, classify_expression
from tt_finetune.runtime.dense_projection import DenseDestinations
from tt_finetune.runtime.dense_softcap_causal_edges import DenseSoftcapOutputContract


COMPLETED_PUBLICATION_CONTRACT = 'same_completed_previous_and_DPS_output_word_publication_v1'


class DenseSoftcapRowAdjoint:
    def __init__(self, contract, *, batch_size, sequence_length, row_tile,
                 destinations, complete, compile_module, prefix='softcap_row_adjoint'):
        if (type(contract) is not DenseSoftcapOutputContract
                or classify_expression(contract.expression) is None
                or classify_expression(contract.expression)[0] != 'actual_output_softcap'
                or any(type(n) is not int or n <= 0 for n in (batch_size, sequence_length))
                or type(row_tile) is not int or row_tile < 32 or row_tile % 32
                or row_tile >= 2**31 or not isinstance(destinations, DenseDestinations)
                or destinations.device.type != 'xla' or not callable(complete)
                or not callable(compile_module) or not isinstance(prefix, str) or not prefix):
            raise ValueError('row adjoint needs its actual literal softcap and typed completed device owner')
        # Validates physical geometry independently of a model identifier.
        plan = MatrixRowWordsPlan(batch_size, sequence_length, contract.vocabulary_size,
                                  0, min(row_tile, batch_size*sequence_length), 'gather')
        self.contract, self.geometry = contract, plan.state_shape
        self.row_tile, self.destinations, self.device = row_tile, destinations, destinations.device
        self.complete, self.compile_module, self.prefix = complete, compile_module, prefix
        self.state, self._pending = 'idle', None
        self.completed_calls = self.completed_tiles = self.boundary_calls = 0

    def validate_idle(self):
        if self.state != 'idle' or self._pending is not None:
            raise RuntimeError('softcap row adjoint requires its healthy completed generation')

    def _require_inputs(self, raw, gradient):
        self.validate_idle()
        if (not isinstance(raw, torch.Tensor) or not isinstance(gradient, torch.Tensor)
                or tuple(raw.shape) != self.geometry or tuple(gradient.shape) != self.geometry
                or raw.device != self.device or gradient.device != self.device
                or raw.dtype != torch.bfloat16 or gradient.dtype != torch.bfloat16):
            raise ValueError('softcap row adjoint changed its full physical BF16/XLA input geometry')

    def _complete(self, values, names=()):
        result = tuple(self.complete(tuple(values), tuple(names)))
        if len(result) != len(values) or any(a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
                for a, b in zip(values, result, strict=True)):
            raise RuntimeError('softcap row completion changed actual tensor metadata')
        self.boundary_calls += 1
        return result

    @torch.no_grad()
    def backward(self, raw, gradient):
        self._require_inputs(raw, gradient)
        b, s, v = self.geometry
        self.state = 'active'
        previous = None
        self._pending = (raw, gradient)
        try:
            for begin in range(0, b*s, self.row_tile):
                rows = min(self.row_tile, b*s-begin)
                gather = MatrixRowWordsPlan(b, s, v, begin, rows, 'gather')
                names = tuple(self.prefix + f'.R{rows}.' + role for role in ('raw', 'upstream'))
                operation = build_matrix_row_words(gather)
                raw_chunk = operation(raw, self.destinations.buffer(names[0], gather.output_shape))
                gradient_chunk = operation(gradient, self.destinations.buffer(names[1], gather.output_shape))
                raw_chunk, gradient_chunk = self._complete((raw_chunk, gradient_chunk), names)
                self._pending = (raw, gradient, previous, raw_chunk, gradient_chunk)
                compiled = self.compile_module(('output_softcap_row_adjoint', self.contract.expression.sha256,
                    rows, v, str(self.device)), SoftcapAdjoint(self.contract.expression))
                unused_forward, derivative = self._complete(compiled(raw_chunk, gradient_chunk))
                del unused_forward, raw_chunk, gradient_chunk
                self._pending = (raw, gradient, previous, derivative)
                publish = MatrixRowWordsPlan(b, s, v, begin, rows, 'publish')
                name = self.prefix + '.assembled'
                output = previous if previous is not None else self.destinations.buffer(name, publish.output_shape)
                args = (derivative, output) if previous is None else (derivative, previous, output)
                if previous is not None and args[1] is not args[2]:
                    raise RuntimeError('completed softcap publication must reuse its exact previous destination')
                assembled = build_matrix_row_words(publish)(*args)
                assembled, = self._complete((assembled,), (name,) if previous is None else ())
                previous = assembled
                self._pending = (raw, gradient, previous)
                del derivative, assembled, args, output
                self.completed_tiles += 1
            self._pending = None
            self.state = 'idle'
            self.completed_calls += 1
            return previous
        except BaseException:
            # A partially published derivative is never reusable by a new step.
            self.state = 'failed'
            raise

    def provenance(self):
        return dict(contract='literal_output_softcap_row_tiled_adjoint_raw_words_v1',
            physical_geometry=list(self.geometry), pointwise_row_tile=self.row_tile,
            expression_sha256=self.contract.expression.sha256,
            state=self.state, pending_generation=self._pending is not None,
            completed_calls=self.completed_calls, completed_tiles=self.completed_tiles,
            targeted_boundaries=self.boundary_calls,
            existing_SoftcapAdjoint_arithmetic_unchanged=True,
            full_head_GEMM_geometry_unchanged=True, scalar_loss_reductions_unchanged=True,
            all_example_tail_words_preserved=True, explicit_previous_state_dependency=True,
            no_FP_compute_in_row_transport=True, no_tensor_history=True,
            continuation_publication_buffer_contract=COMPLETED_PUBLICATION_CONTRACT,
            physical_peak='UNKNOWN', numerical_or_lifecycle_accepted=False)
