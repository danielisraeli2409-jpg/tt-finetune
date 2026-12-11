"""Word-preserving aligned fused-half split/join, independent of model names."""
import torch

from .dense_projection import DenseDestinations


class DenseFusedGateUpWords:
    def __init__(self, *, tokens, intermediate, device, destinations):
        from tt_finetune.kernels.tt_lang_dense_pair_concat import pair_concat_geometry
        pair_concat_geometry(rows=tokens, half_columns=intermediate)
        self.tokens, self.intermediate, self.device = tokens, intermediate, torch.device(device)
        if not isinstance(destinations, DenseDestinations) or destinations.device != self.device:
            raise ValueError('fused half words require the containing owner destination identity')
        self.destinations = destinations
        self.split_programs = self.join_program = None
        if self.device.type == 'xla':
            from tt_finetune.kernels.tt_lang_dense_column_transport import build_tt_lang_dense_column_transport
            from tt_finetune.kernels.tt_lang_dense_pair_concat import build_tt_lang_dense_pair_concat
            self.split_programs = tuple(build_tt_lang_dense_column_transport(rows=tokens,
                source_columns=2*intermediate, order=tuple(range(start, start+intermediate)))
                for start in (0, intermediate))
            self.join_program = build_tt_lang_dense_pair_concat(rows=tokens, half_columns=intermediate)

    def _validate(self, value, columns):
        if (value.shape != (self.tokens, columns) or value.dtype != torch.bfloat16 or value.device != self.device):
            raise ValueError('fused half words differ from the actual token/column/dtype geometry')

    def split(self, value, *, name):
        self._validate(value, 2*self.intermediate)
        if self.device.type == 'cpu':
            return value.split(self.intermediate, dim=-1)
        if self.device.type != 'xla':
            raise ValueError('fused half words have no fallback for this device')
        return tuple(operation(value, self.destinations.buffer(f'{name}.half.{index}',
            (self.tokens, self.intermediate))) for index, operation in enumerate(self.split_programs))

    def join(self, first, second, *, name):
        self._validate(first, self.intermediate)
        self._validate(second, self.intermediate)
        if self.device.type == 'cpu':
            return torch.cat((first, second), dim=-1)
        if self.device.type != 'xla':
            raise ValueError('fused half words have no fallback for this device')
        return self.join_program(first, second, self.destinations.buffer(name, (self.tokens, 2*self.intermediate)))
