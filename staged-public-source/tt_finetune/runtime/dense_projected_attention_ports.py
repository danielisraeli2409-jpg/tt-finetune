"""Run the original projected attention caller between the existing fused-QKV and O owners."""
import torch

from .dense_input_edges import _isolated_modules


class _ProjectionPort(torch.nn.Module):
    def __init__(self, *, passthrough):
        super().__init__()
        self.passthrough = passthrough
        self.expected = self.value = None
        self.called = False

    def forward(self, hidden):
        if self.called or (not self.passthrough and hidden is not self.expected):
            raise ValueError("Original attention changed its mapped projection consumer")
        self.called = True
        if self.passthrough:
            self.value = hidden
        return self.value


class ProjectedAttentionPorts:
    def __init__(self, attention, *, fused_attribute, output_attribute):
        if (not fused_attribute or not output_attribute or fused_attribute == output_attribute
                or fused_attribute not in attention._modules or output_attribute not in attention._modules):
            raise ValueError("Projected attention requires distinct mapped immediate QKV and O children")
        self.view = _isolated_modules(attention)
        self.input_port = _ProjectionPort(passthrough=False)
        self.output_port = _ProjectionPort(passthrough=True)
        self.view._modules[fused_attribute] = self.input_port
        self.view._modules[output_attribute] = self.output_port

    def run(self, hidden, fused, *, execute):
        if (hidden.ndim != 3 or fused.ndim != 3 or hidden.shape[:2] != fused.shape[:2]
                or hidden.device != fused.device or self.input_port.value is not None):
            raise ValueError("Projected attention requires one idle, matched hidden/fused input frame")
        self.input_port.expected, self.input_port.value = hidden, fused
        self.input_port.called = self.output_port.called = False
        try:
            result = execute(self.view, hidden)
            if (not self.input_port.called or not self.output_port.called
                    or not isinstance(result, tuple) or len(result) != 2 or result[1] is not None
                    or result[0] is not self.output_port.value or result[0].shape[:2] != hidden.shape[:2]):
                raise ValueError("Original attention did not bind exactly its fused projection and output input")
            return result[0]
        finally:
            self.input_port.expected = self.input_port.value = self.output_port.value = None
