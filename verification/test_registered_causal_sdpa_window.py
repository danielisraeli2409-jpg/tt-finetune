from importlib.util import find_spec
import unittest
import torch

from tt_finetune.kernels.streamed_causal_attention import _ensure_tt_sdpa_safe_autograd


@unittest.skipUnless(find_spec("tt_torch"), "TT Torch SDK required")
class RegisteredCausalWindowTest(unittest.TestCase):
    def test_registered_adjoint_uses_only_its_qualified_causal_support(self):
        _ensure_tt_sdpa_safe_autograd()
        generator = torch.Generator().manual_seed(77)
        q, k, v, gradient = (
            torch.randn(1, 2, 32, 32, generator=generator, dtype=torch.bfloat16)
            for _ in range(4)
        )
        q.requires_grad_()
        k.requires_grad_()
        v.requires_grad_()

        def evaluate(*window):
            out = torch.ops.tt.scaled_dot_product_attention(q, k, v, None, True, 0.125, *window)
            return out, *torch.autograd.grad(out, (q, k, v), gradient)

        reference = evaluate()
        for window in (32, 96):
            for actual, expected in zip(evaluate(window), reference, strict=True):
                assert torch.equal(actual.contiguous().view(torch.int16), expected.contiguous().view(torch.int16))

        with self.assertRaisesRegex(ValueError, "sliding-window forward"):
            evaluate(17)


if __name__ == "__main__":
    unittest.main()
