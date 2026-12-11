"""Extend the established tile-input proof to read-only concat/cast consumers.

The original producer, floating-point operations, reduction order and output
descriptors remain unchanged. A view escaping as an output is still rejected.
Only the actually submitted program is adapted; sibling programs stay literal.
"""
import inspect
import prepare_native_FP32_handoffs10564 as original
from prepare_native_FP32_handoffs10564 import R, M, read, pin

_namespace = dict(vars(original))
_namespace['SAFE'] = original.SAFE | {'ConcatOp'}
_source = inspect.getsource(original.proof)
_old = "'EltwiseUnaryOp','ReductionOp','RMSNormOp'"
assert _source.count(_old) == 1
_source = _source.replace(_old, _old + ",'ConcatOp','TypecastOp'")
exec(compile(_source, str(R/'native_FP32_read_consumers13184.py'), 'exec'), _namespace)
proof = _namespace['proof']
