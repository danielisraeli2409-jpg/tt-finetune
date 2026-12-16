"""Exact BF16 coefficients for the scalar attention reader."""
def _normal(bits):
    return 0 < ((bits >> 7) & 255) < 255


def constant_scale(bits, name):
    """Generate the rounded mantissa and exponent correction for each normal BF16.

    A product of two 8-bit significands has at most 16 bits and therefore no
    FP32 rounding error in the normal range. Include the carry from rounding
    the result to BF16. Keep the full IEEE helper at both exponent boundaries.
    """
    if not _normal(bits):
        raise ValueError('the coefficient table needs a normal BF16')
    exponent = (bits >> 7) & 255
    correction = []
    for fraction in range(128):
        product = (128 + fraction) * (128 + (bits & 127))
        high = product >> 15
        shift = 7 + high
        rounded = (product + (1 << (shift - 1)) - 1 + ((product >> shift) & 1)) >> shift
        correction.append(128 * (exponent + high - 128) + rounded)
    first = max(1, 128 - exponent)
    last = min(254, 380 - exponent)
    return f"""
FORCE_INLINE uint32_t {name}(uint32_t value) {{
    static constexpr int16_t delta[128]={{{','.join(map(str, correction))}}};
    const uint32_t e=(value>>7)&255u;
    if (e-{first}u <= {last-first}u)
        return ((value^0x{bits&32768:x}u)&0xff80u)+delta[value&127u];
    if ((value&32767u)==0u) return value^0x{bits&32768:x}u;
    return exact_product16(value,{bits}u);
}}
"""


def score_tables(phases):
    # Keep readers with long scalar chains within their original code budget.
    coeffs = {bits >> 16 for op, bits in phases if op == 'mul' and not bits & 0xffff}
    if len(coeffs) != 1:
        return {}
    bits, = coeffs
    return {bits << 16: constant_scale(bits, 'scale_score')} if _normal(bits) else {}


def dropout_gain(gain):
    # The gain is fixed by the original BF16 mask division. Invalid and
    # exceptional gains must still evaluate the complete IEEE product.
    if not _normal(gain) or gain & 0x8000:
        return '''
FORCE_INLINE uint32_t dropped_product(uint32_t value,uint32_t coefficient) {
    return exact_product16(value,coefficient);
}
'''
    return constant_scale(gain, 'scale_keep') + '''
FORCE_INLINE uint32_t dropped_product(uint32_t value,uint32_t coefficient) {
    if (coefficient!=0u) return scale_keep(value);
    if ((value&0x7fffu)>=0x7f80u) return 0x7fc0u;
    return value&0x8000u;
}
'''
