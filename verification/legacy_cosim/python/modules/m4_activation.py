"""M4: signed scaling, ReLU saturation and lowest-index argmax."""
from .m2_pe import signed

def activate(sums, shift, bits):
    if bits not in (4, 8) or not 0 <= shift <= 31:
        raise ValueError("Invalid precision or shift")
    limit = (1 << (bits-1)) - 1
    return [min(limit, max(0, signed(v, 32) >> shift)) for v in sums]

def argmax(logits):
    if not logits:
        raise ValueError("Empty logits")
    return max(range(len(logits)), key=lambda i: signed(logits[i], 32))
