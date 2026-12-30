"""M2: signed bit-serial processing elements, with 32-bit wraparound."""
def signed(value, bits):
    value &= (1 << bits) - 1
    return value - (1 << bits) if value & (1 << (bits-1)) else value

def serial_product(x, weight, bits):
    if bits not in (4, 8):
        raise ValueError("Precision must be 4 or 8")
    x = signed(x, 8)
    acc = 0
    for bit in range(bits):
        if (weight >> bit) & 1:
            term = x << bit
            acc += -term if bit == bits-1 else term
    return signed(acc, 32)

def layer(inputs, weights, biases, bits, skip=True):
    if len(inputs) != len(weights) or len(biases) != 16:
        raise ValueError("Invalid layer dimensions")
    acc = [signed(b, 32) for b in biases]
    for x, row in zip(inputs, weights):
        if len(row) != 16:
            raise ValueError("Expected 16 lanes")
        if skip and (x & 255) == 0:
            continue
        for lane, w in enumerate(row):
            acc[lane] = signed(acc[lane] + serial_product(x, w, bits), 32)
    return acc
