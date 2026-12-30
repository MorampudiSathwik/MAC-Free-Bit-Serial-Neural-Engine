from modules.m1_memory import Memory
from modules.m2_pe import serial_product, layer
from modules.m3_precision import PrecisionController
from modules.m4_activation import activate, argmax
from modules.m5_demo import Demo

def heading(title):
    print("\n" + "="*52)
    print(title)
    print("="*52)

def main():
    heading("M1 - MEMORY AND SERIALIZER")
    m = Memory()
    model = [1] + [0]*12833
    model[1:17] = list(range(16))
    m.load_model(model, 4)
    m.load_input([0x0803]*784, 4)
    print("Input packed word: 0x0803, mode INT4")
    print("Selected activation byte:", m.activations[0])
    print("Feature 0 weights, lanes 0..15:", m.models[4][0][0])
    print(f"Bit-plane 0: 0x{m.bitplane(4, 0, 0):04X}")
    assert m.activations[0] == 3 and m.bitplane(4, 0, 0) == 0xAAAA
    print("M1 PASS")

    heading("M2 - BIT-SERIAL PROCESSING ELEMENT")
    x, w, bits = 3, -2, 4
    print("Input x =", x, "weight =", w, "bits =", bits)
    acc = 0
    for bit in range(bits):
        value = (w >> bit) & 1
        term = (x << bit) * value * (-1 if bit == bits-1 else 1)
        acc += term
        print(f"bit {bit}: value={value}, contribution={term}, accumulator={acc}")
    result = serial_product(x, w, bits)
    print("Final product:", result)
    print("16 lane outputs with bias 10:", layer([x], [[w]*16], [10]*16, bits))
    assert result == -6 and acc == result
    print("M2 PASS")

    heading("M3 - PRECISION CONTROLLER")
    p = PrecisionController()
    for cycle, sw, capture in [(1,1,False),(2,1,False),(3,1,True),
                               (4,0,False),(5,0,False),(6,0,True)]:
        mode = p.tick(sw, capture)
        print(f"cycle={cycle} SW0={sw} capture={int(capture)} mode=INT{mode}")
    assert mode == 4
    print("M3 PASS")

    heading("M4 - ACTIVATION AND ARGMAX")
    sums = [-5, 0, 6, 100]
    hidden = activate(sums, 1, 4)
    logits = [-2, 9, 9, 1]
    print("Accumulator inputs:", sums)
    print("Shift=1, INT4 hidden:", hidden)
    print("Logits:", logits)
    print("Predicted class:", argmax(logits))
    assert hidden == [0,0,3,7] and argmax(logits) == 1
    print("M4 PASS")

    heading("M5 - DEMO AND COUNTERS")
    d = Demo()
    print("Input: INT4 prediction=7 label=7 cycles=1168")
    print("Correct, total:", d.finish(4, 7, 7))
    print("Second input: prediction=2 label=3")
    print("Correct, total:", d.finish(4, 2, 3))
    packet = d.packet(4, 2, 1168, list(range(10)), [1]*16)
    print("Packet first 5 words:", packet[:5])
    print("Packet word count:", len(packet))
    print(f"End marker: 0x{packet[-1]:08X}")
    assert packet[:5] == [2,1168,1,2,4] and len(packet) == 32
    print("M5 PASS")

if __name__ == "__main__":
    import sys
    if "--console" in sys.argv:
        main()
    else:
        from dashboard import launch
        launch()
