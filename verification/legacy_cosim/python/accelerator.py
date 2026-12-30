"""Functional integration model. Cycle counts are estimates of the RTL compute FSM."""
from modules.m1_memory import Memory
from modules.m2_pe import layer
from modules.m3_precision import PrecisionController
from modules.m4_activation import activate, argmax
from modules.m5_demo import Demo

class Accelerator:
    def __init__(self):
        self.memory = Memory()
        self.precision = PrecisionController()
        self.demo = Demo()

    def infer(self, packed_input, label, bits, skip=True):
        if not 0 <= label <= 9:
            raise ValueError("Label must be 0..9")
        sw = int(bits == 8)
        if bits not in (4, 8) or bits not in self.memory.models:
            raise ValueError("Load selected model first")
        for _ in range(3):
            self.precision.tick(sw)
        self.precision.tick(sw, capture=True)
        self.memory.load_input(packed_input, bits)
        weights, biases, shift = self.memory.models[bits]
        inputs = self.memory.activations
        first = layer(inputs, weights[:784], biases[:16], bits, skip)
        hidden = activate(first, shift, bits)
        self.memory.store_hidden(hidden)
        logits = layer(hidden, weights[784:800], biases[16:32], bits, skip)[:10]
        prediction = argmax(logits)
        zeros = sum((v & 255) == 0 for v in self.memory.activations)
        cycles = 800 * bits + 8 - (zeros * (bits-1) if skip else 0)
        self.demo.finish(bits, prediction, label)
        return self.demo.packet(bits, prediction, cycles, logits, hidden)
