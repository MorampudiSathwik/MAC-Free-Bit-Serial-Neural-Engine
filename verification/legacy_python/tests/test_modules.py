import unittest
from modules.m1_memory import Memory
from modules.m2_pe import serial_product, layer, signed
from modules.m3_precision import PrecisionController
from modules.m4_activation import activate, argmax
from modules.m5_demo import Demo

class TestM1Memory(unittest.TestCase):
    def test_input_lanes(self):
        m = Memory()
        m.load_input([0xABCD]*784, 4)
        self.assertEqual(m.activations[0], 0xCD)
        m.load_input([0xABCD]*784, 8)
        self.assertEqual(m.activations[0], 0xAB)
        m.store_hidden([3]*16)
        self.assertEqual(len(m.activations), 800)
    def test_bad_length(self):
        with self.assertRaises(ValueError):
            Memory().load_model([], 4)

class TestM2PE(unittest.TestCase):
    def test_exhaustive_int4_weights(self):
        for x in range(-128, 128):
            for w in range(-8, 8):
                self.assertEqual(serial_product(x, w, 4), x*w)
    def test_int8_edges(self):
        for x in (-128, -1, 0, 1, 127):
            for w in range(-128, 128):
                self.assertEqual(serial_product(x, w, 8), x*w)
    def test_skip_and_overflow(self):
        rows = [[2]*16, [1]*16]
        self.assertEqual(layer([0, 1], rows, [0x7fffffff]*16, 4, True),
                         layer([0, 1], rows, [0x7fffffff]*16, 4, False))
        self.assertEqual(layer([0, 1], rows, [0x7fffffff]*16, 4)[0], -2147483648)

class TestM3Precision(unittest.TestCase):
    def test_capture_holds(self):
        p = PrecisionController()
        for _ in range(3): p.tick(1)
        self.assertEqual(p.tick(1, capture=True), 8)
        for _ in range(4): self.assertEqual(p.tick(0), 8)
        self.assertEqual(p.tick(0, capture=True), 4)
        self.assertEqual(p.tick(1, reset=True), 4)

class TestM4Activation(unittest.TestCase):
    def test_clamp_and_shift(self):
        self.assertEqual(activate([-5, 0, 6, 100], 1, 4), [0, 0, 3, 7])
        self.assertEqual(activate([1000], 1, 8), [127])
    def test_signed_argmax_tie(self):
        self.assertEqual(argmax([0xffffffff, 3, 3, 2]), 1)
        self.assertEqual(signed(0xff, 8), -1)

class TestM5Demo(unittest.TestCase):
    def test_counts_packet(self):
        d = Demo()
        d.finish(4, 7, 7)
        d.finish(4, 2, 3)
        d.finish(8, 1, 1)
        p = d.packet(4, 2, 1168, list(range(10)), [1]*16)
        self.assertEqual(p[:5], [2, 1168, 1, 2, 4])
        self.assertEqual(len(p), 32)
        self.assertEqual(p[-1], 0x50533421)
        self.assertEqual(d.counts[8], [1, 1])

if __name__ == '__main__':
    unittest.main()
