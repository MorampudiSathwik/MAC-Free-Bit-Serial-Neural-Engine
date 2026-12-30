import unittest
from pathlib import Path
from accelerator import Accelerator

FIX = Path(__file__).resolve().parents[1] / 'fixtures'
def words(name):
    return [int(s, 16) for s in (FIX/name).read_text().split()]

class TestIntegration(unittest.TestCase):
    def test_saved_rtl_vectors(self):
        a = Accelerator()
        for bits in (4, 8):
            a.memory.load_model(words(f'model{bits}.hex'), bits)
        inputs = words('inputs.hex')
        self.assertEqual(inputs[0], 3)
        for bits in (4, 8):
            gold = words(f'gold{bits}.hex')
            skip = a.infer(inputs[2:], inputs[1], bits, skip=True)
            dense = a.infer(inputs[2:], inputs[1], bits, skip=False)
            for p in (skip, dense):
                self.assertEqual([p[0], *p[5:31]], gold)
                self.assertEqual(p[-1], 0x50533421)
            self.assertEqual(dense[1], 800*bits+8)
            self.assertLessEqual(skip[1], dense[1])

if __name__ == '__main__':
    unittest.main()
