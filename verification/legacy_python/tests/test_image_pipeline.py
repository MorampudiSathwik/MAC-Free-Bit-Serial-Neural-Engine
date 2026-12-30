import unittest
from image_pipeline import ImageEngine, load_words

class TestImagePipeline(unittest.TestCase):
    def test_reference_modes(self):
        engine = ImageEngine()
        packed = load_words('inputs.hex')[2:]
        for bits in (4, 8):
            result = engine.run(packed, bits, 7)
            gold = load_words(f'gold{bits}.hex')
            actual = [result['prediction'], *[v & 0xffffffff for v in result['logits']], *result['hidden']]
            self.assertEqual(actual, gold)
            self.assertTrue(result['match'])
