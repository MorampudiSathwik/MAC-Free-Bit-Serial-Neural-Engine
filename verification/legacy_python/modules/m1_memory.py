"""M1: feature-major weight banks and activation storage."""
class Memory:
    def __init__(self):
        self.models = {}
        self.activations = []

    def load_model(self, words, bits):
        if bits not in (4, 8) or len(words) != 12834:
            raise ValueError("Expected 12834 words and precision 4 or 8")
        if words[0] != (1 if bits == 4 else 2) or not 0 <= words[-1] <= 31:
            raise ValueError("Invalid model header or shift")
        weights = [[words[1 + f*16 + lane] & 255 for lane in range(16)]
                   for f in range(800)]
        biases = [v & 0xffffffff for v in words[12801:12833]]
        self.models[bits] = (weights, biases, words[-1])

    def load_input(self, words, bits):
        if len(words) != 784 or bits not in (4, 8):
            raise ValueError("Expected 784 packed input words")
        self.activations = [(v >> (8 if bits == 8 else 0)) & 255 for v in words]

    def bitplane(self, bits, feature, bit):
        weights = self.models[bits][0][feature]
        return sum(((w >> bit) & 1) << lane for lane, w in enumerate(weights))

    def store_hidden(self, hidden):
        if len(hidden) != 16:
            raise ValueError("Expected 16 hidden values")
        self.activations.extend(hidden)
