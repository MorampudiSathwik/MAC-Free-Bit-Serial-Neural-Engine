"""M5: per-precision accuracy counters and output packet formatting."""
class Demo:
    def __init__(self):
        self.counts = {4: [0, 0], 8: [0, 0]}

    def finish(self, bits, prediction, label):
        correct, total = self.counts[bits]
        correct = (correct + int(prediction == label)) & 0xffffffff
        total = (total + 1) & 0xffffffff
        self.counts[bits] = [correct, total]
        return correct, total

    def packet(self, bits, prediction, cycles, logits, hidden):
        if len(logits) < 10 or len(hidden) != 16:
            raise ValueError("Expected 10 logits and 16 hidden values")
        correct, total = self.counts[bits]
        return [prediction, cycles, correct, total, bits,
                *[v & 0xffffffff for v in logits[:10]], *hidden, 0x50533421]
