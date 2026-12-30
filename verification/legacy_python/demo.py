from pathlib import Path
from accelerator import Accelerator

FIX = Path(__file__).resolve().parent / 'fixtures'
def words(name):
    return [int(s, 16) for s in (FIX/name).read_text().split()]

if __name__ == '__main__':
    a = Accelerator()
    for bits in (4, 8):
        a.memory.load_model(words(f'model{bits}.hex'), bits)
    data = words('inputs.hex')
    for bits in (4, 8):
        for skip in (True, False):
            p = a.infer(data[2:], data[1], bits, skip)
            print(f"INT{bits} {'skip' if skip else 'dense'}: label={data[1]} "
                  f"prediction={p[0]} cycles_est={p[1]} correct={p[2]}/{p[3]}")
            print("  logits:", [v if v < 2**31 else v-2**32 for v in p[5:15]])
            print("  hidden:", p[15:31])
