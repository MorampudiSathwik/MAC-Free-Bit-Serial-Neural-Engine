"""Image preprocessing and instrumented functional inference."""
from pathlib import Path
from modules.m1_memory import Memory
from modules.m2_pe import layer
from modules.m3_precision import PrecisionController
from modules.m4_activation import activate, argmax
from modules.m5_demo import Demo

ROOT = Path(__file__).resolve().parent.parent

def load_words(name):
    return [int(v, 16) for v in (ROOT / 'fixtures' / name).read_text().split()]

def prepare_image(path, invert='auto'):
    from PIL import Image, ImageOps
    with Image.open(path) as source:
        rgba = source.convert('RGBA')
        background = Image.new('RGBA', rgba.size, 'white')
        gray = Image.alpha_composite(background, rgba).convert('L')
    if invert == 'auto':
        w, h = gray.size
        pixels = gray.load()
        border = [pixels[x, y] for x in range(w) for y in (0, h-1)]
        border += [pixels[x, y] for y in range(h) for x in (0, w-1)]
        invert = sum(border) / len(border) > 127
    if invert:
        gray = ImageOps.invert(gray)
    mask = gray.point(lambda p: 255 if p > 30 else 0)
    box = mask.getbbox()
    if not box:
        raise ValueError('Image has no visible digit after background conversion.')
    crop = gray.crop(box)
    crop.thumbnail((20, 20), Image.Resampling.LANCZOS)
    # Enlarge small crops as well, preserving aspect ratio.
    ratio = min(20 / (box[2]-box[0]), 20 / (box[3]-box[1]))
    crop = gray.crop(box).resize((max(1, round((box[2]-box[0])*ratio)),
                                  max(1, round((box[3]-box[1])*ratio))),
                                 Image.Resampling.LANCZOS)
    canvas = Image.new('L', (28, 28), 0)
    canvas.paste(crop, ((28-crop.width)//2, (28-crop.height)//2))
    values = list(canvas.getdata())
    mass = sum(values)
    if mass:
        cx = sum((i % 28)*v for i, v in enumerate(values))/mass
        cy = sum((i // 28)*v for i, v in enumerate(values))/mass
        dx, dy = round(13.5-cx), round(13.5-cy)
        centered = Image.new('L', (28, 28), 0)
        centered.paste(canvas, (dx, dy))
        canvas = centered
    return canvas

def pack_pixels(image):
    if image.size != (28, 28):
        raise ValueError('Expected 28x28 image')
    return [min(7, round(p/255*8)) | (min(127, round(p/255*128)) << 8)
            for p in image.convert('L').getdata()]

def sample_image():
    from PIL import Image
    words = load_words('inputs.hex')[2:]
    return Image.frombytes('L', (28, 28),
                           bytes(round(((w >> 8) & 255)*255/127) for w in words))

class ImageEngine:
    def __init__(self):
        self.memory = Memory()
        for bits in (4, 8):
            self.memory.load_model(load_words(f'model{bits}.hex'), bits)
        self.demo = Demo()

    def run(self, packed, bits, label=None):
        if label is not None and not 0 <= label <= 9:
            raise ValueError('Expected label 0..9')
        pc = PrecisionController()
        for _ in range(3): pc.tick(bits == 8)
        pc.tick(bits == 8, capture=True)
        self.memory.load_input(packed, bits)
        weights, bias, shift = self.memory.models[bits]
        x = self.memory.activations[:]
        first = layer(x, weights[:784], bias[:16], bits, True)
        hidden = activate(first, shift, bits)
        self.memory.store_hidden(hidden)
        logits = layer(hidden, weights[784:], bias[16:], bits, True)[:10]
        dense_logits = layer(hidden, weights[784:], bias[16:], bits, False)[:10]
        dense_first = layer(x, weights[:784], bias[:16], bits, False)
        match = first == dense_first and logits == dense_logits
        pred = argmax(logits)
        zeros = sum(v == 0 for v in x + hidden)
        cycles = 800*bits+8-zeros*(bits-1)
        if label is not None:
            self.demo.finish(bits, pred, label)
        packet = self.demo.packet(bits, pred, cycles, logits, hidden)
        return dict(mode=bits, first=first, hidden=hidden, logits=logits,
                    prediction=pred, cycles=cycles, dense_cycles=800*bits+8,
                    zeros=zeros, match=match, packet=packet, label=label)
