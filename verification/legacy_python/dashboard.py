"""Interactive image and module verification dashboard."""
import io
import unittest
from pathlib import Path
from image_pipeline import ImageEngine, prepare_image, pack_pixels, sample_image, load_words

ROOT = Path(__file__).resolve().parent

def launch():
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from PIL import Image, ImageTk
    root = tk.Tk()
    root.title('GenZed Image Verification Dashboard')
    root.geometry('1100x740')
    root.minsize(850, 570)
    engine = ImageEngine()
    image = None
    sample_packed = None
    label_value = None
    photo = None
    frame = ttk.Frame(root, padding=12)
    frame.pack(fill='both', expand=True)
    ttk.Label(frame, text='MAC-Free Neural Engine | Image Verification',
              font=('Segoe UI', 17, 'bold')).pack(anchor='w')
    status = tk.StringVar(value='Checking modules...')
    ttk.Label(frame, textvariable=status).pack(anchor='w', pady=5)
    checks = ttk.LabelFrame(frame, text='Module unit tests', padding=6)
    checks.pack(fill='x', pady=4)
    indicators = []
    names = ['M1 Memory', 'M2 PE', 'M3 Precision', 'M4 Activation', 'M5 Demo']
    for name in names:
        v = tk.StringVar(value=name+' · pending')
        ttk.Label(checks, textvariable=v).pack(side='left', padx=8)
        indicators.append(v)
    controls = ttk.Frame(frame)
    controls.pack(fill='x', pady=6)
    mode = tk.StringVar(value='4')
    inversion = tk.StringVar(value='auto')
    label = tk.StringVar()
    path_text = tk.StringVar(value='No image selected')
    preview = ttk.Label(controls)
    preview.pack(side='left', padx=8)
    buttons = ttk.Frame(controls)
    buttons.pack(side='left', fill='x', expand=True)
    ttk.Label(buttons, textvariable=path_text, wraplength=650).pack(anchor='w')
    row = ttk.Frame(buttons)
    row.pack(anchor='w', pady=4)
    ttk.Label(row, text='Precision').pack(side='left')
    ttk.Combobox(row, textvariable=mode, values=['4','8'], state='readonly', width=4).pack(side='left', padx=5)
    ttk.Label(row, text='Expected digit (optional)').pack(side='left')
    ttk.Entry(row, textvariable=label, width=4).pack(side='left', padx=5)
    ttk.Label(row, text='Background').pack(side='left')
    ttk.Combobox(row, textvariable=inversion, values=['auto','white','black'],
                 state='readonly', width=7).pack(side='left', padx=5)
    actions = ttk.Frame(buttons)
    actions.pack(anchor='w', pady=4)
    result_var = tk.StringVar(value='Select an image to begin.')
    ttk.Label(buttons, textvariable=result_var, font=('Segoe UI', 12, 'bold')).pack(anchor='w')
    tabs = ttk.Notebook(frame)
    tabs.pack(fill='both', expand=True)
    boxes = []
    for name in names+['Final Output','Test Log']:
        page = ttk.Frame(tabs)
        tabs.add(page, text=name)
        scroll = ttk.Scrollbar(page)
        scroll.pack(side='right', fill='y')
        box = tk.Text(page, wrap='word', font=('Consolas', 11), yscrollcommand=scroll.set)
        box.pack(fill='both', expand=True)
        scroll.configure(command=box.yview)
        boxes.append(box)
    def put(index, text):
        boxes[index].configure(state='normal')
        boxes[index].delete('1.0','end')
        boxes[index].insert('1.0',text)
        boxes[index].configure(state='disabled')
    def show_preview(img):
        nonlocal photo
        photo = ImageTk.PhotoImage(img.resize((140,140), Image.Resampling.NEAREST))
        preview.configure(image=photo)
    def unit_tests():
        groups = ['TestM1Memory','TestM2PE','TestM3Precision','TestM4Activation','TestM5Demo']
        logs = []
        for i, group in enumerate(groups):
            suite = unittest.defaultTestLoader.loadTestsFromName('tests.test_modules.'+group)
            stream = io.StringIO()
            result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
            ok = result.wasSuccessful() and result.testsRun > 0
            indicators[i].set(names[i]+(' · PASS' if ok else ' · FAIL'))
            logs.append(stream.getvalue())
        suite = unittest.defaultTestLoader.discover(str(ROOT/'tests'), top_level_dir=str(ROOT))
        stream = io.StringIO()
        result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
        logs.append(stream.getvalue())
        put(6, '\n'.join(logs))
        status.set(f"Unit and integration tests {'PASS' if result.wasSuccessful() else 'FAIL'} · {result.testsRun} tests")
    def choose():
        nonlocal image, sample_packed
        path = filedialog.askopenfilename(filetypes=[('Images','*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff'),('All files','*.*')])
        if not path: return
        try:
            inv = inversion.get()
            prepared = prepare_image(path, 'auto' if inv=='auto' else inv=='white')
            image = prepared
            sample_packed = None
            path_text.set(path)
            show_preview(image)
            result_var.set('Image ready · press Verify image')
        except Exception as exc:
            messagebox.showerror('Image error', str(exc))
    def sample():
        nonlocal image, sample_packed
        sample_packed = load_words("inputs.hex")[2:]
        image = sample_image()
        path_text.set('Saved MNIST sample (INT8 reconstructed preview)')
        label.set('7')
        show_preview(image)
        result_var.set('Sample ready · press Verify image')
    def run():
        if image is None:
            messagebox.showinfo('Select image','Choose an image or load the sample first.')
            return
        try:
            expected = int(label.get()) if label.get().strip() else None
            if expected is not None and not 0 <= expected <= 9:
                raise ValueError('Expected digit must be 0 to 9 or blank.')
            packed = sample_packed if sample_packed is not None else pack_pixels(image)
            r = engine.run(packed, int(mode.get()), expected)
            put(0, f"Selected INT{r['mode']}\nImage features: 784\nFirst 12 packed words: {packed[:12]}\n"
                   f"First 12 selected bytes: {[(v >> (8 if r['mode']==8 else 0)) & 255 for v in packed[:12]]}")
            put(1, f"First layer accumulators (16 lanes):\n{r['first']}\n\n"
                   f"Zero activations across both layers: {r['zeros']}\n"
                   f"Skip versus dense accumulators: {'PASS' if r['match'] else 'FAIL'}")
            put(2, f"Selected precision: INT{r['mode']}\nSW0: {int(r['mode']==8)}\n"
                   "Two synchronizer stages followed by capture.")
            put(3, f"Hidden values (16):\n{r['hidden']}\n\nLogits (classes 0–9):\n{r['logits']}\n"
                   f"Argmax prediction: {r['prediction']}")
            put(4, f"Expected digit: {expected if expected is not None else 'not provided'}\n"
                   f"Result packet (32 words, unsigned):\n{r['packet']}\n"
                   "Counters include only runs with an expected label.")
            verdict = 'Unlabelled' if expected is None else ('Correct' if expected==r['prediction'] else 'Incorrect')
            put(5, f"Predicted digit: {r['prediction']}\nExpected: {expected if expected is not None else 'unknown'}\n"
                   f"Label check: {verdict}\nSkip/dense equivalence: {'PASS' if r['match'] else 'FAIL'}\n"
                   f"Estimated skip cycles: {r['cycles']}\nEstimated dense cycles: {r['dense_cycles']}\n"
                   f"Logits: {r['logits']}\n\nFunctional Python result. Cycle estimates exclude DMA.")
            result_var.set(f"Prediction: {r['prediction']} | {verdict} | Skip/dense {'PASS' if r['match'] else 'FAIL'}")
            tabs.select(5)
        except Exception as exc:
            messagebox.showerror('Verification error', str(exc))
    for title, command in [('Choose image',choose),('Load sample',sample),('Verify image',run)]:
        ttk.Button(actions, text=title, command=command).pack(side='left', padx=3)
    ttk.Button(actions, text='Run all tests', command=unit_tests).pack(side='left', padx=3)
    root.after(100, unit_tests)
    root.mainloop()

if __name__ == '__main__':
    launch()
