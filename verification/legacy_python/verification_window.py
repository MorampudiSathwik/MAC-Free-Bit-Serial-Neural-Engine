"""Desktop viewer for the five module demonstrations and reference comparison."""
import contextlib
import io
import unittest
from pathlib import Path
from accelerator import Accelerator
from module_outputs import main as module_demo

ROOT = Path(__file__).resolve().parent

def collect():
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        module_demo()
    sections = [s.strip() for s in capture.getvalue().split("="*52) if s.strip()]
    # Alternating headings and bodies in the console output.
    modules = [sections[i] + "\n\n" + sections[i+1] for i in range(0, len(sections), 2)]
    def words(name):
        return [int(v, 16) for v in (ROOT / 'fixtures' / name).read_text().split()]
    a = Accelerator()
    for bits in (4, 8):
        a.memory.load_model(words(f'model{bits}.hex'), bits)
    data = words('inputs.hex')
    lines = ['INTEGRATED MNIST REFERENCE', f'Actual digit: {data[1]}', '']
    for bits in (4, 8):
        gold = words(f'gold{bits}.hex')
        for skip in (True, False):
            p = a.infer(data[2:], data[1], bits, skip)
            match = [p[0], *p[5:31]] == gold and p[-1] == 0x50533421
            logits = [v if v < 2**31 else v-2**32 for v in p[5:15]]
            lines.extend([f"INT{bits} {'Skip' if skip else 'Dense'}",
                          f"Prediction: {p[0]}   Golden match: {'PASS' if match else 'FAIL'}",
                          f"Estimated compute cycles: {p[1]}",
                          f"Time at 100 MHz: {p[1]/100:.2f} us",
                          f"Logits: {logits}", f"Hidden: {p[15:31]}", ''])
            if not match:
                raise AssertionError('Integrated golden comparison failed')
    return modules, "\n".join(lines)

def launch():
    import tkinter as tk
    from tkinter import ttk, messagebox
    root = tk.Tk()
    root.title('GenZed | Python Verification')
    root.geometry('950x650')
    frame = ttk.Frame(root, padding=12)
    frame.pack(fill='both', expand=True)
    ttk.Label(frame, text='MAC-Free Bit-Serial Neural Engine',
              font=('Segoe UI', 17, 'bold')).pack(anchor='w')
    status = tk.StringVar(value='Ready')
    ttk.Label(frame, textvariable=status).pack(anchor='w', pady=8)
    tabs = ttk.Notebook(frame)
    tabs.pack(fill='both', expand=True)
    names = ['M1 Memory', 'M2 PE', 'M3 Precision', 'M4 Activation', 'M5 Demo', 'Final Output', 'Tests']
    boxes = []
    for name in names:
        page = ttk.Frame(tabs)
        tabs.add(page, text=name)
        scroll = ttk.Scrollbar(page)
        scroll.pack(side='right', fill='y')
        box = tk.Text(page, wrap='word', font=('Consolas', 11), yscrollcommand=scroll.set)
        box.pack(fill='both', expand=True)
        scroll.configure(command=box.yview)
        boxes.append(box)
    def put(box, value):
        box.configure(state='normal')
        box.delete('1.0', 'end')
        box.insert('1.0', value)
        box.configure(state='disabled')
    def verify():
        try:
            modules, integrated = collect()
            for box, output in zip(boxes[:5], modules):
                put(box, output)
            put(boxes[5], integrated)
            stream = io.StringIO()
            suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'))
            result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
            put(boxes[6], stream.getvalue())
            status.set(f"{'PASS' if result.wasSuccessful() else 'FAIL'} | {result.testsRun} tests | Golden comparison complete")
            tabs.select(5)
        except Exception as exc:
            status.set('Verification failed')
            messagebox.showerror('Verification error', str(exc))
    ttk.Button(frame, text='Run verification again', command=verify).pack(anchor='e', pady=8)
    root.after(100, verify)
    root.mainloop()

if __name__ == '__main__':
    launch()
