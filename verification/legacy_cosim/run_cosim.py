"""Run Vivado XSim RTL against a Python fixed-point reference."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'python'))
from image_pipeline import ImageEngine, load_words, prepare_image, pack_pixels

def write_hex(path, values):
    path.write_text(''.join(f'{v & 0xffffffff:08x}\n' for v in values))

def prepare_reference(image=None, label=None):
    engine = ImageEngine()
    if image:
        if label is None or not 0 <= label <= 9:
            raise ValueError('--image requires --label 0..9 for the RTL packet checker')
        packed = pack_pixels(prepare_image(image))
    else:
        data = load_words('inputs.hex')
        label = data[1]
        packed = data[2:]
    if len(packed) != 784:
        raise ValueError('Expected 784 input pixels')
    refs = {}
    for bits in (4, 8):
        r = engine.run(packed, bits, label)
        if not r['match']:
            raise AssertionError('Python skip/dense mismatch')
        refs[bits] = r
    return label, packed, refs

def expected_packet(r, label, dense):
    pred = r['prediction']
    return [pred, r['dense_cycles'] if dense else r['cycles'],
            int(pred == label), 1, r['mode'],
            *[v & 0xffffffff for v in r['logits']], *r['hidden'], 0x50533421]

def call(tool, args, cwd, log):
    cmd = [tool, *args]
    if os.name == 'nt':
        # Vivado's command-line launchers may be .bat files.
        cmd = ['cmd.exe', '/d', '/c', 'call', *cmd]
    print('>', tool, *args, flush=True)
    with (cwd / log).open('w', encoding='utf-8', errors='replace') as out:
        p = subprocess.run(cmd, cwd=cwd, stdout=out, stderr=subprocess.STDOUT)
    contents = (cwd / log).read_text(encoding='utf-8', errors='replace')
    if p.returncode:
        print(contents[-5000:])
        raise RuntimeError(f'{tool} failed ({p.returncode}); see {cwd / log}')
    return contents

def stage(folder, label, packed, refs):
    folder.mkdir(parents=True, exist_ok=True)
    for f in (ROOT / 'rtl').glob('*.v'):
        shutil.copy2(f, folder / f.name)
    shutil.copy2(ROOT / 'tb' / 'tb_accelerator.sv', folder / 'tb_accelerator.sv')
    for name in ('run.tcl', 'view.tcl'):
        shutil.copy2(ROOT / 'tcl' / name, folder / name)
    mem = folder / 'memory'
    mem.mkdir(exist_ok=True)
    for bits in (4, 8):
        shutil.copy2(ROOT / 'fixtures' / f'model{bits}.hex', mem / f'model{bits}.hex')
        r = refs[bits]
        write_hex(mem / f'gold{bits}.hex', [r['prediction'], *r['logits'], *r['hidden']])
    write_hex(mem / 'inputs.hex', [3, label, *packed])
    (mem / 'count.txt').write_text('1\n')
    trace = folder / 'rtl_trace.txt'
    if trace.exists():
        trace.unlink()

def compare_trace(path, refs, label, dense):
    received = {}
    for line in path.read_text().splitlines():
        bits, index, value = line.split()
        key = (int(bits), int(index))
        if key in received:
            raise AssertionError(f'Duplicate RTL word {key}')
        received[key] = int(value, 16)
    if len(received) != 64:
        raise AssertionError(f'Expected 64 RTL words, received {len(received)}')
    for bits in (4, 8):
        expected = expected_packet(refs[bits], label, dense)
        for index, value in enumerate(expected):
            got = received.get((bits, index))
            if got != value:
                raise AssertionError(f'INT{bits} word {index}: RTL={got}, Python={value}')
        print(f"PASS INT{bits}: prediction={expected[0]}, cycles={expected[1]}, 32/32 words match")
    return received

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', help='Optional image path (requires Pillow)')
    parser.add_argument('--label', type=int, help='Expected digit for an uploaded image')
    parser.add_argument('--gui', action='store_true', help='Open XSim waveform GUI after checks')
    parser.add_argument('--reference-only', action='store_true', help='Print Python results without Vivado')
    args = parser.parse_args()
    label, packed, refs = prepare_reference(args.image, args.label)
    for bits, r in refs.items():
        print(f"PYTHON INT{bits}: label={label}, prediction={r['prediction']}, "
              f"skip_cycles={r['cycles']}, dense_cycles={r['dense_cycles']}")
        print('  logits:', r['logits'])
        print('  hidden:', r['hidden'])
    if args.reference_only:
        return
    missing = [tool for tool in ('xvlog', 'xelab', 'xsim') if not shutil.which(tool)]
    if missing:
        raise RuntimeError('Missing Vivado tools: ' + ', '.join(missing) +
                           '. Open Vivado Command Prompt and retry.')
    outroot = ROOT / 'runs'
    for variant in ('skip', 'dense'):
        folder = outroot / variant
        stage(folder, label, packed, refs)
        sources = sorted(f.name for f in folder.glob('*.v')) + ['tb_accelerator.sv']
        call('xvlog', ['--sv', *sources], folder, 'compile.log')
        elaboration = ['tb_accelerator', '-s', 'genzed_sim', '-debug', 'typical']
        if variant == 'dense':
            elaboration += ['-generic_top', 'DENSE=1']
        call('xelab', elaboration, folder, 'elaborate.log')
        log = call('xsim', ['genzed_sim', '-tclbatch', 'run.tcl', '-wdb', 'wave.wdb'],
                   folder, 'simulation.log')
        if 'ALL END-TO-END TESTS PASSED' not in log:
            raise RuntimeError(f'Testbench did not complete successfully. See {folder / "simulation.log"}')
        for line in log.splitlines():
            if line.startswith(('AXIS ', 'STATS ', 'PASS mode=', 'ALL END-TO-END')):
                print('RTL:', line)
        compare_trace(folder / 'rtl_trace.txt', refs, label, variant == 'dense')
        (folder / 'python_expected.json').write_text(json.dumps({
            str(b): expected_packet(refs[b], label, variant == 'dense') for b in (4, 8)
        }, indent=2))
    print('All RTL/Python packet comparisons passed. Logs and waveforms:', outroot)
    if args.gui:
        folder = outroot / 'skip'
        cmd = ['xsim', 'genzed_sim', '-gui', '-tclbatch', 'view.tcl', '-wdb', 'gui.wdb', '-log', 'gui.log']
        if os.name == 'nt':
            cmd = ['cmd.exe', '/d', '/c', 'call', *cmd]
        with (folder / "gui_launcher.log").open("w") as out:
            subprocess.Popen(cmd, cwd=folder, stdout=out, stderr=subprocess.STDOUT)
        print("Opening XSim waveform viewer.", flush=True)

if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, AssertionError) as exc:
        print('ERROR:', exc, file=sys.stderr)
        sys.exit(1)
