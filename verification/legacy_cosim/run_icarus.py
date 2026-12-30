"""Run the GenZed RTL/Python comparison with Icarus Verilog."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from run_cosim import prepare_reference, stage, compare_trace, expected_packet
import json

ROOT = Path(__file__).resolve().parent
DUMP = '''`timescale 1ns/1ps
module wave_dump;
  initial begin
    $dumpfile("wave.vcd");
    $dumpvars(1, tb_accelerator);
    $dumpvars(1, tb_accelerator.dut);
  end
endmodule
'''

def run(command, folder, logfile):
    print('>', ' '.join(command), flush=True)
    with (folder/logfile).open('w', encoding='utf-8') as log:
        p = subprocess.run(command, cwd=folder, stdout=log, stderr=subprocess.STDOUT)
    text = (folder/logfile).read_text(encoding='utf-8', errors='replace')
    if p.returncode:
        print(text[-5000:])
        raise RuntimeError(f'Failed: see {folder/logfile}')
    return text

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--image')
    ap.add_argument('--label', type=int)
    args = ap.parse_args()
    for tool in ('iverilog', 'vvp'):
        if not shutil.which(tool):
            raise RuntimeError(f'{tool} not found on PATH')
    label, packed, refs = prepare_reference(args.image, args.label)
    for dense in (False, True):
        folder = ROOT/'icarus_runs'/('dense' if dense else 'skip')
        stage(folder, label, packed, refs)
        (folder/'wave_dump.sv').write_text(DUMP)
        sources = sorted(p.name for p in folder.glob('*.v'))
        cmd = ['iverilog', '-g2012', '-s', 'tb_accelerator', '-s', 'wave_dump', '-o', 'sim.vvp']
        if dense:
            cmd += ['-Ptb_accelerator.DENSE=1']
        run([*cmd, *sources, 'tb_accelerator.sv', 'wave_dump.sv'], folder, 'compile.log')
        log = run(['vvp', 'sim.vvp'], folder, 'simulation.log')
        for line in log.splitlines():
            if line.startswith(('AXIS ', 'STATS ', 'PASS mode=', 'ALL END-TO-END')):
                print('RTL:', line)
        if 'ALL END-TO-END TESTS PASSED' not in log:
            print(log[-5000:])
            raise RuntimeError(f'Testbench failed: see {folder}/simulation.log')
        compare_trace(folder/'rtl_trace.txt', refs, label, dense)
        (folder/'python_expected.json').write_text(json.dumps({
            str(b): expected_packet(refs[b], label, dense) for b in (4, 8)
        }, indent=2))
    print('All RTL/Python comparisons passed. Waveforms:', ROOT/'icarus_runs')

if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, AssertionError) as exc:
        print('ERROR:', exc, file=sys.stderr)
        sys.exit(1)
