# GenZed RTL–Python co-simulation

This package runs the supplied five-block Verilog design and AXI testbench in
Vivado XSim, then compares its accepted output words with the Python model.
It tests INT4 and INT8 in both zero-skip and dense modes.

## Windows setup

1. Extract the ZIP into `C:\Zed\Cosim`.
2. Open **Vivado Command Prompt** for your installed version.
3. Change to the extracted project directory.

```cmd
cd /d C:\Zed\Cosim\GenZed_RTL_Python_Cosim
python --version
where xvlog
where xelab
where xsim
python run_cosim.py --gui
```

Python 3 is required. The included sample needs no third-party packages.
The `--gui` option opens the XSim waveform viewer after successful checks.
Use `python run_cosim.py` for batch mode only.

## From Vivado Tcl Console

Source the launcher using the actual extracted path.

```tcl
source {C:/Zed/Cosim/GenZed_RTL_Python_Cosim/run_from_vivado.tcl}
```

The launcher requires `python`, `xvlog`, `xelab` and `xsim` on PATH.
It runs Python and prints the captured Tcl/RTL comparison output when the
runner completes, then opens the skip waveform viewer on success. Vivado's
GUI may need to be restarted from the Vivado Command Prompt if PATH is missing.

## What to inspect

```text
runs/skip/simulation.log
runs/skip/rtl_trace.txt
runs/skip/python_expected.json
runs/skip/wave.wdb
runs/dense/simulation.log
runs/dense/wave.wdb
```

Both run directories also contain compilation and elaboration logs. The
viewer includes clock, reset, input/output AXI handshake, state, feature,
bit index, precision, zero-skip and prediction signals. Zoom into the output
handshake or the RUN states. The GUI reruns the skip snapshot to display its
waveforms. The batch WDB files retain the recorded traces.

## Test another image

For a handwritten digit image, install Pillow and supply its expected label.

```cmd
python -m pip install -r requirements.txt
python run_cosim.py --image "C:\Zed\digit.png" --label 7 --gui
```

The image is converted to grayscale, automatically inverted if the border
is light, cropped, resized and centered to 28×28. Both precisions use the
same image with their respective quantization. A label is required by the
testbench. A wrong prediction can still pass RTL/Python equivalence.

## Interpretation

The comparator checks all 32 words per precision, including prediction,
compute cycles, counters, 10 logits, 16 hidden activations and packet marker.
The supplied testbench also checks AXI backpressure, TLAST, TKEEP and malformed
packet recovery. Cycle counts exclude DMA transfer time.

For the included sample, Python predicts 7 in both modes. Expected compute
cycles are INT4 skip 1168, INT4 dense 3208, INT8 skip 1690 and INT8 dense 6408.
Actual RTL results must be confirmed by running XSim. The RTL is a copy of
the saved five-module split, so changes in another Vivado project must be
copied into `rtl/` and checked for interface compatibility.

## Python-only check

```cmd
python run_cosim.py --reference-only
```

This checks the Python model only. It does not establish RTL equivalence.

## Without Vivado: Icarus Verilog + GTKWave

Install Icarus Verilog and optionally GTKWave. Ensure `iverilog` and `vvp`
are on the CMD PATH. Then run

```cmd
where iverilog
where vvp
python run_icarus.py
```

This runner compiles the Verilog/SystemVerilog testbench, runs both modes
and compares the 32 output words per precision with Python. It creates VCD
waveforms in `icarus_runs/skip/wave.vcd` and
`icarus_runs/dense/wave.vcd`. Open them with GTKWave:

```cmd
gtkwave icarus_runs\skip\wave.vcd
```

For a custom image, install Pillow and supply its expected label:

```cmd
python -m pip install -r requirements.txt
python run_icarus.py --image "C:\Zed\digit.png" --label 7
```

The Icarus backend requires support for the SystemVerilog constructs used in
the testbench. If compilation fails, inspect `icarus_runs/skip/compile.log`.
The Icarus backend has not been validated with an installed simulator here.
