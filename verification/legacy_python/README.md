# GenZed Python implementation and verification

## 1. Plain-English translation
The accelerator reads a handwritten image, processes it with stored neural-network weights, and returns a predicted digit. These Python blocks model the five blocks in the supplied RTL split.

## 2. Inputs, outputs and constraints

| Module | Input | Output |
|---|---|---|
| M1 memory | Model words, packed image | Weights, activation storage, bit planes |
| M2 PE | Activation, weight bits, bias | 16 signed accumulators |
| M3 precision | SW0, capture, reset | Latched 4/8-bit mode |
| M4 activation/argmax | Accumulators, shift, logits | Saturated hidden values, class index |
| M5 demo | Prediction, label, cycle estimate | Counters and 32-word result |

The model uses 784 input features, 16 hidden lanes, 10 output classes, signed 8-bit activations and signed 4/8-bit weights. The output layer reserves 16 lanes. Accumulators wrap at 32 bits. A tie selects the lowest class index.

## 3. Underlying concepts
A signed bit-serial product adds x shifted by each set weight bit and subtracts the sign-bit contribution. For example, 3 times 4-bit -2 equals 3 times (2 - 8) = -18. Hidden activation uses an arithmetic right shift, ReLU and saturation. Zero skipping omits multiplication when the activation is zero.

## 4. Step-by-step mental model
1. Load model weights, biases and scaling shift.
2. Select precision and unpack the corresponding image byte.
3. Initialize each lane with its bias.
4. For every feature, accumulate signed bit-plane contributions.
5. Shift and clamp the first layer into 16 hidden values.
6. Compute the output layer and select the largest signed logit.
7. Update the per-mode counters and format the packet.

## 5. Common pitfalls
- Treating the sign bit as positive.
- Reading the wrong byte for the selected precision.
- Comparing unsigned logits.
- Assuming zero skipping changes the result.
- Counting DMA transfer time as compute time.

## Run
Install Python 3.8 or later. No third-party packages are required. From this folder run

```text
python -m unittest discover -s tests -v
python demo.py
```

On Windows, use `py` instead of `python` if needed. To verify individual modules, run

```text
python -m unittest discover -s tests -v -k TestM1Memory
python -m unittest discover -s tests -v -k TestM2PE
python -m unittest discover -s tests -v -k TestM3Precision
python -m unittest discover -s tests -v -k TestM4Activation
python -m unittest discover -s tests -v -k TestM5Demo
```

Each module is in modules/ and its tests are in tests/test_modules.py. The integration test compares both precisions with the supplied golden vectors. The fixtures contain only the first saved image and its reference outputs, plus both full models. Results from the executed checks are in results/.

## Scope
This is a functional reference model, not a cycle-accurate AXI or BRAM simulator. The cycle field estimates compute FSM cycles using 800 features and the zero-skip count. The precision synchronizer is tick modeled. The result packet follows the provided RTL layout. AXI handshaking, reset sequencing, synchronous BRAM latency and pipeline timing still require RTL simulation. The golden vectors are supplied reference data, not a new RTL run.

## Desktop verification window
Run `python module_outputs.py` to open the desktop viewer. Select the M1–M5,
Final Output and Tests tabs. Use Run verification again to repeat the checks.
For terminal-only output use `python module_outputs.py --console`.
The desktop viewer requires Tkinter, normally included with the Windows
python.org Python installer. Check it with `python -m tkinter`.
The GUI was not visually tested in the headless build environment. The
underlying output collection and all 10 unit/integration tests passed.

## Image dashboard
Install Pillow with `python -m pip install -r requirements.txt`, then run
`python dashboard.py` or `python module_outputs.py`.

Choose image, select INT4 or INT8, optionally enter the expected digit,
and press Verify image. Background auto detects light borders. White means
dark ink on white paper; black means light ink on a dark background.
Load sample uses the exact saved packed reference input. The preview is
reconstructed from its INT8 bytes. Uploaded images are resized and centered
approximately like MNIST, so handwriting accuracy can vary.

Module badges show unit-test results. Tabs show intermediates for the selected
image. The final tab compares skip and dense results. Uploaded images have no
golden reference unless you supply one externally. An optional digit label
allows a prediction correctness check. Cycle values are estimates excluding DMA.
