# Reconfigurable 2-Bit / 4-Bit Systolic Array

![Module hierarchy: memories, FIFOs, MAC array and SFU](docs/figures/hierarchy.svg)

*The 8×8 array with its memories. Each processing element computes one 4-bit or two 2-bit multiply-accumulates per cycle. The numbers on the arrows are bus widths in bits.*

An 8×8 systolic array for CNN inference that switches between 4-bit and 2-bit activations, and between weight-stationary (WS) and output-stationary (OS) dataflow.

A network that tolerates 2-bit activations should run faster than a 4-bit one. On a fixed 4-bit array it does not, because each multiplier still finishes one operation per cycle. This design turns the lower precision into speed:

- **2-bit mode does up to 2.0× the work per cycle.** Each processing element (PE) builds its multiplier from two 2-bit × 4-bit halves, which compute one 4-bit multiply-accumulate (MAC) or two 2-bit MACs. VGG16 reaches 90.4% on CIFAR-10 with 2-bit activations and 91.5% with 4-bit activations.
- **The same PEs run two dataflows.** On our 6×6 test tile at 4 bits, OS completes 2.75× as many useful MACs per cycle as WS, because it spends no cycles on weight loading or on intermediate sums that are thrown away.
- **Four modes cost little more than one.** Against a fixed WS 4-bit array at the same 125 MHz, the FPGA design uses 7.6% more LUTs and 12.2% more power.

| Mode | `is_os` | `act_2b_mode` | Useful MACs per cycle | Against the fixed WS 4-bit array |
|---|---|---|---|---|
| WS, 4-bit | 0 | 0 | 23.3 | 1.00× |
| WS, 2-bit | 0 | 1 | 39.4 | **1.69×** |
| OS, 4-bit | 1 | 0 | 64.0 | **2.75×** |
| OS, 2-bit | 1 | 1 | 128.0 | **5.50×** |

Counted for a 3×3 kernel on one 6×6 input tile, without reset, fill and drain cycles. A MAC is useful when it contributes to an output. [Details](#results)

## At a glance

| Property | Value |
|---|---|
| Array | 8×8 PEs, signed 4-bit weights, unsigned 4-bit or 2-bit activations, 16-bit partial sums |
| Peak throughput | 64 MACs per cycle at 4 bits, 128 at 2 bits |
| Mode selection | Two input pins, which may change at a reset |
| Verification | On the test tile, every checked output matches PyTorch bit for bit in all four modes and after all 12 changes between them (Icarus Verilog 13.0) |
| Partial-sum memory | 0.25 KB, against 5.06 KB if every partial sum were stored |
| FPGA | Cyclone 10 GX, 125 MHz, 9,062 LUTs, 64 DSP blocks |

In the diagram at the top, `inst_w` selects weight loading, execution or the OS flush, and `kij` is the kernel position (0 to 8). The testbench drives these pins and the memory addresses.

## How it was built

| Stage | Work | Where |
|---|---|---|
| Training | Quantization-aware VGG16 with 4-bit weights and 4-bit or 2-bit activations | `Part*/software/` |
| Baseline | Fixed WS 4-bit array | `Part1_Vanilla/` |
| Precision | PE that splits into two 2-bit lanes | `Part2_SIMD/` |
| Dataflow | WS and OS in one PE, with both precisions | `Part3_Reconfigurable/` |
| Extensions | Zero gating, max pooling, batch-norm folding, Huffman decoder, more activation functions | `Part5_Alpha/` |
| Synthesis | Baseline and reconfigurable array on a Cyclone 10 GX | [Report](Part6_Report/ECE284_report.pdf) |

## Architecture

Activations enter the array from the west through the L0 FIFO. A partial sum (psum) is an output that is not complete yet. Psums leave the array at the south, and the Summation and Function Unit (SFU) writes them to the psum memory and applies ReLU.

| | WS | OS |
|---|---|---|
| Stays in the PE | Weight | Psum |
| Weights arrive from | West, loaded for each of the 9 kernel positions | North, streamed with the activations |
| Each row works on | Its own input channels, for every output position | One output position, for every input channel |
| Psums are completed by | The SFU, across the kernel positions | The PE itself, then read out by a flush |
| Cycles without useful work | Weight loading, and 20 of the 36 input positions per kernel position | None while data streams |

## Design

**One multiplier, two precisions** (`Mac/mac.v`). In 4-bit mode, the two lanes hold the halves of one activation and share a weight, and the upper product is shifted by 2 bits. In 2-bit mode, the lanes hold two input channels with their own weights, and the shift is off.

![One PE in 4-bit and in 2-bit mode](docs/figures/pe.svg)

**Two dataflows** (`Mac/mac_tile.v`). The pin `is_os` decides whether the PE keeps its weight and passes the psum on, or keeps the psum and passes the weight on.

**Accumulation in place** (`SFU/SFU.v`). In WS, the SFU computes the output address of each psum when it arrives and adds it in place. The memory holds only the 16 × 8 outputs instead of all 36 × 9 × 8 psums, which is 95.1% smaller.

## Verification

One tile of a quantized VGG16 layer is the test vector. Every output position holds 8 channels. The first three rows run in `Part3_Reconfigurable/hardware`.

| What is tested | Result | Command |
|---|---|---|
| WS, 4-bit and 2-bit | 16 of 16 output positions match in each mode | `make vanilla act_2b` |
| OS, 4-bit and 2-bit | 8 of 8 match in each mode | `make os_vanilla os_2b` |
| Mode switching | 13 runs on one core instance cover all 12 mode changes, all match | `make switch` |
| Baseline (`Part1_Vanilla/hardware`) | 16 of 16 match | `make vanilla` |
| Zero gating | 16 of 16 match, and Yosys proves the gated PE equal to the baseline PE | [Alpha2 README](Part5_Alpha/Alpha2/README.md) |
| Max pooling with bias | 4 of 4 match with zero and with nonzero bias | [Alpha4 README](Part5_Alpha/Alpha4/README.md) |

## Results

**Precision and dataflow multiply.** Splitting the multiplier gives up to 2.0× the useful work per cycle, and the OS dataflow gives 2.75×. Together they reach 5.50× on the same array.

**Throughput.** One array pass over the test tile:

| Mode | Weight-load cycles | Execute cycles | Useful MACs | MACs per cycle | Share of peak |
|---|---|---|---|---|---|
| WS, 4-bit | 72 | 324 | 9,216 | 23.3 | 36% |
| WS, 2-bit | 144 | 324 | 18,432 | 39.4 | 31% |
| OS, 4-bit | 0 | 72 | 4,608 | 64.0 | 100% |
| OS, 2-bit | 0 | 72 | 9,216 | 128.0 | 100% |

A pass produces 16 output positions in WS and 8 in OS. A MAC is useful when it contributes to an output. The counts leave out resets and the cycles that fill and drain the array. In WS, 2-bit mode gains 1.69× instead of 2.0× because each PE loads two weights.

**Accuracy.** VGG16 on the CIFAR-10 test set, with one layer narrowed to 8 × 8 channels at 4 bits and 16 × 16 at 2 bits:

| Activations | No batch norm after the narrowed layer | Batch norm after every convolution |
|---|---|---|
| 4-bit | 91.51% | 92.09% |
| 2-bit | 90.44% | 90.60% |

These values were measured from the checkpoints in the git history of this repository.

**Hardware cost.** Cyclone 10 GX, from the synthesis table in the [report](Part6_Report/ECE284_report.pdf):

| Metric | Fixed WS 4-bit | Reconfigurable | Change |
|---|---|---|---|
| Clock | 125 MHz | 125 MHz | – |
| LUTs | 8,424 | 9,062 | +7.6% |
| Registers | 12,155 | 12,667 | +4.2% |
| DSP blocks | 60 | 64 | +6.7% |
| Total power | 1,119.85 mW | 1,256.20 mW | +12.2% |

The report calls the two designs Vanilla and Mixed.

## Extensions

`Alpha1` is the array of Part 3. Every other folder in `Part5_Alpha/` is a separate design and is not part of the synthesized array.

| Folder | Extension | Status |
|---|---|---|
| `Alpha1` | The reconfigurable array | All four modes match |
| `Alpha2` | Zero gating: the operand register keeps its value when the activation is zero | Tested, 89.6% fewer register loads on the test tile |
| `Alpha3` | Huffman decoder, one bit per cycle | Tested with symbols 0 to 7 |
| `Alpha4` | 2×2 max pooling and bias in the SFU | Tested |
| `Alpha5` | Batch norm folded into weights and bias, with max pooling | Tested |
| `Alpha6` | Selectable activation function | ReLU, LeakyReLU, ELU and GELU tested in all four modes, and with every 16-bit input ([README](Part5_Alpha/Alpha6/README.md)) |
| `Alpha7` | SFU state machine | Built into every version of the array |
| `Alpha8` | Training code for VGG16 and ConvNeXt | Software |

## Run it

Needs [Icarus Verilog](https://github.com/steveicarus/iverilog) and `make`. GTKWave is optional.

```bash
git clone https://github.com/inQuitiVe/ECE284-Final-VLSI-Scream.git
cd ECE284-Final-VLSI-Scream/Part3_Reconfigurable/hardware
make            # all four modes, one after another
make act_2b     # one mode: vanilla, act_2b, os_vanilla or os_2b
make switch     # all 12 mode changes on one core, about one minute
make view       # open the waveform in GTKWave
```

```
Part1_Vanilla/          fixed WS 4-bit array
Part2_SIMD/             WS with 2-bit and 4-bit activations
Part3_Reconfigurable/   WS and OS with both precisions (start here)
Part4_Poster/           poster
Part5_Alpha/            extensions
Part6_Report/           report, revised after submission, with its LaTeX source
Part7_ProgressReport/   progress report
docs/figures/           figures of this page and their sources
```

## Credits

Final project of UCSD ECE 284 by a team of five, listed in the [report](Part6_Report/ECE284_report.pdf). Many source files carry the notice "Created by prof. Mingu Kang @VVIP Lab in UCSD ECE department. Please do not spread this code without permission", which still applies.
