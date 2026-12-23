# Alpha 6: Flexible Activation Functions

## Overview

Alpha 6 implements flexible activation function support, allowing the accelerator to switch between multiple activation functions: ReLU, ELU, LeakyReLU, and GELU. This innovation provides hardware-level support for different activation functions without requiring separate implementations.

## Key Innovation

The `ActivationFunction` module provides a unified interface that supports all four activation functions through a mode selection signal (`act_func_mode`), eliminating the need for separate hardware modules for each activation type.

## Features

- **Multiple Activation Functions**: ReLU, ELU, LeakyReLU, and GELU
- **Rounded to the Nearest Integer**: Every output equals the function value rounded to an integer
- **Reconfigurable at Runtime**: Switch activation functions via `act_func_mode` signal
- **2-bit and 4-bit Activations**: Both run in WS dataflow

## Activation Functions

The input is an integer partial sum (psum). One psum step stands for a real value, `act_alpha / (2^act_bits - 1) * w_alpha / 7`, which comes from the quantizer of the layer. ELU and GELU are defined on real values, so the input `act_lsb` gives the hardware this step as a power of two: `2^(act_lsb - 3)`, from 1/8 to 16. ReLU and LeakyReLU do not depend on it.

All four functions have the form `f(x) = max(x, 0) - g(|x|)`:

| Mode | Function | g(u) | Implementation |
|---|---|---|---|
| `2'b00` | ReLU | 0 | |
| `2'b01` | ELU, α = 1 | `1 - exp(-u)` for x < 0 | 32-entry table, 1 from u = 4 on |
| `2'b10` | LeakyReLU, slope 1/64 | `u / 64` for x < 0 | Shift by 6 bits |
| `2'b11` | GELU | `u * Φ(-u)` | 32-entry table, 0 from u = 4 on |

`Φ` is the normal cumulative distribution. The tables hold `g(u)` in steps of 1/8 with 12 fraction bits. `golden/make_activation_table.py` prints them.

## Directory Structure

```
Alpha6/
├── src/
│   ├── core_tb.v              # Testbench of the full core
│   ├── activation_tb.v        # Test of ActivationFunction.v with every 16-bit input
│   ├── core.v                 # Top-level core module
│   ├── corelet.v              # Corelet module
│   ├── Mac/                   # MAC array modules
│   ├── SFU/
│   │   ├── SFU.v              # SFU with activation function support
│   │   ├── ActivationFunction.v  # Unified activation function module
│   │   ├── ReLU.v             # Original ReLU module (for reference)
│   │   └── onij_calculator.v  # Output address calculator
│   ├── FIFO/                  # FIFO modules
│   └── SRAM/                  # SRAM modules
├── golden/
│   ├── make_activation_table.py   # Prints the tables of ActivationFunction.v
│   ├── make_activation_golden.py  # Generates the expected outputs with PyTorch
│   ├── ws2bit/                # WS mode, 2-bit test data
│   └── ws4bit/                # WS mode, 4-bit test data
├── filelist                   # Verilog file list
└── Makefile                   # Build system with activation function modes
```

## Makefile Usage

### Basic Commands

```bash
cd Part5_Alpha/Alpha6
make [target]
```

### Available Targets

The Makefile supports all combinations of:
- **Activation bit-width**: 2-bit or 4-bit
- **Activation function**: ReLU, ELU, LeakyReLU, or GELU

All of them run in Weight Stationary (WS) dataflow. The Makefile also has `os_*` targets for Output Stationary (OS) dataflow. They do not pass, because `core_tb.v` of this folder drives WS data only.

#### Vanilla Modes (4-bit activation, WS mode)

- **`vanilla`**: ReLU activation (default)
  ```bash
  make vanilla
  ```

- **`vanilla_elu`**: ELU activation
  ```bash
  make vanilla_elu
  ```

- **`vanilla_leaky`**: LeakyReLU activation
  ```bash
  make vanilla_leaky
  ```

- **`vanilla_gelu`**: GELU activation
  ```bash
  make vanilla_gelu
  ```

#### 2-bit Activation Modes (WS mode)

- **`act_2b`**: 2-bit, ReLU
- **`act_2b_elu`**: 2-bit, ELU
- **`act_2b_leaky`**: 2-bit, LeakyReLU
- **`act_2b_gelu`**: 2-bit, GELU

#### Utility Commands

- **`activation`**: Test `ActivationFunction.v` alone with every 16-bit input
  ```bash
  make activation
  ```

- **`all`**: Run `activation` and the eight WS modes
  ```bash
  make all
  ```

- **`clean`**: Remove compiled files
  ```bash
  make clean
  ```

- **`view`**: View waveform
  ```bash
  make view
  ```

- **`help`**: Show all available targets
  ```bash
  make help
  ```

### Complete Target List

| Target | Activation | Dataflow | Activation Function |
|--------|-----------|----------|-------------------|
| `vanilla` | 4-bit | WS | ReLU |
| `vanilla_elu` | 4-bit | WS | ELU |
| `vanilla_leaky` | 4-bit | WS | LeakyReLU |
| `vanilla_gelu` | 4-bit | WS | GELU |
| `act_2b` | 2-bit | WS | ReLU |
| `act_2b_elu` | 2-bit | WS | ELU |
| `act_2b_leaky` | 2-bit | WS | LeakyReLU |
| `act_2b_gelu` | 2-bit | WS | GELU |

### Compilation Flags

- **`-DACT_2BIT`**: Enable 2-bit activation mode
- **`-DACT_FUNC_ELU`**: Select ELU activation function
- **`-DACT_FUNC_LEAKY`**: Select LeakyReLU activation function
- **`-DACT_FUNC_GELU`**: Select GELU activation function

## Implementation Details

### ActivationFunction Module

The `ActivationFunction` module (`src/SFU/ActivationFunction.v`) provides:
- **Input**: `in[psum_bw-1:0]` - Input data
- **Control**: `act_func_mode[1:0]` - Activation function selection
- **Scale**: `act_lsb[2:0]` - Real value of one psum step, `2^(act_lsb - 3)`
- **Output**: `out[psum_bw-1:0]` - Activated output

## Tests

| Test | What is compared | Result |
|---|---|---|
| `make activation` | All 65,536 inputs for each function, and for ELU and GELU also all 8 values of `act_lsb`, against the function computed in floating point | 0 wrong outputs |
| `make vanilla`, `vanilla_elu`, `vanilla_leaky`, `vanilla_gelu` | Full core, 4-bit test tile, against PyTorch | 16 of 16 output positions match in each mode |
| `make act_2b`, `act_2b_elu`, `act_2b_leaky`, `act_2b_gelu` | Full core, 2-bit test tile, against PyTorch | 16 of 16 match in each mode |

Icarus Verilog 13 and Synopsys VCS L-2016.06 give the same results.

In the 2-bit tile, one psum step is worth 2.46. ELU and GELU then round to the same integers as ReLU, so only `make activation` and the 4-bit tile tell these functions apart.

## Golden Data

`golden/make_activation_golden.py` applies the PyTorch functions to the psums before activation and writes `out_leaky.txt`, `out_elu.txt` and `out_gelu.txt` in both data folders. It uses the learned step of the tested layer, and the hardware uses the nearest power of two:

| Data | Learned step | Hardware step |
|---|---|---|
| `ws4bit` | 0.2506, from the checkpoint `VGG16_standard_4bit` | 1/4 |
| `ws2bit` | 2.4569, from the checkpoint `VGG16_standard_2bit` | 2 |

The checkpoint that produced the `ws4bit` data is not in this repository, so its own step is not known. Over all quantized layers of the four VGG16 checkpoints, the power of two changes an ELU output by at most 2 steps and a GELU output by at most 1.

The files `output_elu.txt`, `output_leaky.txt` and `output_gelu.txt` in `ws2bit` and the scripts `*elu*.py` and `process_temp.py` are older versions. No test uses them.

## Integration

The `ActivationFunction` module is integrated into the SFU:
- Replaces the original `ReLU` module instances
- Adds the inputs `act_func_mode` and `act_lsb`, which the testbench drives

## Notes

- All activation functions are quantized to 16-bit signed integers
- The testbench sets the activation function at compile time (via Makefile)
