# Part 3: OS/WS Reconfigurable Version

## Overview

Part 3 extends Part 2 by adding **Output Stationary (OS) dataflow** support in addition to Weight Stationary (WS). This version provides full reconfigurability for both SIMD (2-bit/4-bit) and dataflow (OS/WS) modes.

## Features

- **Reconfigurable SIMD**: Switchable activation bit-width (2-bit or 4-bit)
- **Reconfigurable Dataflow**: Switchable between Weight Stationary (WS) and Output Stationary (OS) modes
- **ReLU Activation**: Standard ReLU activation function
- **Complete System Integration**: Full pipeline with all reconfiguration options

## Directory Structure

```
Part5_Alpha/Alpha1/hardware/
├── src/                 # Verilog source code
│   ├── core_tb.v       # Testbench
│   ├── core.v          # Top-level core module
│   ├── corelet.v       # Corelet (MAC array + FIFOs)
│   ├── mac/            # MAC array modules
│   ├── SFU/            # Summation and Function Unit
│   ├── fifo/           # FIFO modules (L0, OFIFO)
│   └── sram/           # SRAM modules
├── golden/             # Test data files
│   ├── ws2bit/         # WS mode, 2-bit activation data
│   ├── ws4bit/         # WS mode, 4-bit activation data
│   ├── os2bit/         # OS mode, 2-bit activation data
│   └── os4bit/         # OS mode, 4-bit activation data
├── filelist            # WS mode file list
├── filelist_os         # OS mode file list
└── Makefile            # Build system
```

## Golden Data Format

- **Binary files** (`*.txt`): Raw binary data for hardware simulation
- **Viz files** (`viz/*.txt`): Human-readable decimal format for debugging
- **Activation files**: `activation_tile*.txt`
- **Weight files**: `weight_itile*_otile*_kij*.txt`
- **Output files**: 
  - `output.txt`: Final output after ReLU activation

## Makefile Usage

### Basic Commands

```bash
cd Part5_Alpha/Alpha1/hardware
make [target]
```

### Available Targets

#### Vanilla Modes (4-bit activation, WS mode)

- **`vanilla`** (default): 4-bit activation, Weight Stationary, ReLU
  ```bash
  make vanilla
  ```

#### 2-bit Activation Modes (WS mode)

- **`act_2b`**: 2-bit activation, Weight Stationary, ReLU
  ```bash
  make act_2b
  ```

#### OS Vanilla Modes (4-bit activation, OS mode)

- **`os_vanilla`**: 4-bit activation, Output Stationary, ReLU
  ```bash
  make os_vanilla
  ```

#### OS 2-bit Modes (2-bit activation, OS mode)

- **`os_2b`**: 2-bit activation, Output Stationary, ReLU
  ```bash
  make os_2b
  ```

#### Utility Commands

- **`all`**: Run all four modes sequentially
  ```bash
  make all
  ```

- **`clean`**: Remove compiled files and VCD waveforms
  ```bash
  make clean
  ```

- **`view`**: View waveform with gtkwave (requires VCD file)
  ```bash
  make view
  ```

- **`help`**: Show all available targets
  ```bash
  make help
  ```

### Mode Summary Table

| Target | Activation | Dataflow | Activation Function |
|--------|-----------|----------|-------------------|
| `vanilla` | 4-bit | WS | ReLU |
| `act_2b` | 2-bit | WS | ReLU |
| `os_vanilla` | 4-bit | OS | ReLU |
| `os_2b` | 2-bit | OS | ReLU |

### Compilation Flags

The Makefile uses the following compilation flags:
- **`-DACT_2BIT`**: Enable 2-bit activation mode
- **`-DIS_OS`**: Enable Output Stationary dataflow mode

## Manual Compilation

Example manual compilation commands:

```bash
# 4-bit, WS, ReLU (vanilla)
iverilog -f filelist -o compiled
vvp compiled

# 2-bit, WS, ReLU
iverilog -DACT_2BIT -f filelist -o compiled
vvp compiled

# 4-bit, OS, ReLU
iverilog -DIS_OS -f filelist_os -o compiled
vvp compiled

# 2-bit, OS, ReLU
iverilog -DACT_2BIT -DIS_OS -f filelist_os -o compiled
vvp compiled
```

## Test Data Organization

Test data is organized by mode:
- **`golden/ws4bit/`**: Weight Stationary, 4-bit activation
- **`golden/ws2bit/`**: Weight Stationary, 2-bit activation
- **`golden/os4bit/`**: Output Stationary, 4-bit activation
- **`golden/os2bit/`**: Output Stationary, 2-bit activation

The testbench automatically selects the correct golden data based on the compilation flags.

## Dataflow Modes

### Weight Stationary (WS)
- Weights are stationary in the MAC array
- Activations flow through the array
- Efficient for weight reuse scenarios

### Output Stationary (OS)
- Output partial sums are stationary
- Weights and activations flow through the array
- Efficient for different access patterns

## Notes

- Part 3 provides full reconfigurability for both SIMD and dataflow modes
- The activation function is ReLU. LeakyReLU, ELU and GELU are in [`Alpha6`](../../Alpha6/README.md)
- The testbench automatically configures based on Makefile target selection

