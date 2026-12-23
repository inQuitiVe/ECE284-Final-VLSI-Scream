# Makefile for ECE284 Final VLSI Scream Project - Part1
# Usage: make [target]

# Compiler and flags
IVERILOG = iverilog
VVP = vvp
VIEWER = gtkwave

# File list (relative to sim/ directory)
FILELIST = filelist

# Default target
.DEFAULT_GOAL := vanilla

# Vanilla mode (no special defines)
vanilla:
	@echo "=========================================="
	@echo "Running VANILLA mode (default)"
	@echo "=========================================="
	cd sim && $(IVERILOG) -f $(FILELIST) -o compiled
	cd sim && $(VVP) compiled

# Clean compiled files
clean:
	@echo "Cleaning compiled files..."
	rm -f sim/compiled sim/core_tb.vcd
	@echo "Clean completed!"

# View waveform (requires gtkwave)
view:
	@if [ -f sim/core_tb.vcd ]; then \
		$(VIEWER) sim/core_tb.vcd & \
	else \
		echo "Error: core_tb.vcd not found. Please run a test first."; \
	fi

# Help message
help:
	@echo "Available targets:"
	@echo "  vanilla      - Default mode (4-bit, WS)"
	@echo "  clean        - Remove compiled files and VCD"
	@echo "  view         - View waveform with gtkwave"
	@echo "  help         - Show this help message"

.PHONY: vanilla clean view help


