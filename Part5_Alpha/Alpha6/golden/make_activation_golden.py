#!/usr/bin/env python3
"""Generate the expected outputs of LeakyReLU, ELU and GELU with PyTorch.

Input:  the psums of the test tile before the activation function
          ws4bit/out_raw.txt          (8 channels, 16 output positions)
          ws2bit/calc_psum_output.txt (accumulated here as the SFU does)
Output: ws4bit/out_{leaky,elu,gelu}.txt and ws2bit/out_{leaky,elu,gelu}.txt

An integer psum times LSB is the real value on which PyTorch evaluates the
function. The result is divided by LSB and rounded to an integer again.
LSB = act_alpha / (2^act_bits - 1) * w_alpha / 7 of the tested layer
(features.27) in the trained checkpoints:
  2-bit  2.4569  VGG16_standard_2bit, the checkpoint of the ws2bit data
  4-bit  0.2506  VGG16_standard_4bit. The checkpoint of the ws4bit data is not
                 in this repository, so its own scale is not known.
The hardware uses the nearest power of two (2 and 1/4).
"""
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "ws2bit"))
from make_expected_from_psum import calculate_o_addr, read_calc_psum_output  # noqa: E402

LSB = {"ws4bit": 0.2506, "ws2bit": 2.4569}
FUNCTIONS = {
    "leaky": lambda x: F.leaky_relu(x, negative_slope=1 / 64),
    "elu": F.elu,
    "gelu": F.gelu,
}
HEADER = [
    "#time0co7[msb-lsb],time0co6[msb-lst],....,time0col0[msb-lst]#",
    "#time1co7[msb-lsb],time1co6[msb-lst],....,time1col0[msb-lst]#",
    "#................#",
]


def read_binary(path):
    """Rows of eight signed 16-bit values, channel 7 first."""
    rows = []
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#"):
            words = [int(line[i:i + 16], 2) for i in range(0, 128, 16)]
            rows.append([w - 65536 if w >= 32768 else w for w in words])
    return torch.tensor(rows)


def accumulate_2bit():
    """Sum the psums of all kernel positions, channel 7 first."""
    psum = torch.zeros(16, 8, dtype=torch.long)
    for kij, by_nij in read_calc_psum_output(os.path.join(HERE, "ws2bit/calc_psum_output.txt")).items():
        for nij, values in by_nij.items():
            addr, valid = calculate_o_addr(nij, kij)
            if valid:
                psum[addr] += torch.tensor(values)
    return psum.flip(1)  # the file lists channel 0 first


def write_binary(path, rows):
    with open(path, "w") as f:
        f.write("\n".join(HEADER) + "\n")
        for row in rows.tolist():
            f.write("".join(format(v & 0xFFFF, "016b") for v in row) + "\n")


def main():
    raw = {"ws4bit": read_binary(os.path.join(HERE, "ws4bit/out_raw.txt")), "ws2bit": accumulate_2bit()}
    relu = {"ws4bit": "out.txt", "ws2bit": "expected_output_from_psum_binary.txt"}
    for name, psum in raw.items():
        # The psums must reproduce the ReLU reference that the other tests use.
        assert torch.equal(psum.clamp(min=0), read_binary(os.path.join(HERE, name, relu[name]))), name
        for func, apply in FUNCTIONS.items():
            out = (apply(psum.double() * LSB[name]) / LSB[name]).round().long()
            write_binary(os.path.join(HERE, name, f"out_{func}.txt"), out)
            print(f"{name} {func:5s} {int((out != psum.clamp(min=0)).sum()):3d} of {psum.numel()} outputs differ from ReLU")


if __name__ == "__main__":
    main()
