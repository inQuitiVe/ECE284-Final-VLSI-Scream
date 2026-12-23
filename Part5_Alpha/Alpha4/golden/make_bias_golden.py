#!/usr/bin/env python3
"""
Generate out_bias.txt: the expected SFU output for the biases in bias.txt.

Independent of the RTL: accumulates psum_kij*.txt over the 3x3 kernel, adds the
bias of each channel once, then applies 2x2 max pooling and ReLU.
With a zero bias the same code must reproduce out.txt, which is checked first.
"""
import os

DIR = os.path.dirname(os.path.abspath(__file__))
CH = 8


def read(name):
    """Data lines as lists of signed 16-bit values, index 0 = channel 0 (rightmost)."""
    rows = []
    with open(os.path.join(DIR, name)) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                vals = [int(line[16 * i:16 * i + 16], 2) for i in range(CH)][::-1]
                rows.append([v - 65536 if v & 0x8000 else v for v in vals])
    return rows


def sfu(psums, bias):
    acc = [[[bias[c] + sum(psums[3 * kr + kc][6 * (y + kr) + x + kc][c]
                           for kr in range(3) for kc in range(3))
             for c in range(CH)] for x in range(4)] for y in range(4)]
    return [[max(0, *(acc[y + dy][x + dx][c] for dy in (0, 1) for dx in (0, 1)))
             for c in range(CH)] for y in (0, 2) for x in (0, 2)]


psums = [read(f'psum_kij{k}.txt') for k in range(9)]
bias = read('bias.txt')[0]
assert sfu(psums, [0] * CH) == read('out.txt'), 'zero bias does not reproduce out.txt'

with open(os.path.join(DIR, 'out.txt')) as f:
    header = [line for line in f if line.startswith('#')]
with open(os.path.join(DIR, 'out_bias.txt'), 'w') as f:
    f.writelines(header)
    for row in sfu(psums, bias):
        f.write(''.join(format(v & 0xFFFF, '016b') for v in reversed(row)) + '\n')
print('bias (ch0..ch7):', bias)
print('out.txt reproduced with zero bias; out_bias.txt written')
