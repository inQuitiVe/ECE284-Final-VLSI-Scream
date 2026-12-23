#!/usr/bin/env python3
"""Print the two lookup tables of src/SFU/ActivationFunction.v.

Both tables hold g(u) for u = 0, 1/8, ..., 31/8 with FRAC fraction bits:
  ELU   g(u) = 1 - exp(-u)
  GELU  g(u) = u * Phi(-u), where Phi is the normal cumulative distribution
"""
import math

FRAC = 12


def elu(u):
    return 1.0 - math.exp(-u)


def gelu(u):
    return u * 0.5 * math.erfc(u / math.sqrt(2.0))


if __name__ == "__main__":
    for name, g in (("elu_table", elu), ("gelu_table", gelu)):
        print(name)
        for i in range(0, 32, 4):
            print("   ", " ".join(f"5'd{j}: {name} = {FRAC}'d{round(g(j / 8) * 2**FRAC)};" for j in range(i, i + 4)))
