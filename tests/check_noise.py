"""The random bits for Dropout: runtime/noise.h against the same in numpy, and whether they are random. Needs g++, no board.

  python3 tests/check_noise.py
"""

import ctypes
import itertools
import os
import subprocess
import tempfile

import numpy as np

GOLDEN = 0x9E3779B97F4A7C15


def mix(z):
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def draw(seed, step, core, part, n, keep):
    """Part number part of noise: n int16 numbers whose bits are 1 with a probability of keep."""
    key = np.zeros((1, 1), np.uint64)
    for v in seed, step, core, part:
        key = mix(key + np.uint64(v))
    digits = mix(key + np.arange(1, n // 4 * 32 + 1, dtype=np.uint64).reshape(-1, 32) * np.uint64(GOLDEN))
    less, still, keep = 0 * digits[:, 0], ~(0 * digits[:, 0]), min(round(keep * 2**32), 2**32 - 1)
    for k in range(32):
        if keep >> (31 - k) & 1:
            less, still = less | still & ~digits[:, k], still & digits[:, k]
        else:
            still = still & ~digits[:, k]
    return less.view(np.int16)


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    masks = [[4, 0.9], [2048, 0.5], [40, 0.1], [2048, 0.9], [2048, 0.3]]
    flat = [v for m in masks for v in m]
    total = sum(n for n, _ in masks)
    with tempfile.TemporaryDirectory() as d:
        with open(os.path.join(d, "n.cc"), "w") as f:
            f.write(f'''#include "{here}/../bputrain/runtime/noise.h"
extern "C" void fill(uint64_t *to, const double *m, int n, uint64_t seed, uint64_t step, int core) {{
  fill_noise(to, {{m, m + n}}, seed, step, core);
}}''')
        subprocess.run(["g++", "-std=c++17", "-O2", "-shared", "-fPIC", f.name, "-o", f"{d}/n.so"], check=True)
        lib = ctypes.CDLL(f"{d}/n.so")
    cases = list(itertools.product((0, 1, 2**63), (1, 2, 100000), (0, 1, 3)))
    seen = []
    for seed, step, core in cases:
        got = np.empty(total, np.int16)
        lib.fill(got.ctypes.data_as(ctypes.c_void_p), (ctypes.c_double * len(flat))(*flat), len(flat), ctypes.c_uint64(seed),
                 ctypes.c_uint64(step), core)
        want = np.concatenate([draw(seed, step, core, p, *m) for p, m in enumerate(masks)])
        assert np.array_equal(got, want), f"C++ and numpy differ for seed {seed}, step {step}, core {core}"
        seen.append(np.unpackbits(got.view(np.uint8)))
    print(f"OK C++ and numpy agree on {len(cases)} times {total} numbers")

    seen, end = np.array(seen, np.float64), 0
    for n, keep in masks:  # in standard deviations: how many ones, and what steps, cores, seeds and neighbors have in common
        bits, end = (seen[:, end * 16:(end + n) * 16] - keep) / (keep * (1 - keep)) ** 0.5, end + n
        off = abs(bits.sum()) / bits.size**0.5
        pairs = np.abs(np.triu(bits @ bits.T, 1)).max() / bits.shape[1] ** 0.5
        near = max(abs((bits[:, k:] * bits[:, :-k]).sum()) / bits[:, k:].size ** 0.5 for k in (1, 2, 8, 16, 32))
        assert off < 5 and pairs < 6 and near < 5, (n, keep, off, pairs, near)
        print(f"OK {keep} of {n * 16} bits: off by {off:.1f} sigmas, pairs {pairs:.1f}, neighbors {near:.1f}")


if __name__ == "__main__":
    main()
