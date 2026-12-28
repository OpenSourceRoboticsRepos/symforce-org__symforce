"""examples/kernel_example with CuPy arrays instead of torch, checked against float64 numpy."""

import os
import sys

import cupy as cp
import numpy as np

sys.path.insert(0, os.environ.get("CASPAR_KERNEL", "/opt/kernel"))
from generated import caspar_lib as lib


def aligned(dim: int) -> int:
    """Rows of a Caspar array: groups of 4, and a last group of 1, 2 or 4."""
    return 4 * (dim // 4) + [0, 1, 2, 4][dim % 4]


def shared(indices):
    out = cp.empty((len(indices), 2), dtype=cp.int32)
    lib.shared_indices(indices, out)
    return out


def run(n: int, n_out: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    arg0 = rng.random((n, 3), dtype=np.float32)
    arg1 = rng.random((1, 6), dtype=np.float32)
    idx0 = rng.integers(0, n, n, dtype=np.int32)
    idx_out0 = rng.integers(0, n_out, n, dtype=np.int32)
    idx_out1 = rng.permutation(n).astype(np.int32)

    arg0_c = cp.empty((aligned(3), n), dtype=cp.float32)
    arg1_c = cp.empty((aligned(6), 1), dtype=cp.float32)
    lib.matrix31_stacked_to_caspar(cp.asarray(arg0), arg0_c)
    lib.matrix61_stacked_to_caspar(cp.asarray(arg1), arg1_c)
    out0_c = cp.zeros((aligned(2), n_out), dtype=cp.float32)
    out1_c = cp.zeros((aligned(1), n), dtype=cp.float32)
    lib.example_kernel(
        arg0_c, shared(cp.asarray(idx0)), arg1_c, out0_c, shared(cp.asarray(idx_out0)),
        out1_c, cp.asarray(idx_out1), n,
    )
    out0 = cp.empty((n_out, 2), dtype=cp.float32)
    out1 = cp.empty((n, 1), dtype=cp.float32)
    lib.matrix21_caspar_to_stacked(out0_c, out0)
    lib.symbol_caspar_to_stacked(out1_c, out1)

    a = arg0.astype(np.float64)[idx0]
    want0 = np.zeros((n_out, 2))
    np.add.at(want0, idx_out0, 2 * np.column_stack([np.sin(a[:, 0]), np.cos(a[:, 0])]))
    want1 = np.zeros((n, 1))
    want1[idx_out1, 0] = a[:, 2] * arg1.astype(np.float64).sum() + 1
    err0 = np.abs(out0.get() - want0).max() / np.abs(want0).max()
    return max(err0, float(np.abs(out1.get() / want1 - 1).max()))


def main() -> int:
    worst = 0.0
    for n, n_out in ((100, 10), (1024, 10), (100_003, 1000)):
        err = run(n, n_out, seed=n)
        worst = max(worst, err)
        print(f"[kernel] N={n}: max relative error {err:.2e}", flush=True)
    return 0 if worst < 1e-5 else 1


if __name__ == "__main__":
    sys.exit(main())
