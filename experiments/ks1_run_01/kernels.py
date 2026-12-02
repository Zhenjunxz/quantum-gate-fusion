"""Standalone extraction of the A/B numerical kernels (PR9 f62cd78).
The loop order, arithmetic and serial Numba JIT match the upstream kernels.
For official runs use --upstream with the original integrated repository.
"""
import numpy as np
from numba import njit

@njit(cache=True)
def _apply_h_inplace(state, target):
    stride = 1 << target
    span = stride << 1
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    for base in range(0, state.size, span):
        for offset in range(stride):
            i = base + offset
            j = i + stride
            a = state[i]
            b = state[j]
            state[i] = (a + b) * inv_sqrt2
            state[j] = (a - b) * inv_sqrt2

@njit(cache=True)
def _baseline_targets_kernel(state, q1, q2):
    _apply_h_inplace(state, q1)
    _apply_h_inplace(state, q2)

@njit(cache=True)
def _fusion_kernel(state, q1, q2):
    low_stride = 1 << min(q1, q2)
    high_stride = 1 << max(q1, q2)
    for block in range(0, state.size, 2 * high_stride):
        for subgroup in range(0, high_stride, 2 * low_stride):
            for offset in range(low_stride):
                i00 = block + subgroup + offset
                i01 = i00 + low_stride
                i10 = i00 + high_stride
                i11 = i10 + low_stride
                a, b, c, d = state[i00], state[i01], state[i10], state[i11]
                state[i00] = (a + b + c + d) * 0.5
                state[i01] = (a - b + c - d) * 0.5
                state[i10] = (a + b - c - d) * 0.5
                state[i11] = (a - b - c + d) * 0.5
