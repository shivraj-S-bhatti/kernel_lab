from __future__ import annotations

import numpy as np


def mlp_block(x, w1, w2):
    return (x @ w1).gelu() @ w2


def rmsnorm_swiglu(x, rms_weight, w_gate, w_up, eps: float = 1e-6):
    normed = x.rmsnorm(rms_weight, eps=eps)
    gate = normed @ w_gate
    up = normed @ w_up
    return up.swiglu(gate)


def numpy_gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def numpy_rmsnorm_swiglu(
    x: np.ndarray,
    rms_weight: np.ndarray,
    w_gate: np.ndarray,
    w_up: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    variance = np.mean(x * x, axis=-1, keepdims=True)
    normed = x * np.reciprocal(np.sqrt(variance + eps)) * rms_weight
    gate = normed @ w_gate
    up = normed @ w_up
    return up * (gate / (1.0 + np.exp(-gate)))


def random_inputs(batch: int = 128, hidden: int = 512, intermediate: int = 1024, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((batch, hidden), dtype=np.float32)
    rms_weight = rng.standard_normal((hidden,), dtype=np.float32)
    w_gate = rng.standard_normal((hidden, intermediate), dtype=np.float32) / np.sqrt(hidden)
    w_up = rng.standard_normal((hidden, intermediate), dtype=np.float32) / np.sqrt(hidden)
    return x, rms_weight, w_gate, w_up
