from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .backends import jax_rmsnorm_swiglu, require_jax


@dataclass(frozen=True)
class TrafficEstimate:
    bytes_read: int
    bytes_written: int

    @property
    def total_bytes(self) -> int:
        return self.bytes_read + self.bytes_written


def estimate_rmsnorm_swiglu_traffic(batch: int, hidden: int, intermediate: int, bytes_per_elem: int = 4) -> TrafficEstimate:
    """Approximate HBM traffic for the unfused RMSNorm + two matmul + SwiGLU path.

    This is deliberately conservative and explanatory, not a profiler
    replacement. It gives an interview-ready way to discuss memory traffic.
    """
    x = batch * hidden
    rms_weight = hidden
    normed = batch * hidden
    weights = 2 * hidden * intermediate
    gate_up = 2 * batch * intermediate
    out = batch * intermediate
    reads = x + rms_weight + normed + weights + gate_up
    writes = normed + gate_up + out
    return TrafficEstimate(reads * bytes_per_elem, writes * bytes_per_elem)


def fused_rmsnorm_swiglu_pallas(eps: float = 1e-6):
    """Return a Pallas-backed RMSNorm+SwiGLU function when available.

    The current GPU-ready step fuses the SwiGLU epilogue with `pallas_call`
    after JAX computes RMSNorm and the two projections. The project remains
    runnable locally by falling back to pure JAX when Pallas is unavailable.

    Next GPU milestone:
    - implement a row-blocked Pallas kernel that combines RMSNorm with the
      projection epilogue for target transformer shapes,
    - compare against XLA's fusion using HLO and p50/p95 latency,
    - report achieved bandwidth from `TrafficEstimate.total_bytes / runtime`.
    """
    jax, jnp = require_jax()
    baseline = jax_rmsnorm_swiglu(eps)

    try:
        from jax.experimental import pallas as pl
    except Exception:
        return baseline

    def swiglu_kernel(up_ref, gate_ref, out_ref):
        gate = gate_ref[...]
        out_ref[...] = up_ref[...] * jax.nn.sigmoid(gate) * gate

    def swiglu_pallas(up, gate):
        return pl.pallas_call(
            swiglu_kernel,
            out_shape=jax.ShapeDtypeStruct(up.shape, up.dtype),
        )(up, gate)

    def fn(x, rms_weight, w_gate, w_up):
        variance = jnp.mean(x * x, axis=-1, keepdims=True)
        normed = x * jax.lax.rsqrt(variance + eps) * rms_weight
        gate = normed @ w_gate
        up = normed @ w_up
        return swiglu_pallas(up, gate)

    return fn


def swiglu_pallas_epilogue():
    """Expose the standalone Pallas SwiGLU epilogue for focused benchmarks."""
    jax, _ = require_jax()
    from jax.experimental import pallas as pl

    def kernel(up_ref, gate_ref, out_ref):
        gate = gate_ref[...]
        out_ref[...] = up_ref[...] * jax.nn.sigmoid(gate) * gate

    def fn(up, gate):
        return pl.pallas_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct(up.shape, up.dtype),
        )(up, gate)

    return fn


def pallas_status() -> dict[str, Any]:
    try:
        jax, _ = require_jax()
        from jax.experimental import pallas as pl
        devices = [str(d) for d in jax.devices()]
        return {"jax": jax.__version__, "pallas": pl.__name__, "devices": devices}
    except Exception as exc:
        return {"available": False, "reason": str(exc)}
