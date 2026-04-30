from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np

from .ir import Graph, Var
from .workloads import numpy_gelu


def _value(env: dict[str, Any], item: Var | float | int) -> Any:
    return env[item.name] if isinstance(item, Var) else item


def execute_numpy(graph: Graph, *inputs: np.ndarray) -> list[np.ndarray]:
    env: dict[str, Any] = {}
    for var, arr in zip(graph.inputs, inputs, strict=True):
        env[var.name] = arr

    for op in graph.ops:
        args = [_value(env, arg) for arg in op.inputs]
        if op.primitive == "const":
            out = np.asarray(args[0], dtype=np.float32)
        elif op.primitive == "add":
            out = args[0] + args[1]
        elif op.primitive == "sub":
            out = args[0] - args[1]
        elif op.primitive == "mul":
            out = args[0] * args[1]
        elif op.primitive == "div":
            out = args[0] / args[1]
        elif op.primitive == "matmul":
            out = args[0] @ args[1]
        elif op.primitive == "sum":
            out = np.sum(args[0], axis=op.attrs.get("axis"), keepdims=op.attrs.get("keepdims", False))
        elif op.primitive == "exp":
            out = np.exp(args[0])
        elif op.primitive == "relu":
            out = np.maximum(args[0], 0.0)
        elif op.primitive == "sigmoid":
            out = 1.0 / (1.0 + np.exp(-args[0]))
        elif op.primitive == "gelu":
            out = numpy_gelu(args[0])
        elif op.primitive == "rmsnorm":
            x, weight = args
            eps = op.attrs.get("eps", 1e-6)
            out = x * np.reciprocal(np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * weight
        elif op.primitive == "swiglu":
            x, gate = args
            out = x * (gate / (1.0 + np.exp(-gate)))
        else:
            raise NotImplementedError(f"unknown primitive {op.primitive}")
        env[op.out.name] = out

    return [env[out.name] for out in graph.outputs]


def require_jax():
    try:
        import jax
        import jax.numpy as jnp
    except Exception as exc:  # pragma: no cover - depends on optional install
        raise RuntimeError("JAX is not installed. Try `pip install -e '.[jax]'`.") from exc
    return jax, jnp


def jax_rmsnorm_swiglu(eps: float = 1e-6) -> Callable[..., Any]:
    _, jnp = require_jax()

    def fn(x, rms_weight, w_gate, w_up):
        variance = jnp.mean(x * x, axis=-1, keepdims=True)
        normed = x * jax_lax_rsqrt(variance + eps) * rms_weight
        gate = normed @ w_gate
        up = normed @ w_up
        return up * jax_lax_sigmoid(gate) * gate

    return fn


def jax_lax_rsqrt(x):
    jax, _ = require_jax()
    return jax.lax.rsqrt(x)


def jax_lax_sigmoid(x):
    jax, _ = require_jax()
    return jax.nn.sigmoid(x)


@dataclass
class BenchResult:
    backend: str
    compile_ms: float
    p50_ms: float
    p95_ms: float
    runs: int
    extra: dict[str, Any]


def _block_until_ready(value: Any) -> Any:
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
    return value


def benchmark(fn: Callable[..., Any], *args: Any, warmup: int = 5, runs: int = 30, backend: str = "unknown") -> BenchResult:
    start = perf_counter()
    compiled_or_first = fn(*args)
    _block_until_ready(compiled_or_first)
    compile_ms = (perf_counter() - start) * 1000.0

    for _ in range(warmup):
        _block_until_ready(fn(*args))

    samples = []
    for _ in range(runs):
        t0 = perf_counter()
        _block_until_ready(fn(*args))
        samples.append((perf_counter() - t0) * 1000.0)
    return BenchResult(
        backend=backend,
        compile_ms=compile_ms,
        p50_ms=float(np.percentile(samples, 50)),
        p95_ms=float(np.percentile(samples, 95)),
        runs=runs,
        extra={},
    )


def dump_jax_compiler_ir(fn: Callable[..., Any], *args: Any, dialect: str = "hlo") -> str:
    jax, _ = require_jax()
    lowered = jax.jit(fn).lower(*args)
    try:
        return str(lowered.compiler_ir(dialect=dialect))
    except TypeError:
        return str(lowered.compiler_ir())
