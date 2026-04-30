from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from .ir import Graph, Op, Var


def _broadcast_shape(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    return np.broadcast_shapes(a, b)


@dataclass
class TraceContext:
    ops: list[Op]
    counter: int = 0

    def fresh(self, shape: tuple[int, ...], dtype: str = "float32") -> Var:
        var = Var(f"v{self.counter}", tuple(shape), dtype)
        self.counter += 1
        return var

    def emit(self, primitive: str, inputs: tuple[Any, ...], shape: tuple[int, ...], attrs: dict[str, Any] | None = None) -> "Tracer":
        out = self.fresh(shape)
        self.ops.append(Op(out, primitive, inputs, attrs or {}))
        return Tracer(out, self)


class Tracer:
    def __init__(self, var: Var, ctx: TraceContext) -> None:
        self.var = var
        self.ctx = ctx

    @property
    def shape(self) -> tuple[int, ...]:
        return self.var.shape

    @property
    def dtype(self) -> str:
        return self.var.dtype

    def __add__(self, other: "Tracer" | float) -> "Tracer":
        other = ensure_tracer(other, self.ctx)
        return self.ctx.emit("add", (self.var, other.var), _broadcast_shape(self.shape, other.shape))

    def __radd__(self, other: "Tracer" | float) -> "Tracer":
        return self + other

    def __sub__(self, other: "Tracer" | float) -> "Tracer":
        other = ensure_tracer(other, self.ctx)
        return self.ctx.emit("sub", (self.var, other.var), _broadcast_shape(self.shape, other.shape))

    def __mul__(self, other: "Tracer" | float) -> "Tracer":
        other = ensure_tracer(other, self.ctx)
        return self.ctx.emit("mul", (self.var, other.var), _broadcast_shape(self.shape, other.shape))

    def __rmul__(self, other: "Tracer" | float) -> "Tracer":
        return self * other

    def __truediv__(self, other: "Tracer" | float) -> "Tracer":
        other = ensure_tracer(other, self.ctx)
        return self.ctx.emit("div", (self.var, other.var), _broadcast_shape(self.shape, other.shape))

    def __matmul__(self, other: "Tracer") -> "Tracer":
        if len(self.shape) != 2 or len(other.shape) != 2:
            raise ValueError("trace matmul currently supports rank-2 tensors")
        return self.ctx.emit("matmul", (self.var, other.var), (self.shape[0], other.shape[1]))

    def sum(self, axis: int | None = None, keepdims: bool = False) -> "Tracer":
        if axis is None:
            shape: tuple[int, ...] = ()
        else:
            ax = axis if axis >= 0 else axis + len(self.shape)
            dims = list(self.shape)
            if keepdims:
                dims[ax] = 1
            else:
                dims.pop(ax)
            shape = tuple(dims)
        return self.ctx.emit("sum", (self.var,), shape, {"axis": axis, "keepdims": keepdims})

    def mean(self, axis: int | None = None, keepdims: bool = False) -> "Tracer":
        if axis is None:
            denom = np.prod(self.shape)
        else:
            denom = self.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) / float(denom)

    def exp(self) -> "Tracer":
        return self.ctx.emit("exp", (self.var,), self.shape)

    def relu(self) -> "Tracer":
        return self.ctx.emit("relu", (self.var,), self.shape)

    def sigmoid(self) -> "Tracer":
        return self.ctx.emit("sigmoid", (self.var,), self.shape)

    def gelu(self) -> "Tracer":
        return self.ctx.emit("gelu", (self.var,), self.shape)

    def rmsnorm(self, weight: "Tracer", eps: float = 1e-6) -> "Tracer":
        return self.ctx.emit("rmsnorm", (self.var, weight.var), self.shape, {"eps": eps})

    def swiglu(self, gate: "Tracer") -> "Tracer":
        return self.ctx.emit("swiglu", (self.var, gate.var), self.shape)


def ensure_tracer(value: Tracer | float | int, ctx: TraceContext) -> Tracer:
    if isinstance(value, Tracer):
        return value
    const = ctx.fresh(())
    ctx.ops.append(Op(const, "const", (float(value),), {}))
    return Tracer(const, ctx)


def trace(fn: Callable[..., Tracer | tuple[Tracer, ...]], *input_shapes: tuple[int, ...]) -> Graph:
    ctx = TraceContext([])
    inputs = [ctx.fresh(shape) for shape in input_shapes]
    args = [Tracer(var, ctx) for var in inputs]
    output = fn(*args)
    outputs = list(output) if isinstance(output, tuple) else [output]
    return Graph(inputs, ctx.ops, [out.var for out in outputs])
