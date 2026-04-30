from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np


ArrayLike = float | int | list[float] | np.ndarray


def _array(data: ArrayLike) -> np.ndarray:
    return np.asarray(data, dtype=np.float32)


def _unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum a broadcasted gradient back to an input shape."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad.reshape(shape)


@dataclass(frozen=True)
class Dependency:
    tensor: "Tensor"
    grad_fn: Callable[[np.ndarray], np.ndarray]


class Tensor:
    """Small reverse-mode autodiff tensor.

    The goal is clarity, not framework completeness: every operation returns a
    new Tensor with local vector-Jacobian product closures. `backward` performs
    a topological traversal and accumulates gradients.
    """

    def __init__(
        self,
        data: ArrayLike,
        *,
        requires_grad: bool = False,
        depends_on: Iterable[Dependency] = (),
        name: str | None = None,
    ) -> None:
        self.data = _array(data)
        self.requires_grad = requires_grad
        self.depends_on = list(depends_on)
        self.name = name
        self.grad: np.ndarray | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    def zero_grad(self) -> None:
        self.grad = None

    def backward(self, grad: ArrayLike | None = None) -> None:
        if grad is None:
            if self.data.size != 1:
                raise ValueError("grad must be provided for non-scalar outputs")
            grad_arr = np.ones_like(self.data)
        else:
            grad_arr = _array(grad)

        topo: list[Tensor] = []
        visited: set[int] = set()

        def build(node: Tensor) -> None:
            if id(node) in visited:
                return
            visited.add(id(node))
            for dep in node.depends_on:
                build(dep.tensor)
            topo.append(node)

        build(self)
        self.grad = grad_arr
        for node in reversed(topo):
            if node.grad is None:
                continue
            for dep in node.depends_on:
                dep_grad = dep.grad_fn(node.grad)
                dep.tensor.grad = dep_grad if dep.tensor.grad is None else dep.tensor.grad + dep_grad

    def __add__(self, other: ArrayLike | "Tensor") -> "Tensor":
        other = ensure_tensor(other)
        out = self.data + other.data
        deps = []
        if self.requires_grad:
            deps.append(Dependency(self, lambda g: _unbroadcast(g, self.shape)))
        if other.requires_grad:
            deps.append(Dependency(other, lambda g: _unbroadcast(g, other.shape)))
        return Tensor(out, requires_grad=bool(deps), depends_on=deps)

    def __radd__(self, other: ArrayLike | "Tensor") -> "Tensor":
        return self + other

    def __sub__(self, other: ArrayLike | "Tensor") -> "Tensor":
        return self + (-ensure_tensor(other))

    def __rsub__(self, other: ArrayLike | "Tensor") -> "Tensor":
        return ensure_tensor(other) + (-self)

    def __neg__(self) -> "Tensor":
        deps = [Dependency(self, lambda g: -g)] if self.requires_grad else []
        return Tensor(-self.data, requires_grad=self.requires_grad, depends_on=deps)

    def __mul__(self, other: ArrayLike | "Tensor") -> "Tensor":
        other = ensure_tensor(other)
        out = self.data * other.data
        deps = []
        if self.requires_grad:
            deps.append(Dependency(self, lambda g: _unbroadcast(g * other.data, self.shape)))
        if other.requires_grad:
            deps.append(Dependency(other, lambda g: _unbroadcast(g * self.data, other.shape)))
        return Tensor(out, requires_grad=bool(deps), depends_on=deps)

    def __rmul__(self, other: ArrayLike | "Tensor") -> "Tensor":
        return self * other

    def __truediv__(self, other: ArrayLike | "Tensor") -> "Tensor":
        other = ensure_tensor(other)
        return self * other.pow(-1.0)

    def __matmul__(self, other: "Tensor") -> "Tensor":
        other = ensure_tensor(other)
        out = self.data @ other.data
        deps = []
        if self.requires_grad:
            deps.append(Dependency(self, lambda g: g @ other.data.T))
        if other.requires_grad:
            deps.append(Dependency(other, lambda g: self.data.T @ g))
        return Tensor(out, requires_grad=bool(deps), depends_on=deps)

    def pow(self, exponent: float) -> "Tensor":
        out = self.data**exponent
        deps = []
        if self.requires_grad:
            deps.append(Dependency(self, lambda g: g * exponent * (self.data ** (exponent - 1.0))))
        return Tensor(out, requires_grad=self.requires_grad, depends_on=deps)

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> "Tensor":
        out = self.data.sum(axis=axis, keepdims=keepdims)
        deps = []
        if self.requires_grad:
            def grad_fn(g: np.ndarray) -> np.ndarray:
                if axis is not None and not keepdims:
                    axes = (axis,) if isinstance(axis, int) else axis
                    for ax in sorted([a if a >= 0 else a + self.data.ndim for a in axes]):
                        g = np.expand_dims(g, ax)
                return np.ones_like(self.data) * g
            deps.append(Dependency(self, grad_fn))
        return Tensor(out, requires_grad=self.requires_grad, depends_on=deps)

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> "Tensor":
        if axis is None:
            denom = self.data.size
        else:
            axes = (axis,) if isinstance(axis, int) else axis
            denom = int(np.prod([self.data.shape[a] for a in axes]))
        return self.sum(axis=axis, keepdims=keepdims) / float(denom)

    def relu(self) -> "Tensor":
        out = np.maximum(self.data, 0.0)
        deps = [Dependency(self, lambda g: g * (self.data > 0.0))] if self.requires_grad else []
        return Tensor(out, requires_grad=self.requires_grad, depends_on=deps)

    def exp(self) -> "Tensor":
        out = np.exp(self.data)
        deps = [Dependency(self, lambda g: g * out)] if self.requires_grad else []
        return Tensor(out, requires_grad=self.requires_grad, depends_on=deps)

    def sigmoid(self) -> "Tensor":
        out = 1.0 / (1.0 + np.exp(-self.data))
        deps = [Dependency(self, lambda g: g * out * (1.0 - out))] if self.requires_grad else []
        return Tensor(out, requires_grad=self.requires_grad, depends_on=deps)

    def gelu(self) -> "Tensor":
        # Tanh approximation used by many transformer implementations.
        c = np.float32(np.sqrt(2.0 / np.pi))
        inner = c * (self + np.float32(0.044715) * self.pow(3.0))
        return np.float32(0.5) * self * (np.float32(1.0) + inner.tanh())

    def tanh(self) -> "Tensor":
        out = np.tanh(self.data)
        deps = [Dependency(self, lambda g: g * (1.0 - out * out))] if self.requires_grad else []
        return Tensor(out, requires_grad=self.requires_grad, depends_on=deps)

    def rmsnorm(self, weight: "Tensor", eps: float = 1e-6) -> "Tensor":
        variance = (self * self).mean(axis=-1, keepdims=True)
        return self * (variance + eps).pow(-0.5) * weight

    def swiglu(self, gate: "Tensor") -> "Tensor":
        return self * (gate * gate.sigmoid())

    def __repr__(self) -> str:
        name = f", name={self.name!r}" if self.name else ""
        return f"Tensor(shape={self.shape}, requires_grad={self.requires_grad}{name})"


def ensure_tensor(value: ArrayLike | Tensor) -> Tensor:
    return value if isinstance(value, Tensor) else Tensor(value)


def tensor(data: ArrayLike, *, requires_grad: bool = False, name: str | None = None) -> Tensor:
    return Tensor(data, requires_grad=requires_grad, name=name)
