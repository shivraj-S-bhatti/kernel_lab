from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Var:
    name: str
    shape: tuple[int, ...]
    dtype: str = "float32"

    def __str__(self) -> str:
        shape = ", ".join(str(x) for x in self.shape)
        return f"%{self.name}: tensor[{shape}] {self.dtype}"


@dataclass(frozen=True)
class Op:
    out: Var
    primitive: str
    inputs: tuple[Var | float | int, ...]
    attrs: dict[str, Any] = field(default_factory=dict)

    def format(self) -> str:
        args = ", ".join(f"%{x.name}" if isinstance(x, Var) else repr(x) for x in self.inputs)
        attrs = ""
        if self.attrs:
            attrs = " {" + ", ".join(f"{k}={v!r}" for k, v in self.attrs.items()) + "}"
        return f"%{self.out.name} = {self.primitive}({args}){attrs} -> {self.out.shape}"


@dataclass
class Graph:
    inputs: list[Var]
    ops: list[Op]
    outputs: list[Var]

    def pretty(self) -> str:
        lines = ["graph("]
        for var in self.inputs:
            lines.append(f"  input {var}")
        lines.append(") {")
        for op in self.ops:
            lines.append(f"  {op.format()}")
        returns = ", ".join(f"%{v.name}" for v in self.outputs)
        lines.append(f"  return {returns}")
        lines.append("}")
        return "\n".join(lines)
