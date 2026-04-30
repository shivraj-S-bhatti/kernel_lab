from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .autodiff import tensor
from .backends import benchmark, dump_jax_compiler_ir, execute_numpy, jax_rmsnorm_swiglu, require_jax
from .pallas_kernels import estimate_rmsnorm_swiglu_traffic, fused_rmsnorm_swiglu_pallas, pallas_status
from .tracing import trace
from .workloads import mlp_block, numpy_rmsnorm_swiglu, random_inputs, rmsnorm_swiglu


def cmd_autodiff(_: argparse.Namespace) -> None:
    x = tensor([[1.0, -2.0], [3.0, 4.0]], requires_grad=True, name="x")
    w = tensor([[0.5], [-1.0]], requires_grad=True, name="w")
    y = ((x @ w).relu()).sum()
    y.backward()
    print("y =", y.data)
    print("dx =\n", x.grad)
    print("dw =\n", w.grad)


def traced_graph():
    return trace(rmsnorm_swiglu, (128, 512), (512,), (512, 1024), (512, 1024))


def cmd_trace(_: argparse.Namespace) -> None:
    print(traced_graph().pretty())


def cmd_compare_jaxpr(_: argparse.Namespace) -> None:
    jax, jnp = require_jax()
    x, rms_weight, w_gate, w_up = [jnp.asarray(a) for a in random_inputs()]
    print("KernelLab IR")
    print(traced_graph().pretty())
    print("\nJAXPR")
    print(jax.make_jaxpr(jax_rmsnorm_swiglu())(x, rms_weight, w_gate, w_up))


def cmd_bench(args: argparse.Namespace) -> None:
    x, rms_weight, w_gate, w_up = random_inputs(args.batch, args.hidden, args.intermediate)

    if args.backend == "numpy":
        result = benchmark(lambda *a: numpy_rmsnorm_swiglu(*a), x, rms_weight, w_gate, w_up, backend="numpy", runs=args.runs)
    elif args.backend == "trace-numpy":
        graph = traced_graph()
        result = benchmark(lambda *a: execute_numpy(graph, *a)[0], x, rms_weight, w_gate, w_up, backend="trace-numpy", runs=args.runs)
    elif args.backend in {"jax", "jax-jit"}:
        jax, jnp = require_jax()
        fn = jax_rmsnorm_swiglu()
        jargs = [jnp.asarray(a) for a in (x, rms_weight, w_gate, w_up)]
        if args.backend == "jax-jit":
            fn = jax.jit(fn)
        result = benchmark(fn, *jargs, backend=args.backend, runs=args.runs)
        if args.dump_hlo:
            out = dump_jax_compiler_ir(jax_rmsnorm_swiglu(), *jargs)
            Path("hlo-rmsnorm-swiglu.txt").write_text(out)
            result.extra["hlo"] = "hlo-rmsnorm-swiglu.txt"
    else:
        raise ValueError(f"unknown backend {args.backend}")

    print(json.dumps(result.__dict__, indent=2))


def cmd_bench_pallas(args: argparse.Namespace) -> None:
    jax, jnp = require_jax()
    x, rms_weight, w_gate, w_up = [jnp.asarray(a) for a in random_inputs(args.batch, args.hidden, args.intermediate)]
    baseline = jax.jit(jax_rmsnorm_swiglu())
    fused = jax.jit(fused_rmsnorm_swiglu_pallas())

    y0 = baseline(x, rms_weight, w_gate, w_up)
    y1 = fused(x, rms_weight, w_gate, w_up)
    max_err = float(jnp.max(jnp.abs(y0 - y1)))

    result = benchmark(fused, x, rms_weight, w_gate, w_up, backend="pallas-or-fallback", runs=args.runs)
    traffic = estimate_rmsnorm_swiglu_traffic(args.batch, args.hidden, args.intermediate)
    result.extra.update({
        "max_abs_error_vs_jax": max_err,
        "traffic_bytes_estimate": traffic.total_bytes,
        "pallas_status": pallas_status(),
    })
    print(json.dumps(result.__dict__, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="JAX KernelLab")
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("autodiff")
    p.set_defaults(func=cmd_autodiff)

    p = sub.add_parser("trace")
    p.set_defaults(func=cmd_trace)

    p = sub.add_parser("compare-jaxpr")
    p.set_defaults(func=cmd_compare_jaxpr)

    p = sub.add_parser("bench")
    p.add_argument("--backend", choices=["numpy", "trace-numpy", "jax", "jax-jit"], default="numpy")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--intermediate", type=int, default=1024)
    p.add_argument("--runs", type=int, default=30)
    p.add_argument("--dump-hlo", action="store_true")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("bench-pallas")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--hidden", type=int, default=512)
    p.add_argument("--intermediate", type=int, default=1024)
    p.add_argument("--runs", type=int, default=30)
    p.set_defaults(func=cmd_bench_pallas)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
