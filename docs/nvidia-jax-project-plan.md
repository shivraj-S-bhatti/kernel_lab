# NVIDIA JAX Project Plan

## Phase 1: Autodiff Core

- Implement reverse-mode autodiff from scratch.
- Cover scalar and tensor broadcasting, matmul, reductions, GELU, RMSNorm, and SwiGLU.
- Verify gradients against finite differences on small cases.

## Phase 2: Tracing And IR

- Trace Python tensor programs into a compact JAXPR-style IR.
- Add shape and dtype metadata.
- Compare the IR side by side with `jax.make_jaxpr`.

## Phase 3: Lowering And XLA Inspection

- Execute the traced IR with a NumPy interpreter.
- Run equivalent JAX and `jax.jit` baselines.
- Capture compile time, steady-state latency, p50/p95, and HLO/StableHLO text.

## Phase 4: Pallas Kernel Optimization

Target workload: fused RMSNorm + SwiGLU.

Why this is a good scope:

- It is transformer-relevant.
- It exposes memory traffic and fusion tradeoffs.
- It is easier to validate than attention.
- It creates a clean discussion of when XLA fusion is sufficient and when explicit kernel control may help.

GPU benchmark checklist:

- Correctness vs standard JAX baseline.
- FP32, BF16, and FP16 numerical error.
- Compile time vs steady-state time.
- p50 and p95 latency.
- Estimated bytes moved and achieved bandwidth.
- HLO inspection for fusion decisions.
- Optional Nsight Systems / Nsight Compute captures.

Current implementation status:

- CPU-runnable correctness and benchmark harness exists.
- Pallas `pallas_call` epilogue exists for SwiGLU after the two projections.
- Full row-blocked RMSNorm/projection epilogue fusion is intentionally listed as the GPU milestone because it should be validated on real NVIDIA hardware before claiming performance wins.

## Resume Guardrail

Do not claim speedup until benchmarked on actual NVIDIA hardware. Before measurement, say:

> Built a correctness and benchmarking harness for fused RMSNorm/SwiGLU in JAX and Pallas, comparing HLO, compile time, latency, memory traffic, and numerical error against standard JAX/XLA baselines.
