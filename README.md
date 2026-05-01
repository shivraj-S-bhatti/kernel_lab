# JAX KernelLab

Autodiff, JAXPR-style tracing, XLA inspection, and Pallas kernel experiments.

## Thesis

This project is built to show the path below the normal model API:

```text
reverse-mode autodiff -> tracing -> JAXPR-style IR -> backend lowering -> JAX/XLA inspection -> Pallas kernel benchmarking
```

The CPU path runs with only NumPy. The JAX and Pallas paths activate when JAX is installed, and the Pallas path is intended for NVIDIA GPU environments.


- **Autograd:** reverse-mode autodiff implemented from scratch in `kernellab.autodiff`.
- **Tracing:** Python functions can be traced into a JAXPR-style IR in `kernellab.tracing`.
- **Code generation / DSL compiler thinking:** the IR lowers to NumPy and JAX-style executable backends.
- **JAX internals:** examples compare KernelLab IR against `jax.make_jaxpr`.
- **XLA/HLO:** the CLI can dump compiler IR through JAX's lowering APIs.
- **GPU performance:** `kernellab.pallas_kernels` contains a fused RMSNorm + SwiGLU kernel interface and benchmark harness.

The Pallas design follows the current JAX docs: Pallas is an experimental JAX extension for writing custom GPU/TPU kernels with lower-level control while preserving JAX tracing and NumPy-like ergonomics. See the official docs:

- https://docs.jax.dev/en/latest/pallas/index.html
- https://docs.jax.dev/en/latest/pallas/quickstart.html
- https://docs.jax.dev/en/latest/jaxpr.html
- https://docs.jax.dev/en/latest/aot.html

## Quickstart

From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

With JAX installed:

```bash
pip install -e ".[jax,dev]"
./kernellab trace
./kernellab compare-jaxpr
./kernellab bench --backend numpy
./kernellab bench --backend jax
./kernellab bench --backend jax-jit --dump-hlo
./kernellab bench-pallas
```

## What Works Now

- Reverse-mode autodiff for add, subtract, multiply, divide, matmul, relu, exp, sum, mean, sigmoid, gelu, rmsnorm, and swiglu.
- A compact IR with variables, operations, shapes, dtypes, and pretty printing.
- A tracer that records selected tensor computations without eager execution.
- NumPy backend execution for traced graphs.
- Optional JAX backend, `jax.jit` timing, `jax.make_jaxpr` comparison, and HLO/stablehlo dumping.
- A Pallas module with a GPU-ready `pallas_call` SwiGLU epilogue, a fused RMSNorm + SwiGLU benchmark API, correctness fallback, memory traffic estimate, and a clear next milestone for row-blocked full fusion on NVIDIA hardware.

## Educational Walkthrough

For a polished study artifact with diagrams, code snippets, interview drills,
and web-sourced references, see
[`docs/kernel-lab-study-guide.pdf`](docs/kernel-lab-study-guide.pdf). The
editable LaTeX source is
[`docs/kernel-lab-study-guide.tex`](docs/kernel-lab-study-guide.tex).

### 1. Autodiff mental model

Reverse-mode autodiff is a graph problem. The forward pass builds values and local vector-Jacobian product rules. The backward pass walks the graph in reverse topological order and accumulates gradients into leaves.

In this project:

- `Tensor` stores `data`, `grad`, and a list of dependency edges.
- Each edge stores a `grad_fn`, the local rule for sending output gradient back to one input.
- Broadcasting is handled explicitly with `_unbroadcast`, because real frameworks also need shape-aware transpose rules.
- Matmul gradients are implemented as `dA = dY @ B.T` and `dB = A.T @ dY`.

Interviewer mental model:

> Autodiff is not symbolic differentiation and not numerical finite differences. It is program transformation over primitive operations with local derivative rules.

### 2. Tracing mental model

Tracing means running a Python function once with special placeholder values. Instead of eagerly computing arrays, the placeholders record primitive operations into an IR.

In this project:

- `Tracer` overloads Python operators like `+`, `*`, and `@`.
- `trace(fn, shapes...)` returns a `Graph` containing typed variables and operations.
- The printed IR is intentionally JAXPR-like: inputs, primitive equations, and returns.

Example:

```text
%v4 = rmsnorm(%v0, %v1) {eps=1e-06} -> (128, 512)
%v5 = matmul(%v4, %v2) -> (128, 1024)
%v6 = matmul(%v4, %v3) -> (128, 1024)
%v7 = swiglu(%v6, %v5) -> (128, 1024)
```

Interviewer mental model:

> Python control flow runs during tracing unless represented with traceable primitives. The compiler sees the traced IR, not arbitrary Python execution.

### 3. Lowering mental model

An IR is only useful if it has interpreters or lowerings. This project starts with a NumPy interpreter, then compares equivalent workloads with JAX eager and `jax.jit`.

Important distinction:

- NumPy backend proves the IR semantics.
- JAX eager proves the workload is expressible in JAX.
- `jax.jit` stages the computation for XLA compilation.
- HLO/StableHLO inspection shows what the compiler actually receives and fuses.

Interviewer mental model:

> The frontend program, traced IR, optimized compiler IR, and GPU kernel schedule are different layers. Performance bugs often come from misunderstanding which layer made which decision.

### 4. GPU performance mental model

Transformer blocks often become memory-traffic bound. RMSNorm and SwiGLU are mostly elementwise/reduction work around large matrix multiplications. A custom kernel is interesting only if it reduces memory movement, improves locality, or avoids launch/intermediate overhead enough to beat what XLA already fuses.

This project estimates traffic for the unfused path and records:

- compile time,
- steady-state p50 and p95 latency,
- numerical error,
- HLO text,
- estimated bytes moved.

Interviewer mental model:

> Kernel fusion is a memory-traffic hypothesis. You still have to measure it, inspect compiler IR, and compare against the compiler's automatic fusion.

## Design Decisions

- **Small primitives instead of a giant framework:** easier to explain in interviews and easier to test.
- **NumPy required, JAX optional:** the core project runs anywhere, while JAX/Pallas paths work in richer environments.
- **Explicit IR instead of hidden closures:** makes tracing and lowering visible.
- **RMSNorm + SwiGLU target:** transformer-relevant, memory-aware, and more approachable than FlashAttention.
- **No fake speedup claims:** the README and resume bullets describe the harness until real NVIDIA GPU measurements exist.
- **Pallas epilogue first:** the implemented `pallas_call` covers a focused SwiGLU fusion step; full row-blocked RMSNorm/projection fusion is the next GPU milestone.

## Interview Questions This Project Prepares You For

### Autodiff

- What is reverse-mode autodiff, and why is it efficient for scalar losses with many parameters?
- How do you derive the gradient rule for matmul?
- Why does broadcasting require special handling in backward passes?
- What is a topological backward pass?

### Tracing and IR

- What is the difference between executing Python and tracing Python?
- What does JAXPR represent?
- Why do some Python constructs fail under JIT/tracing?
- What information must an IR carry for compiler lowering?

### XLA and HLO

- What changes when you wrap a function in `jax.jit`?
- Why should you separate compile time from steady-state runtime?
- What can HLO inspection tell you about fusion?
- Why might XLA already optimize away an intermediate you planned to fuse manually?

### GPU performance

- When is a kernel memory-bandwidth bound vs compute-bound?
- What does kernel fusion save?
- How do p50 and p95 latency differ in benchmarking?
- How would you estimate achieved bandwidth?
- Why can a custom kernel be slower than compiler-generated code?

### Pallas

- What problem does Pallas solve?
- What is a `pallas_call`?
- How do grid/block ideas relate to GPU parallelism?
- Why should different programs usually write to disjoint output locations?

## Interview Story

> I built JAX KernelLab to understand JAX below the user API layer. It starts with reverse-mode autodiff from scratch, then adds tracing into a JAXPR-style IR, backend lowering, comparison with real `jax.make_jaxpr`, XLA/HLO inspection, and a fused RMSNorm/SwiGLU Pallas experiment. The goal is to reason about when XLA fusion is enough and when explicit kernel-level control may reduce memory traffic.

## Resume Bullet

```latex
\resumeProjectHeading
  {\textbf{JAX KernelLab: Autodiff, JAXPR, and Pallas Kernel Optimization} $|$ \emph{JAX, Pallas, XLA, Python}}
  {}
\resumeItemListStart
  \resumeItem{Built a miniature autodiff and tracing system from scratch, implementing reverse-mode differentiation, a JAXPR-style intermediate representation, and backend lowering to NumPy, JAX, and \texttt{jax.jit}/XLA.}
  \resumeItem{Implemented a correctness and benchmarking harness for fused RMSNorm/SwiGLU in JAX and Pallas, comparing HLO, compile time, latency, memory traffic, and numerical error against standard JAX/XLA baselines.}
\resumeItemListEnd
```

Do not claim speedup until measured on NVIDIA hardware.
