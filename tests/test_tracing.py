import numpy as np

from kernellab.backends import execute_numpy
from kernellab.tracing import trace
from kernellab.workloads import mlp_block, numpy_gelu


def test_trace_pretty_contains_primitives():
    graph = trace(mlp_block, (4, 8), (8, 16), (16, 4))
    text = graph.pretty()
    assert "matmul" in text
    assert "gelu" in text
    assert "return" in text


def test_trace_numpy_execution_matches_manual_numpy():
    graph = trace(mlp_block, (2, 3), (3, 4), (4, 2))
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 3), dtype=np.float32)
    w1 = rng.standard_normal((3, 4), dtype=np.float32)
    w2 = rng.standard_normal((4, 2), dtype=np.float32)
    actual = execute_numpy(graph, x, w1, w2)[0]
    expected = numpy_gelu(x @ w1) @ w2
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
