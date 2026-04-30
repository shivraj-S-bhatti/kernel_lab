import numpy as np

from kernellab.autodiff import tensor


def test_matmul_relu_backward():
    x = tensor([[1.0, -2.0], [3.0, 4.0]], requires_grad=True)
    w = tensor([[0.5], [-1.0]], requires_grad=True)
    y = ((x @ w).relu()).sum()
    y.backward()

    np.testing.assert_allclose(y.data, np.array(2.5, dtype=np.float32))
    np.testing.assert_allclose(x.grad, np.array([[0.5, -1.0], [0.0, 0.0]], dtype=np.float32))
    np.testing.assert_allclose(w.grad, np.array([[1.0], [-2.0]], dtype=np.float32))


def test_broadcast_backward():
    x = tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    b = tensor([10.0, 20.0], requires_grad=True)
    y = ((x + b) * 2.0).sum()
    y.backward()

    np.testing.assert_allclose(x.grad, np.full((2, 2), 2.0, dtype=np.float32))
    np.testing.assert_allclose(b.grad, np.array([4.0, 4.0], dtype=np.float32))
