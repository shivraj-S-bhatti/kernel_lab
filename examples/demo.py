from kernellab.autodiff import tensor
from kernellab.tracing import trace
from kernellab.workloads import mlp_block


def main() -> None:
    x = tensor([[1.0, -2.0]], requires_grad=True)
    w1 = tensor([[0.5, -1.0], [1.5, 2.0]], requires_grad=True)
    w2 = tensor([[1.0], [-0.25]], requires_grad=True)
    y = mlp_block(x, w1, w2).sum()
    y.backward()
    print("autodiff output:", y.data)
    print("x.grad:", x.grad)

    graph = trace(mlp_block, (4, 8), (8, 16), (16, 4))
    print(graph.pretty())


if __name__ == "__main__":
    main()
