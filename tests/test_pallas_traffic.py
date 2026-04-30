from kernellab.pallas_kernels import estimate_rmsnorm_swiglu_traffic


def test_traffic_estimate_is_positive():
    estimate = estimate_rmsnorm_swiglu_traffic(batch=2, hidden=4, intermediate=8)
    assert estimate.bytes_read > 0
    assert estimate.bytes_written > 0
    assert estimate.total_bytes == estimate.bytes_read + estimate.bytes_written
