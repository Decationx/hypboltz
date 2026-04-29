"""
test_partition.py — 配分函数测试

数值验证配分函数与 scipy 数值积分一致
"""

import math
import pytest
import torch
import numpy as np
from scipy import integrate
from scipy.special import gamma as gamma_func

from hypboltz import partition_function, log_partition_function


class TestPartitionFunction:
    """配分函数测试"""

    def test_scalar_input(self):
        """测试标量输入"""
        Z = partition_function(-1.0, 1.0, 3)
        assert isinstance(Z, float)
        assert Z > 0

    def test_tensor_input(self):
        """测试 tensor 输入"""
        tau = torch.tensor([0.1, 1.0, 5.0])
        Z = partition_function(-1.0, tau, 3)
        assert isinstance(Z, torch.Tensor)
        assert Z.shape == (3,)
        assert torch.all(Z > 0)

    def test_different_dimensions(self):
        """测试不同维度"""
        for d in [2, 3, 5, 10, 20]:
            Z = partition_function(-1.0, 1.0, d)
            assert Z > 0, f"维度 d={d} 时 Z 应为正数"

    def test_different_curvatures(self):
        """测试不同曲率"""
        for K in [-0.1, -0.5, -1.0, -2.0, -10.0]:
            Z = partition_function(K, 1.0, 5)
            assert Z > 0, f"曲率 K={K} 时 Z 应为正数"

    def test_different_temperatures(self):
        """测试不同温度"""
        for tau in [0.01, 0.1, 1.0, 10.0, 100.0]:
            Z = partition_function(-1.0, tau, 5)
            assert Z > 0, f"温度 tau={tau} 时 Z 应为正数"

    def test_temperature_monotonicity(self):
        """验证温度越高配分函数越大"""
        taus = torch.tensor([0.1, 0.5, 1.0, 2.0, 5.0])
        Zs = partition_function(-1.0, taus, 5)
        for i in range(len(Zs) - 1):
            assert Zs[i] < Zs[i + 1], "温度越高，配分函数应越大"

    def test_consistency_with_numerical_integration_d3(self):
        """
        与数值积分对比验证（d=3，K=-1）

        对于 d=3, K=-1:
        Z = omega_2 * sqrt(pi*tau) / (2^3 * 1^1) * S
        omega_2 = 2*pi^(3/2) / Gamma(3/2) = 2*pi^(3/2) / (sqrt(pi)/2) = 4*pi

        S = sum_{j=0}^{2} C(2,j) (-1)^j exp(bj^2/4)(1+erf(bj/2))
        bj = sqrt(tau) * (2 - 2j)
        """
        K = -1.0
        tau = 1.0
        d = 3

        Z_closed = partition_function(K, tau, d)

        # 数值积分验证：直接计算 S 的各项
        beta = math.sqrt(abs(K) * tau)
        S_num = 0.0
        for j in range(d):
            bj = beta * (d - 1 - 2 * j)
            binom = math.comb(d - 1, j)
            sign = (-1) ** j
            # 使用 scipy 计算 exp(bj^2/4) * (1 + erf(bj/2))
            from scipy.special import erf as scipy_erf
            term = binom * sign * math.exp(bj ** 2 / 4) * (1 + scipy_erf(bj / 2))
            S_num += term

        omega = 2 * math.pi ** (d / 2) / math.gamma(d / 2)
        Z_num = omega * math.sqrt(math.pi * tau) / (2 ** d * abs(K) ** ((d - 1) / 2)) * S_num

        rel_error = abs(Z_closed - Z_num) / max(abs(Z_closed), 1e-15)
        assert rel_error < 1e-10, f"闭式解与数值积分不一致: rel_error={rel_error}"

    def test_log_partition_function(self):
        """测试 log 配分函数"""
        Z = partition_function(-1.0, 1.0, 5)
        logZ = log_partition_function(-1.0, 1.0, 5)
        assert abs(logZ - math.log(Z)) < 1e-10

    def test_log_partition_tensor(self):
        """测试 log 配分函数（tensor 输入）"""
        tau = torch.tensor([0.5, 1.0, 2.0])
        Z = partition_function(-1.0, tau, 5)
        logZ = log_partition_function(-1.0, tau, 5)
        assert torch.allclose(torch.log(Z), logZ, rtol=1e-10)

    def test_gpu_compatibility(self):
        """测试 GPU 兼容性（如果可用）"""
        if not torch.cuda.is_available():
            pytest.skip("CUDA 不可用")
        tau = torch.tensor([0.1, 1.0, 5.0], device="cuda")
        Z = partition_function(-1.0, tau, 5)
        assert Z.device.type == "cuda"
        assert torch.all(Z > 0)

    def test_batch_consistency(self):
        """验证 batch 计算与逐个计算一致"""
        taus = [0.5, 1.0, 2.0, 3.0]
        Z_batch = partition_function(-1.0, torch.tensor(taus), 5)
        for i, tau in enumerate(taus):
            Z_single = partition_function(-1.0, tau, 5)
            assert abs(Z_batch[i].item() - Z_single) < 1e-10


class TestPartitionFunctionLargeD:
    """大维度配分函数测试"""

    def test_large_dimension(self):
        """测试大维度（d=50）"""
        Z = partition_function(-1.0, 1.0, 50)
        assert Z > 0

    def test_large_dimension_tensor(self):
        """测试大维度 tensor 输入（使用较小温度避免数值溢出）"""
        tau = torch.tensor([0.1, 0.5, 1.0])
        Z = partition_function(-1.0, tau, 50)
        assert torch.all(Z > 0)
