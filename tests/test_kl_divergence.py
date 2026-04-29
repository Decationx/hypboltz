"""
test_kl_divergence.py — Boltzmann 分布族精确 KL 散度测试

验证定理 H30.5 的精确 KL 散度公式:
    KL(p_{tau1} || p_{tau2}) = log(Z(tau2)/Z(tau1)) + (tau1/tau2 - 1) * J2(beta1, d) / I(beta1, d)

与论文补充 H.30.6 中的数值验证表对照。
"""

import math
import pytest
import torch
import numpy as np
from scipy import integrate
from scipy.special import gamma as gamma_func, erf as scipy_erf

from hypboltz import boltzmann_kl_divergence, partition_function, log_partition_function, conformal_factor


def _numerical_kl(K, tau1, tau2, d):
    """
    数值积分计算 KL(p_{tau1} || p_{tau2})

    p_tau(r) = (1/Z(tau)) * omega_{d-1} * (sinh(sqrt(|K|)*r)/(sqrt(|K|)*r))^{d-1}
               * r^{d-1} * exp(-r^2/tau)
    """
    absK = abs(K)
    sqK = math.sqrt(absK)
    omega = 2.0 * math.pi ** (d / 2.0) / math.gamma(d / 2.0)

    Z1 = partition_function(K, tau1, d)
    Z2 = partition_function(K, tau2, d)

    def integrand(r):
        if r < 1e-15:
            return 0.0
        vol = omega * (math.sinh(sqK * r) / (sqK * r)) ** (d - 1) * r ** (d - 1)
        p1 = vol * math.exp(-r ** 2 / tau1) / Z1
        p2 = vol * math.exp(-r ** 2 / tau2) / Z2
        if p1 < 1e-300:
            return 0.0
        return p1 * math.log(p1 / p2)

    result, _ = integrate.quad(integrand, 0, 50.0, limit=200)
    return result


class TestBoltzmannKLBasic:
    """KL 散度基本测试"""

    def test_kl_positive(self):
        """KL 散度应非负"""
        kl = boltzmann_kl_divergence(-1.0, 1.0, 2.0, 5)
        assert kl >= 0, f"KL 散度应为非负，实际为 {kl}"

    def test_kl_zero_when_same_tau(self):
        """相同温度时 KL 应为 0"""
        kl = boltzmann_kl_divergence(-1.0, 1.0, 1.0, 5)
        assert abs(kl) < 1e-10, f"相同温度时 KL 应为 0，实际为 {kl}"

    def test_kl_asymmetric(self):
        """KL 散度应不对称: KL(p1||p2) != KL(p2||p1)"""
        kl12 = boltzmann_kl_divergence(-1.0, 1.0, 2.0, 5)
        kl21 = boltzmann_kl_divergence(-1.0, 2.0, 1.0, 5)
        assert abs(kl12 - kl21) > 1e-6, "KL 散度应不对称"

    def test_kl_scalar_output(self):
        """标量输入应返回 float"""
        kl = boltzmann_kl_divergence(-1.0, 1.0, 2.0, 5)
        assert isinstance(kl, float)

    def test_kl_tensor_output(self):
        """tensor 输入应返回 tensor"""
        tau1 = torch.tensor([0.5, 1.0, 2.0])
        tau2 = torch.tensor([1.0, 2.0, 4.0])
        kl = boltzmann_kl_divergence(-1.0, tau1, tau2, 5)
        assert isinstance(kl, torch.Tensor)
        assert kl.shape == (3,)
        assert torch.all(kl >= -1e-10)


class TestBoltzmannKLPaperValues:
    """与论文补充 H.30.6 数值验证表对照"""

    def test_d3_tau1_1_tau2_2(self):
        """d=3, tau1=1.0, tau2=2.0, 论文值: 0.6188469244"""
        kl = boltzmann_kl_divergence(-1.0, 1.0, 2.0, 3)
        expected = 0.6188469244
        rel_error = abs(kl - expected) / max(abs(expected), 1e-15)
        assert rel_error < 1e-6, f"KL={kl}, expected={expected}, rel_error={rel_error}"

    def test_d5_tau1_1_tau2_2(self):
        """d=5, tau1=1.0, tau2=2.0, 论文值: 2.0226991764"""
        kl = boltzmann_kl_divergence(-1.0, 1.0, 2.0, 5)
        expected = 2.0226991764
        rel_error = abs(kl - expected) / max(abs(expected), 1e-15)
        assert rel_error < 1e-6, f"KL={kl}, expected={expected}, rel_error={rel_error}"

    def test_d10_tau1_1_tau2_2(self):
        """d=10, tau1=1.0, tau2=2.0, 论文值: 10.21265482"""
        kl = boltzmann_kl_divergence(-1.0, 1.0, 2.0, 10)
        expected = 10.21265482
        rel_error = abs(kl - expected) / max(abs(expected), 1e-15)
        assert rel_error < 1e-5, f"KL={kl}, expected={expected}, rel_error={rel_error}"

    def test_d10_tau1_05_tau2_1(self):
        """d=10, tau1=0.5, tau2=1.0, 论文值: 5.020698646"""
        kl = boltzmann_kl_divergence(-1.0, 0.5, 1.0, 10)
        expected = 5.020698646
        rel_error = abs(kl - expected) / max(abs(expected), 1e-15)
        assert rel_error < 1e-5, f"KL={kl}, expected={expected}, rel_error={rel_error}"


class TestBoltzmannKLNumericalIntegration:
    """与 scipy 数值积分对比验证"""

    def test_kl_vs_numerical_d3(self):
        """d=3, 与数值积分对比"""
        kl_closed = boltzmann_kl_divergence(-1.0, 1.0, 2.0, 3)
        kl_num = _numerical_kl(-1.0, 1.0, 2.0, 3)
        rel_error = abs(kl_closed - kl_num) / max(abs(kl_num), 1e-15)
        assert rel_error < 1e-6, f"closed={kl_closed}, numerical={kl_num}, rel_error={rel_error}"

    def test_kl_vs_numerical_d5(self):
        """d=5, 与数值积分对比"""
        kl_closed = boltzmann_kl_divergence(-1.0, 1.0, 2.0, 5)
        kl_num = _numerical_kl(-1.0, 1.0, 2.0, 5)
        rel_error = abs(kl_closed - kl_num) / max(abs(kl_num), 1e-15)
        assert rel_error < 1e-6, f"closed={kl_closed}, numerical={kl_num}, rel_error={rel_error}"

    def test_kl_vs_numerical_d10(self):
        """d=10, 与数值积分对比"""
        kl_closed = boltzmann_kl_divergence(-1.0, 0.5, 1.0, 10)
        kl_num = _numerical_kl(-1.0, 0.5, 1.0, 10)
        rel_error = abs(kl_closed - kl_num) / max(abs(kl_num), 1e-15)
        assert rel_error < 1e-5, f"closed={kl_closed}, numerical={kl_num}, rel_error={rel_error}"


class TestBoltzmannKLProperties:
    """KL 散度的数学性质验证"""

    def test_kl_monotonic_in_tau_gap(self):
        """温度差距越大，KL 越大"""
        kl_close = boltzmann_kl_divergence(-1.0, 1.0, 1.5, 5)
        kl_far = boltzmann_kl_divergence(-1.0, 1.0, 3.0, 5)
        assert kl_far > kl_close, "温度差距越大，KL 应越大"

    def test_kl_monotonic_in_dimension(self):
        """维度越高，KL 越大"""
        kl_d3 = boltzmann_kl_divergence(-1.0, 1.0, 2.0, 3)
        kl_d5 = boltzmann_kl_divergence(-1.0, 1.0, 2.0, 5)
        kl_d10 = boltzmann_kl_divergence(-1.0, 1.0, 2.0, 10)
        assert kl_d10 > kl_d5 > kl_d3, "维度越高，KL 应越大"

    def test_kl_differentiable(self):
        """KL 散度对 tau 应可微分"""
        tau1 = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
        tau2 = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
        kl = boltzmann_kl_divergence(-1.0, tau1, tau2, 5)
        kl.backward()
        assert tau1.grad is not None, "梯度应能回传到 tau1"
        assert tau2.grad is not None, "梯度应能回传到 tau2"

    def test_kl_batch_consistency(self):
        """批量计算与逐个计算一致"""
        tau1_list = [0.5, 1.0, 2.0]
        tau2_list = [1.0, 2.0, 4.0]

        kl_batch = boltzmann_kl_divergence(
            -1.0,
            torch.tensor(tau1_list),
            torch.tensor(tau2_list),
            5,
        )

        for i in range(len(tau1_list)):
            kl_single = boltzmann_kl_divergence(-1.0, tau1_list[i], tau2_list[i], 5)
            assert abs(kl_batch[i].item() - kl_single) < 1e-8
