"""
test_conformal.py — 共形因子测试

验证共形因子与数值积分一致，验证 Fisher 恒等式
"""

import math
import pytest
import torch
import numpy as np
from scipy.special import erf as scipy_erf

from hypboltz import conformal_factor, fisher_conformal_factor


class TestConformalFactor:
    """共形因子测试"""

    def test_scalar_input(self):
        """测试标量输入"""
        c = conformal_factor(-1.0, 1.0, 3)
        assert isinstance(c, float)
        assert c > 0

    def test_tensor_input(self):
        """测试 tensor 输入"""
        tau = torch.tensor([0.1, 1.0, 5.0])
        c = conformal_factor(-1.0, tau, 3)
        assert isinstance(c, torch.Tensor)
        assert c.shape == (3,)
        assert torch.all(c > 0)

    def test_different_dimensions(self):
        """测试不同维度"""
        for d in [2, 3, 5, 10, 20]:
            c = conformal_factor(-1.0, 1.0, d)
            assert c > 0, f"维度 d={d} 时共形因子应为正数"

    def test_consistency_with_manual_computation(self):
        """
        手动验证共形因子计算（d=3, K=-1, tau=1.0）
        """
        K = -1.0
        tau = 1.0
        d = 3
        absK = abs(K)

        beta = math.sqrt(absK * tau)

        I_val = 0.0
        J2_val = 0.0
        second_term = 0.0

        for j in range(d):
            bj = beta * (d - 1 - 2 * j)
            binom = math.comb(d - 1, j)
            sign = (-1) ** j
            erf_term = math.exp(bj ** 2 / 4.0) * (1 + scipy_erf(bj / 2.0))

            I_val += binom * sign * erf_term
            J2_val += binom * sign * (bj ** 2 / 4.0 + 0.5) * erf_term
            second_term += binom * sign * bj

        J2_val += second_term / (2.0 * math.sqrt(math.pi))

        c_manual = (4.0 / (d * tau)) * J2_val / I_val
        c_lib = conformal_factor(K, tau, d)

        rel_error = abs(c_manual - c_lib) / max(abs(c_manual), 1e-15)
        assert rel_error < 1e-10, f"共形因子计算不一致: rel_error={rel_error}"

    def test_batch_consistency(self):
        """验证 batch 计算与逐个计算一致"""
        taus = [0.5, 1.0, 2.0, 3.0]
        c_batch = conformal_factor(-1.0, torch.tensor(taus), 5)
        for i, tau in enumerate(taus):
            c_single = conformal_factor(-1.0, tau, 5)
            assert abs(c_batch[i].item() - c_single) < 1e-10


class TestFisherIdentity:
    """Fisher 恒等式测试"""

    def test_fisher_identity_holds(self):
        """
        验证 Fisher 恒等式：J2/I == tau * d(log Z) / d(tau)

        这是共形因子推导的核心恒等式。
        """
        K = -1.0
        tau = 1.0
        d = 5

        result = fisher_conformal_factor(K, tau, d)

        lhs = result["fisher_identity"]["J2_over_I"]
        rhs = result["fisher_identity"]["tau_dlogZ_dtau"]
        rel_error = result["fisher_identity"]["relative_error"]

        assert rel_error < 1e-4, (
            f"Fisher 恒等式不满足: J2/I={lhs}, tau*dlogZ/dtau={rhs}, "
            f"rel_error={rel_error}"
        )

    def test_fisher_identity_different_taus(self):
        """不同温度下的 Fisher 恒等式"""
        K = -1.0
        d = 5

        for tau in [0.1, 0.5, 1.0, 2.0, 5.0]:
            result = fisher_conformal_factor(K, tau, d)
            rel_error = result["fisher_identity"]["relative_error"]
            assert rel_error < 1e-3, (
                f"tau={tau} 时 Fisher 恒等式不满足: rel_error={rel_error}"
            )

    def test_fisher_identity_different_dimensions(self):
        """不同维度下的 Fisher 恒等式"""
        K = -1.0
        tau = 1.0

        for d in [2, 3, 5, 10]:
            result = fisher_conformal_factor(K, tau, d)
            rel_error = result["fisher_identity"]["relative_error"]
            assert rel_error < 1e-3, (
                f"d={d} 时 Fisher 恒等式不满足: rel_error={rel_error}"
            )

    def test_fisher_identity_tensor_input(self):
        """tensor 输入的 Fisher 恒等式"""
        K = -1.0
        d = 5
        tau = torch.tensor([0.5, 1.0, 2.0])

        result = fisher_conformal_factor(K, tau, d)

        rel_errors = result["fisher_identity"]["relative_error"]
        if isinstance(rel_errors, torch.Tensor):
            assert torch.all(rel_errors < 1e-3), (
                f"Fisher 恒等式不满足: rel_errors={rel_errors}"
            )
        else:
            assert rel_errors < 1e-3

    def test_fisher_result_structure(self):
        """验证返回结构"""
        result = fisher_conformal_factor(-1.0, 1.0, 5)

        assert "c" in result
        assert "I" in result
        assert "J2" in result
        assert "beta" in result
        assert "fisher_identity" in result
        assert "J2_over_I" in result["fisher_identity"]
        assert "tau_dlogZ_dtau" in result["fisher_identity"]
        assert "relative_error" in result["fisher_identity"]

    def test_fisher_identity_logspace_regression(self):
        """回归测试：logspace 路径应产生有限值且满足 Fisher 恒等式"""
        K = -1.0
        d = 50
        tau = 2.0

        result = fisher_conformal_factor(K, tau, d)
        fi = result["fisher_identity"]

        assert math.isfinite(fi["J2_over_I"]), f"logspace J2/I 应为有限值，得到 {fi['J2_over_I']}"
        assert fi["relative_error"] < 1e-3, (
            f"logspace Fisher 恒等式不满足: rel_error={fi['relative_error']}"
        )

        c = result["c"]
        assert math.isfinite(c), f"logspace c 应为有限值，得到 {c}"
        assert 0 < c < 1e6, f"c 值范围异常: {c}"
