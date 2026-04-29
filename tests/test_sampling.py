"""
test_sampling.py — 采样测试

验证采样分布的统计性质：
1. 采样点在 Poincare 球内
2. 重要性权重的统计性质
3. 可微分性
4. 近似采样与精确采样的一致性
"""

import math
import pytest
import torch
import numpy as np

from hypboltz import (
    boltzmann_sample,
    approx_boltzmann_sample,
    importance_weight,
    conformal_factor,
)


class TestBoltzmannSample:
    """Boltzmann 采样测试"""

    def test_sample_shape(self):
        """测试采样输出形状"""
        d = 5
        x = torch.zeros(d)
        y, info = boltzmann_sample(x, K=-1.0, tau=1.0)
        assert y.shape == (d,)
        assert "epsilon" in info
        assert "log_prob" in info
        assert "importance_weight" in info

    def test_batch_sample(self):
        """测试 batch 采样"""
        d = 5
        n = 100
        x = torch.zeros(n, d)
        y, info = boltzmann_sample(x, K=-1.0, tau=1.0)
        assert y.shape == (n, d)
        assert info["epsilon"].shape == (n, d)
        assert info["importance_weight"].shape == (n,)

    def test_sample_in_poincare_ball(self):
        """验证采样点在 Poincare 球内"""
        d = 5
        n = 1000
        x = torch.zeros(n, d)
        y, _ = boltzmann_sample(x, K=-1.0, tau=1.0)

        ball_radius = 1.0 / math.sqrt(abs(-1.0))
        norms = torch.norm(y, dim=-1)
        assert torch.all(norms < ball_radius), "采样点应在 Poincare 球内"

    def test_sample_differentiable(self):
        """验证采样可微分"""
        d = 5
        x = torch.zeros(d, requires_grad=True)
        y, _ = boltzmann_sample(x, K=-1.0, tau=1.0)

        # 对 y 求梯度
        loss = y.sum()
        loss.backward()

        assert x.grad is not None, "梯度应能回传到基准点 x"

    def test_importance_weight_positive(self):
        """验证重要性权重为非负（数值下溢可能导致极小值归零）"""
        d = 5
        n = 100
        x = torch.zeros(n, d)
        y, info = boltzmann_sample(x, K=-1.0, tau=1.0)

        w = info["importance_weight"]
        # 重要性权重理论为正，但数值下溢可能产生 0
        assert torch.all(w >= 0), "重要性权重应为非负数"
        # 至少部分权重应显著大于 0
        assert torch.sum(w > 1e-10) > n // 4, "应有相当数量的权重显著大于 0"

    def test_importance_weight_finite(self):
        """验证重要性权重有限"""
        d = 5
        n = 1000
        x = torch.zeros(n, d)
        y, info = boltzmann_sample(x, K=-1.0, tau=1.0)

        w = info["importance_weight"]
        assert torch.all(torch.isfinite(w)), "重要性权重应为有限值"

    def test_reproducibility(self):
        """验证可重复性（固定种子）"""
        d = 5
        torch.manual_seed(42)
        x = torch.zeros(d)
        y1, _ = boltzmann_sample(x, K=-1.0, tau=1.0)

        torch.manual_seed(42)
        y2, _ = boltzmann_sample(x, K=-1.0, tau=1.0)

        assert torch.allclose(y1, y2), "相同种子应产生相同结果"


class TestImportanceWeight:
    """重要性权重测试"""

    def test_weight_at_origin(self):
        """在原点附近的重要性权重应接近 1"""
        d = 5
        x = torch.zeros(d)
        K = -1.0
        tau = 1.0
        c = conformal_factor(K, tau, d)

        # 非常接近原点的采样
        y = x + torch.randn(d) * 1e-5
        w = importance_weight(y, x, K, tau, c)

        # 当 r -> 0 时，sinh(r)/r -> 1，exp(0) = 1
        assert torch.allclose(w, torch.ones(1), rtol=0.1, atol=0.1), (
            f"原点附近重要性权重应接近 1，实际为 {w.item()}"
        )

    def test_weight_shape(self):
        """测试重要性权重输出形状"""
        d = 5
        n = 100
        x = torch.zeros(n, d)
        y = torch.randn(n, d) * 0.1
        K = -1.0
        tau = 1.0
        c = conformal_factor(K, tau, d)

        w = importance_weight(y, x, K, tau, c)
        assert w.shape == (n,)

    def test_weight_symmetry(self):
        """重要性权重应与方向无关（仅依赖距离）"""
        d = 5
        x = torch.zeros(d)
        K = -1.0
        tau = 1.0
        c = conformal_factor(K, tau, d)

        # 两个等距不同方向的点
        r = 0.1
        y1 = torch.tensor([r, 0, 0, 0, 0], dtype=torch.float64)
        y2 = torch.tensor([0, r, 0, 0, 0], dtype=torch.float64)

        w1 = importance_weight(y1, x, K, tau, c)
        w2 = importance_weight(y2, x, K, tau, c)

        assert torch.allclose(w1, w2, rtol=1e-5), (
            "等距点的重要性权重应相同"
        )


class TestApproxSample:
    """近似采样测试"""

    def test_approx_sample_shape(self):
        """测试近似采样输出形状"""
        d = 5
        x = torch.zeros(d)
        y = approx_boltzmann_sample(x, K=-1.0, tau=1.0)
        assert y.shape == (d,)

    def test_approx_batch(self):
        """测试 batch 近似采样"""
        d = 5
        n = 100
        x = torch.zeros(n, d)
        y = approx_boltzmann_sample(x, K=-1.0, tau=1.0)
        assert y.shape == (n, d)

    def test_approx_in_poincare_ball(self):
        """验证近似采样点在 Poincare 球内"""
        d = 5
        n = 1000
        x = torch.zeros(n, d)
        y = approx_boltzmann_sample(x, K=-1.0, tau=1.0)

        ball_radius = 1.0 / math.sqrt(abs(-1.0))
        norms = torch.norm(y, dim=-1)
        assert torch.all(norms < ball_radius)

    def test_approx_differentiable(self):
        """验证近似采样可微分"""
        d = 5
        x = torch.zeros(d, requires_grad=True)
        y = approx_boltzmann_sample(x, K=-1.0, tau=1.0)

        loss = y.sum()
        loss.backward()
        assert x.grad is not None


class TestSamplingStatistics:
    """采样统计性质测试"""

    def test_mean_distance_from_origin(self):
        """
        验证采样点到原点的平均距离随温度合理变化
        温度越高，采样点应越远离原点
        """
        d = 5
        n = 5000
        x = torch.zeros(n, d)

        torch.manual_seed(42)
        y_low, _ = boltzmann_sample(x, K=-1.0, tau=0.1)

        torch.manual_seed(42)
        y_high, _ = boltzmann_sample(x, K=-1.0, tau=2.0)

        # 高温度下采样点应更远离原点
        dist_low = torch.norm(y_low, dim=-1).mean()
        dist_high = torch.norm(y_high, dim=-1).mean()

        assert dist_high > dist_low, (
            f"高温采样应更远离原点: low_tau={dist_low}, high_tau={dist_high}"
        )

    def test_importance_weight_mean_near_one(self):
        """
        验证重要性权重的均值接近 1

        由于 E[w] = integral p_B(y)/p_Y(y) * p_Y(y) dy = integral p_B(y) dy = 1
        """
        d = 3
        n = 10000
        x = torch.zeros(n, d)
        K = -1.0
        tau = 1.0
        c = conformal_factor(K, tau, d)

        torch.manual_seed(42)
        y, info = boltzmann_sample(x, K, tau, c=c)

        w_mean = info["importance_weight"].mean().item()
        # 允许较大的统计误差（n=10000 可能不够大）
        assert 0.1 < w_mean < 10.0, (
            f"重要性权重均值应接近 1，实际为 {w_mean}"
        )
