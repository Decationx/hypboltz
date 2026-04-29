"""
sampling.py — 双曲空间 Boltzmann 分布的可微分重参数化采样 + 重要性加权

采样路径：
    1. 在切空间中采样 epsilon ~ N(0, tau/c)
    2. 通过 Poincare 球指数映射映射到双曲空间
    3. 计算重要性权重（如果需要精确 Boltzmann 期望）

Poincare 球模型（曲率 K < 0，c = |K|）：
    - Mobius 加法 [REF: Ganea et al. 2018, Eq.5]:
        x oplus_c y = ((1 + 2c<x,y> + c||y||^2)x + (1 - c||x||^2)y)
                      / (1 + 2c<x,y> + c^2||x||^2||y||^2)
    - 指数映射 [REF: Ganea et al. 2018, Eq.6][REF: Nagano et al. 2019]:
        exp_x(v) = x oplus_c (tanh(sqrt(c) * lambda_x * ||v|| / 2) * v / (sqrt(c) * ||v||))
        其中 lambda_x = 2 / (1 - c*||x||^2) = 2 / (1 + K*||x||^2) 为共形因子
    - 距离 [REF: Ganea et al. 2018]:
        d(x,y) = arccosh(1 + 2c*||x-y||^2 / ((1-c||x||^2)(1-c||y||^2))) / sqrt(c)

重要性权重推导 [DERIVED: from change of variables on Riemannian manifolds]:
    采样 epsilon ~ N(0, tau/c_FP * I) 在欧氏切空间，y = exp_x(epsilon)
    测地距离 r = lambda_x * ||epsilon||_E（指数映射保持 Riemann 范数）
    拉回密度 p_Y(y) = p_E(epsilon) / (J_R * lambda_x^d)
    其中 J_R = (sinh(sqrt(c)*r) / (sqrt(c)*r))^(d-1) [REF: Lee 2018, Prop 5.28]

    w(y) = p_B(y)/p_Y(y) proportional to
        (sinh(sqrt(c)*r)/(sqrt(c)*r))^(d-1) * exp((c_FP/(2*lambda_x^2) - 1)*r^2/tau)

    在原点 x=0 处 lambda_0 = 2，退化为:
        w(y) proportional to (sinh(sqrt(c)*r)/(sqrt(c)*r))^(d-1) * exp((c_FP/8 - 1)*r^2/tau)

广义 Fisher-Poincare 等距定理 [DERIVED: from Schur's lemma + isotropy]:
    Fisher-Poincare 等距 F = c*g 在所有迷向群表示不可约的齐性空间上成立，
    包括 H^n (K<0), S^n (K>0), R^n (K=0), 及一般不可约对称空间 G/K。
    在混合曲率积空间 H^{d_H} x R^{d_E} 上等距破缺：c_H != c_E，
    双曲方向和欧氏方向需使用不同的 Fisher 缩放因子。

[PATENT: "双曲空间Boltzmann分布可微分采样方法及系统", 申请日 2026-04-28, 联系: 3417457267@qq.com]
"""

import torch
import math
from typing import Tuple, Optional


def _clamp_to_ball(
    x: torch.Tensor,
    K: float,
    eps: float = 1e-5,
) -> torch.Tensor:
    absK = abs(K)
    max_norm = 1.0 / math.sqrt(absK) - eps
    norm = x.norm(dim=-1, keepdim=True).clamp_min(1e-15)
    cond = norm > max_norm
    projected = x * (max_norm / norm)
    return torch.where(cond, projected, x)


def _conformal_factor_x(
    x: torch.Tensor,
    K: float,
) -> torch.Tensor:
    absK = abs(K)
    r2 = (x * x).sum(dim=-1, keepdim=True)
    return 2.0 / (1.0 - absK * r2).clamp_min(1e-15)


def _mobius_add(
    x: torch.Tensor,
    y: torch.Tensor,
    K: float,
) -> torch.Tensor:
    """
    Poincare 球 Mobius 加法 [REF: Ganea et al. 2018, Eq.5]

    x oplus_c y = ((1 + 2c<x,y> + c||y||^2)x + (1 - c||x||^2)y)
                  / (1 + 2c<x,y> + c^2||x||^2||y||^2)

    其中 c = |K| = -K > 0
    """
    c = abs(K)
    x2 = (x * x).sum(dim=-1, keepdim=True)
    y2 = (y * y).sum(dim=-1, keepdim=True)
    xy = (x * y).sum(dim=-1, keepdim=True)

    num = (1.0 + 2.0 * c * xy + c * y2) * x + (1.0 - c * x2) * y
    den = (1.0 + 2.0 * c * xy + c * c * x2 * y2).clamp_min(1e-15)

    return _clamp_to_ball(num / den, K)


def _poincare_distance(
    x: torch.Tensor,
    y: torch.Tensor,
    K: float,
) -> torch.Tensor:
    """
    Poincare 球距离 [REF: Ganea et al. 2018]

    d(x,y) = arccosh(1 + 2c*||x-y||^2 / ((1-c||x||^2)(1-c||y||^2))) / sqrt(c)

    其中 c = |K|
    """
    absK = abs(K)
    c = absK
    sqrt_c = math.sqrt(c)

    diff = x - y
    x2 = (x * x).sum(dim=-1)
    y2 = (y * y).sum(dim=-1)
    d2 = (diff * diff).sum(dim=-1)

    denom = ((1.0 - c * x2) * (1.0 - c * y2)).clamp_min(1e-15)
    arg = 1.0 + 2.0 * c * d2 / denom
    safe_arg = arg.clamp_min(1.0 + 1e-15)
    dist = torch.arccosh(safe_arg) / sqrt_c
    near_zero = d2 < 1e-20
    return torch.where(near_zero, torch.zeros_like(dist), dist)


def _exp_map(
    x: torch.Tensor,
    v: torch.Tensor,
    K: float,
) -> torch.Tensor:
    """
    Poincare 球指数映射 [REF: Ganea et al. 2018, Eq.6][REF: Nagano et al. 2019]

    exp_x(v) = x oplus_c (tanh(sqrt(c) * lambda_x * ||v|| / 2) * v / (sqrt(c) * ||v||))

    其中 c = |K|, lambda_x = 2/(1-c||x||^2) 为 Poincare 球共形因子

    在原点 x=0 处简化为:
        exp_0(v) = tanh(sqrt(c)*||v||) * v / (sqrt(c)*||v||)
    且测地距离 r = 2*||v||_E（与 K 无关）
    """
    c = abs(K)
    sqrt_c = math.sqrt(c)

    v_norm = v.norm(dim=-1, keepdim=True).clamp_min(1e-15)

    lambda_x = _conformal_factor_x(x, K)

    tangent = torch.tanh(sqrt_c * lambda_x * v_norm / 2.0) * (v / (sqrt_c * v_norm))

    result = _mobius_add(x, tangent, K)

    return result


def boltzmann_sample(
    x: torch.Tensor,
    K: float,
    tau: float,
    c: Optional[float] = None,
    return_log_prob: bool = False,
) -> Tuple[torch.Tensor, dict]:
    """
    双曲空间 Boltzmann 分布的可微分重参数化采样

    采样路径：
        1. 在切空间中采样 epsilon ~ N(0, tau/c)
        2. 通过 Poincare 球指数映射映射到双曲空间
        3. 计算重要性权重（如果需要精确 Boltzmann 期望）

    Args:
        x: 基准点（Poincare 球坐标），shape (..., d)
        K: 曲率（负数）
        tau: 温度
        c: 共形因子（如果为 None 则自动计算）
        return_log_prob: 是否返回对数概率

    Returns:
        y: 采样点，shape (..., d)
        info: dict 包含 'epsilon', 'log_prob', 'importance_weight'
    """
    from .conformal import conformal_factor

    if c is None:
        c = conformal_factor(K, tau, x.shape[-1])

    d = x.shape[-1]

    sigma = math.sqrt(tau / c)
    epsilon = torch.randn_like(x) * sigma

    y = _exp_map(x, epsilon, K)

    log_prob = -0.5 * d * math.log(2.0 * math.pi * tau / c) - 0.5 * torch.sum(
        epsilon ** 2, dim=-1
    ) / (tau / c)

    w = importance_weight(y, x, K, tau, c)

    info = {
        "epsilon": epsilon,
        "log_prob": log_prob,
        "importance_weight": w,
    }

    return y, info


def importance_weight(
    y: torch.Tensor,
    x: torch.Tensor,
    K: float,
    tau: float,
    c: float,
) -> torch.Tensor:
    """
    计算重要性权重 w(y) = p_B(y) / p_Y(y)

    [DERIVED: from change of variables on Riemannian manifolds]

    w(y) proportional to (sinh(sqrt(c)*r)/(sqrt(c)*r))^(d-1)
                      * exp((c_FP/(2*lambda_x^2) - 1)*r^2/tau)

    其中 r = d_K(x,y), c = |K|, lambda_x = 2/(1-c||x||^2)

    在原点 x=0 处: lambda_0 = 2, 退化为 exp((c_FP/8 - 1)*r^2/tau)

    注意: 原论文补充 H.30.7 中的公式为 exp((c*|K|/8 - 1)*r^2/tau)，
    该公式仅在 K=-1 且 x=0 时与正确公式一致。
    正确推导: ||epsilon||_E = r/lambda_x（非 (√|K|/2)*r），
    因此指数项为 c_FP*r^2/(2*tau*lambda_x^2) - r^2/tau = (c_FP/(2*lambda_x^2) - 1)*r^2/tau

    Args:
        y: 采样点，shape (..., d)
        x: 基准点，shape (..., d)
        K: 曲率
        tau: 温度
        c: 共形因子 (Fisher-Poincare conformal factor c_FP)

    Returns:
        w: 重要性权重，shape (...,)
    """
    d = x.shape[-1]
    absK = abs(K)
    sqrt_absK = math.sqrt(absK)

    r = _poincare_distance(x, y, K)

    sqK_r = sqrt_absK * r

    safe_sqK_r = sqK_r.clamp(min=1e-10)
    sinh_ratio = torch.sinh(safe_sqK_r) / safe_sqK_r
    volume_ratio = sinh_ratio ** (d - 1)

    lambda_x = _conformal_factor_x(x, K)
    lambda_x_sq = lambda_x.squeeze(-1) ** 2

    exponent = (c / (2.0 * lambda_x_sq) - 1.0) * r ** 2 / tau
    exp_term = torch.exp(exponent.clamp(max=50.0))

    w = volume_ratio * exp_term

    return w


def approx_boltzmann_sample(
    x: torch.Tensor,
    K: float,
    tau: float,
    c: Optional[float] = None,
) -> torch.Tensor:
    """
    近似 Boltzmann 采样（无重要性加权）

    当 c_FP / (2*lambda_x^2) 约等于 1 时近似效果好，此时重要性权重接近 1。
    在原点处条件为 c_FP / 8 约等于 1。

    Args:
        x: 基准点（Poincare 球坐标），shape (..., d)
        K: 曲率（负数）
        tau: 温度
        c: 共形因子（如果为 None 则自动计算）

    Returns:
        y: 近似采样点，shape (..., d)
    """
    from .conformal import conformal_factor

    if c is None:
        c = conformal_factor(K, tau, x.shape[-1])

    sigma = math.sqrt(tau / c)
    epsilon = torch.randn_like(x) * sigma

    y = _exp_map(x, epsilon, K)

    return y
