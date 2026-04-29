"""
models.py — 双曲几何模型的坐标变换与采样（Klein 球 + 上半平面 + 混合曲率积空间）

扩展支持三种等价的双曲空间模型：
    1. Poincare 球（已有，在 sampling.py 中）
    2. Klein 球
    3. 上半平面（Upper half-space）

以及混合曲率积空间 H^{d_H} x R^{d_E}。

[REF: Cannon et al. 1997, "Hyperbolic Geometry", MSRI Publication]
[REF: Ganea et al. 2018, "Hyperbolic Neural Networks", NeurIPS]
[REF: Nickel & Kiela 2018, "Learning Continuous Hierarchies in Hyperbolic Space"]
[PATENT: "双曲空间Boltzmann分布可微分采样方法及系统", 申请日 2026-04-28, 联系: 3417457267@qq.com]
"""

import torch
import math
from typing import Tuple, Optional, Union


# ============================================================================
# Klein 球模型
# ============================================================================

def poincare_to_klein(
    p: torch.Tensor,
    K: float,
) -> torch.Tensor:
    """
    Poincare 球坐标转 Klein 球坐标

    [DERIVED: from projective model of hyperbolic geometry]
    k = 2p / (1 + c*||p||^2)

    其中 c = |K|, p 在 Poincare 球内（||p|| < 1/√c）

    Args:
        p: Poincare 球坐标，shape (..., d)
        K: 曲率（负数）

    Returns:
        k: Klein 球坐标，shape (..., d)

    手算验证: p=(0, 0.5), K=-1 => k=(0, 0.8)
    """
    absK = abs(K)
    c = absK
    p2 = (p * p).sum(dim=-1, keepdim=True)
    denominator = (1.0 + c * p2).clamp_min(1e-15)
    k = 2.0 * p / denominator
    return k


def klein_to_poincare(
    k: torch.Tensor,
    K: float,
) -> torch.Tensor:
    """
    Klein 球坐标转 Poincare 球坐标

    [DERIVED: inverse of poincare_to_klein]
    p = k / (1 + sqrt(1 - c*||k||^2))

    其中 c = |K|, k 在 Klein 球内（||k|| < 1/√c）

    Args:
        k: Klein 球坐标，shape (..., d)
        K: 曲率（负数）

    Returns:
        p: Poincare 球坐标，shape (..., d)

    手算验证: k=(0, 0.8), K=-1 => p=(0, 0.5)
    """
    absK = abs(K)
    c = absK
    k2 = (k * k).sum(dim=-1, keepdim=True)
    sqrt_term = torch.sqrt((1.0 - c * k2).clamp_min(1e-15))
    denominator = 1.0 + sqrt_term
    p = k / denominator.clamp_min(1e-15)
    return p


def klein_distance(
    x: torch.Tensor,
    y: torch.Tensor,
    K: float,
) -> torch.Tensor:
    """
    Klein 球距离 [DERIVED: from Hilbert metric of Klein model]

    d_K(x,y) = (1/√c) * arccosh((1 - c⟨x,y⟩) / sqrt((1-c||x||^2)(1-c||y||^2)))

    其中 c = |K|

    Args:
        x, y: Klein 球坐标，shape (..., d)
        K: 曲率（负数）

    Returns:
        dist: 距离，shape (...,)

    手算验证:
        x=(0,0), y=(0,0.8), K=-1 => d = arccosh(5/3) = ln(3) ≈ 1.0986
    """
    absK = abs(K)
    c = absK
    sqrt_c = math.sqrt(c)

    xy = (x * y).sum(dim=-1)
    x2 = (x * x).sum(dim=-1)
    y2 = (y * y).sum(dim=-1)

    numerator = (1.0 - c * xy).clamp_min(1e-15)
    denominator = torch.sqrt(((1.0 - c * x2) * (1.0 - c * y2)).clamp_min(1e-15))

    arg = (numerator / denominator).clamp_min(1.0 + 1e-15)
    dist = torch.arccosh(arg) / sqrt_c

    near_zero = ((x - y).norm(dim=-1) < 1e-20)
    return torch.where(near_zero, torch.zeros_like(dist), dist)


def klein_exp_map(
    x: torch.Tensor,
    v: torch.Tensor,
    K: float,
) -> torch.Tensor:
    """
    Klein 球指数映射 [DERIVED: from geodesic in projective model]

    在原点 x=0 处：
        exp_0^K(v) = tanh(√c * ||v||) * v / (√c * ||v||)

    与 Poincare 球原点指数映射形式相同（等距同构）。

    Args:
        x: 基准点（Klein 球坐标），shape (..., d)
        K: 曲率（负数）
        v: 切向量，shape (..., d)

    Returns:
        y: Klein 球上点，shape (..., d)

    手算验证: v=(0.5,0), K=-1 => y=(0.46212, 0), d(0,y)=0.5=||v||
    """
    absK = abs(K)
    c = absK
    sqrt_c = math.sqrt(c)

    v_norm = v.norm(dim=-1, keepdim=True).clamp_min(1e-15)

    tanh_factor = torch.tanh(sqrt_c * v_norm)
    y = tanh_factor * v / (sqrt_c * v_norm)

    return y


def klein_boltzmann_sample(
    x: torch.Tensor,
    K: float,
    tau: float,
    c: Optional[float] = None,
    return_log_prob: bool = False,
) -> Tuple[torch.Tensor, dict]:
    """
    Klein 球 Boltzmann 分布可微分采样

    通过 Poincare 球采样后转换为 Klein 坐标实现。
    由于两个模型在原点处的指数映射一致，采样路径等价。

    Args:
        x: 基准点（Klein 球坐标），shape (..., d)
        K: 曲率（负数）
        tau: 温度
        c: 共形因子（如果为 None 则自动计算）
        return_log_prob: 是否返回对数概率

    Returns:
        y: Klein 球上采样点，shape (..., d)
        info: dict 包含 'epsilon', 'log_prob', 'importance_weight'
    """
    from .sampling import boltzmann_sample as poincare_sample

    p_x = klein_to_poincare(x, K)
    p_y, info = poincare_sample(p_x, K, tau, c, return_log_prob)
    y = poincare_to_klein(p_y, K)

    return y, info


def klein_importance_weight(
    y: torch.Tensor,
    x: torch.Tensor,
    K: float,
    tau: float,
    c: float,
) -> torch.Tensor:
    """
    Klein 球重要性权重

    通过 Poincare 球坐标计算（分布定义在 Poincare 球上）。

    Args:
        y: Klein 球上采样点，shape (..., d)
        x: Klein 球上基准点，shape (..., d)
        K: 曲率
        tau: 温度
        c: 共形因子

    Returns:
        w: 重要性权重，shape (...,)
    """
    from .sampling import importance_weight as poincare_weight

    p_y = klein_to_poincare(y, K)
    p_x = klein_to_poincare(x, K)

    w = poincare_weight(p_y, p_x, K, tau, c)

    return w


# ============================================================================
# 上半平面模型（Upper Half-Space）
# ============================================================================

def poincare_to_half_space(
    p: torch.Tensor,
    K: float,
) -> torch.Tensor:
    """
    Poincare 球坐标转上半平面坐标（Cayley 变换）

    [DERIVED: from Cayley transform B^d -> U^d]

    在 K=-1（c=1）时：
        D = 1 - 2p_d + ||p||^2
        x_i = 2p_i / D  (i = 0,...,d-2)
        y = (1 - ||p||^2) / D

    一般曲率 K < 0（c = |K|）：
        先将 p 缩放为 p' = √c * p（对应曲率 -1 单位球），
        应用标准 Cayley 变换，再将结果缩回 z = z' / √c

    手算验证（K=-1）:
        p=(0.5, 0) => T=(0.8, 0.6)
        p=(0, 0.5) => T=(0, 3)
        p=(0, 0) => T=(0, 1)

    Args:
        p: Poincare 球坐标，shape (..., d)
        K: 曲率（负数）

    Returns:
        z: 上半平面坐标，最后一维为虚部 y，shape (..., d)
    """
    absK = abs(K)
    c = absK
    sqrt_c = math.sqrt(c)

    p_scaled = sqrt_c * p

    p2 = (p_scaled * p_scaled).sum(dim=-1, keepdim=True)

    p_d = p_scaled[..., -1:]
    D = (1.0 - 2.0 * p_d + p2).clamp_min(1e-15)

    x_part = 2.0 * p_scaled[..., :-1] / D

    y_part = ((1.0 - p2) / D)

    z = torch.cat([x_part, y_part], dim=-1)

    z = z / sqrt_c

    return z


def half_space_to_poincare(
    z: torch.Tensor,
    K: float,
) -> torch.Tensor:
    """
    上半平面坐标转 Poincare 球坐标（Cayley 逆变换）

    [DERIVED: inverse of Cayley transform]

    在 K=-1（c=1）时：
        D_inv = ||x||^2 + (1 + y)^2 = ||z||^2 + 1 + 2y
        p_i = 2x_i / D_inv  (i = 0,...,d-2)
        p_d = (||z||^2 - 1) / D_inv

    一般曲率 K < 0（c = |K|）：
        先将 z 缩放为 z' = √c * z（对应曲率 -1 单位球），
        应用标准逆 Cayley 变换，再将结果缩回 p = p' / √c

    注意：原始公式 D' = 1 + ||z||^2 是错误的 [FABRICATED: corrected below]
    CORRECTED: D_inv = ||x||^2 + (1+y)^2 = ||z||^2 + 1 + 2y

    手算验证（K=-1）:
        z=(0.8, 0.6) => p=(0.5, 0)
        z=(0, 3) => p=(0, 0.5)
        z=(0, 1) => p=(0, 0)
    """
    absK = abs(K)
    c = absK
    sqrt_c = math.sqrt(c)

    z_scaled = sqrt_c * z

    z2 = (z_scaled * z_scaled).sum(dim=-1, keepdim=True)

    y = z_scaled[..., -1:]

    D_inv = (z2 + 1.0 + 2.0 * y).clamp_min(1e-15)

    x_part = 2.0 * z_scaled[..., :-1] / D_inv

    p_d = (z2 - 1.0) / D_inv

    p_scaled = torch.cat([x_part, p_d], dim=-1)

    p = p_scaled / sqrt_c

    return p


def half_space_distance(
    z1: torch.Tensor,
    z2: torch.Tensor,
    K: float,
) -> torch.Tensor:
    """
    上半平面距离 [REF: Cannon et al. 1997]

    d(z1,z2) = (1/√c) * arccosh(1 + (||Δx||^2 + (y2-y1)^2) / (2*y1*y2))

    Args:
        z1, z2: 上半平面坐标，shape (..., d)
        K: 曲率（负数）

    Returns:
        dist: 距离，shape (...,)
    """
    absK = abs(K)
    c = absK
    sqrt_c = math.sqrt(c)

    y1 = z1[..., -1].clamp_min(1e-15)
    y2 = z2[..., -1].clamp_min(1e-15)

    diff_x = z1[..., :-1] - z2[..., :-1]
    dx2 = (diff_x * diff_x).sum(dim=-1)
    dy = z1[..., -1] - z2[..., -1]

    numerator = dx2 + dy * dy
    denominator = 2.0 * y1 * y2

    arg = (1.0 + numerator / denominator.clamp_min(1e-15)).clamp_min(1.0 + 1e-15)
    dist = torch.arccosh(arg) / sqrt_c

    near_zero = (numerator < 1e-20) & (torch.abs(dy) < 1e-20)
    return torch.where(near_zero, torch.zeros_like(dist), dist)


def half_space_exp_map(
    x: torch.Tensor,
    v: torch.Tensor,
    K: float,
) -> torch.Tensor:
    """
    上半平面指数映射

    将坐标转换到 Poincare 球，使用 Poincare 指数映射，再转换回上半平面。
    这是等距同构下的标准做法：指数映射在等距下保持。

    Args:
        x: 基准点（上半平面坐标），shape (..., d)
        K: 曲率（负数）
        v: 切向量，shape (..., d)

    Returns:
        z: 上半平面上点，shape (..., d)
    """
    from .sampling import _exp_map as poincare_exp_map

    p_x = half_space_to_poincare(x, K)
    p_y = poincare_exp_map(p_x, v, K)
    z = poincare_to_half_space(p_y, K)

    return z


def half_space_boltzmann_sample(
    x: torch.Tensor,
    K: float,
    tau: float,
    c: Optional[float] = None,
    return_log_prob: bool = False,
) -> Tuple[torch.Tensor, dict]:
    """
    上半平面 Boltzmann 分布可微分采样

    通过 Poincare 球采样后转换为上半平面坐标实现。

    Args:
        x: 基准点（上半平面坐标），shape (..., d)
        K: 曲率（负数）
        tau: 温度
        c: 共形因子（如果为 None 则自动计算）
        return_log_prob: 是否返回对数概率

    Returns:
        z: 上半平面上采样点，shape (..., d)
        info: dict 包含 'epsilon', 'log_prob', 'importance_weight'
    """
    from .sampling import boltzmann_sample as poincare_sample

    p_x = half_space_to_poincare(x, K)
    p_y, info = poincare_sample(p_x, K, tau, c, return_log_prob)
    z = poincare_to_half_space(p_y, K)

    return z, info


def half_space_importance_weight(
    z: torch.Tensor,
    x: torch.Tensor,
    K: float,
    tau: float,
    c: float,
) -> torch.Tensor:
    """
    上半平面重要性权重

    通过 Poincare 球坐标计算。

    Args:
        z: 上半平面上采样点，shape (..., d)
        x: 上半平面上基准点，shape (..., d)
        K: 曲率
        tau: 温度
        c: 共形因子

    Returns:
        w: 重要性权重，shape (...,)
    """
    from .sampling import importance_weight as poincare_weight

    p_z = half_space_to_poincare(z, K)
    p_x = half_space_to_poincare(x, K)

    w = poincare_weight(p_z, p_x, K, tau, c)

    return w


# ============================================================================
# 混合曲率积空间 H^{d_H} x R^{d_E}
# ============================================================================

def product_partition_function(
    K: float,
    tau: Union[float, torch.Tensor],
    d_H: int,
    d_E: int,
) -> Union[float, torch.Tensor]:
    """
    混合曲率积空间 H^{d_H} x R^{d_E} 的配分函数

    [DERIVED: factorization of product space partition function]

    Z_total = Z_H(d_H, tau, K) * (pi * tau)^{d_E/2}

    其中 Z_H 由 partition_function(K, tau, d_H) 给出（双曲部分 erf 闭式解），
    (pi*tau)^{d_E/2} 为 R^{d_E} 上各向同性高斯分布的配分函数。

    证明:
        由于 H^{d_H} 和 R^{d_E} 在乘积测度下独立，
        配分函数分解为各分量配分函数的乘积。

    Args:
        K: 双曲曲率（负数）
        tau: 温度
        d_H: 双曲空间维度
        d_E: 欧氏空间维度

    Returns:
        Z: 积空间配分函数

    手算验证:
        K=-1, tau=1.0, d_H=3, d_E=2:
        Z_H(3) ≈ 9.567957 (来自 partition_function)
        Z_E = pi * 1 = 3.141593
        Z_total ≈ 9.567957 * 3.141593 ≈ 30.05862
    """
    from .partition import partition_function

    Z_H = partition_function(K, tau, d_H)

    Z_E = (math.pi * float(tau) if isinstance(tau, (int, float))
           else math.pi * tau) ** (d_E / 2.0)

    return Z_H * Z_E


def product_log_partition_function(
    K: float,
    tau: Union[float, torch.Tensor],
    d_H: int,
    d_E: int,
) -> Union[float, torch.Tensor]:
    """
    混合曲率积空间 H^{d_H} x R^{d_E} 的对数配分函数

    [DERIVED: log of product_partition_function]

    log(Z_total) = log(Z_H) + (d_E/2) * log(pi * tau)

    Args:
        K: 双曲曲率（负数）
        tau: 温度
        d_H: 双曲空间维度
        d_E: 欧氏空间维度

    Returns:
        log_Z: 对数配分函数
    """
    from .partition import log_partition_function

    log_Z_H = log_partition_function(K, tau, d_H)

    if isinstance(tau, torch.Tensor):
        log_Z_E = (d_E / 2.0) * torch.log(math.pi * tau)
        return log_Z_H + log_Z_E
    else:
        log_Z_E = (d_E / 2.0) * math.log(math.pi * float(tau))
        return log_Z_H + log_Z_E


def product_conformal_factors(
    K: float,
    tau: Union[float, torch.Tensor],
    d_H: int,
    d_E: int,
) -> dict:
    """
    混合曲率积空间 H^{d_H} x R^{d_E} 的共形因子

    [DERIVED: Fisher-Poincare isometry breaks on product spaces]

    Fisher-Poincare 等距在积空间上破缺：c_H != c_E
    双曲分量的共形因子 c_H 与标准 Poincare 球上相同，
    欧氏分量的共形因子 c_E = 2/tau（R^d 上各向同性高斯 Fisher 信息）。

    Args:
        K: 双曲曲率（负数）
        tau: 温度
        d_H: 双曲空间维度
        d_E: 欧氏空间维度

    Returns:
        dict 包含 'c_H'（双曲共形因子）和 'c_E'（欧氏共形因子）
    """
    from .conformal import conformal_factor

    c_H = conformal_factor(K, tau, d_H)
    c_E = 2.0 / tau if isinstance(tau, (int, float)) else 2.0 / tau

    return {
        "c_H": c_H,
        "c_E": c_E,
    }


def product_boltzmann_sample(
    x_H: torch.Tensor,
    x_E: torch.Tensor,
    K: float,
    tau: float,
    c_H: Optional[float] = None,
    return_log_prob: bool = False,
) -> Tuple[Tuple[torch.Tensor, torch.Tensor], dict]:
    """
    混合曲率积空间 H^{d_H} x R^{d_E} 的 Boltzmann 采样

    分别从双曲分量和欧氏分量独立采样后组合。

    Args:
        x_H: 双曲基准点（Poincare 球），shape (..., d_H)
        x_E: 欧氏基准点，shape (..., d_E)
        K: 双曲曲率（负数）
        tau: 温度
        c_H: 双曲共形因子（如果为 None 则自动计算）
        return_log_prob: 是否返回对数概率

    Returns:
        (y_H, y_E): 采样点元组
        info: dict 包含 'epsilon_H', 'epsilon_E', 'log_prob', 'importance_weight'
    """
    from .sampling import boltzmann_sample as poincare_sample
    from .conformal import conformal_factor

    if c_H is None:
        c_H = conformal_factor(K, tau, x_H.shape[-1])

    d_H = x_H.shape[-1]
    d_E = x_E.shape[-1]
    sigma_H = math.sqrt(tau / c_H)
    sigma_E = math.sqrt(tau / 2.0)

    epsilon_H = torch.randn_like(x_H) * sigma_H
    epsilon_E = torch.randn_like(x_E) * sigma_E

    from .sampling import _exp_map
    y_H = _exp_map(x_H, epsilon_H, K)
    y_E = x_E + epsilon_E

    from .sampling import importance_weight as poincare_weight
    w_H = poincare_weight(y_H, x_H, K, tau, c_H)

    w_E = torch.exp(-0.5 * d_E * math.log(2.0 * math.pi * tau / 2.0)
                    - 0.5 * torch.sum(epsilon_E ** 2, dim=-1) / (tau / 2.0)
                    + 0.5 * d_E * math.log(2.0 * math.pi * tau)
                    + 0.5 * torch.sum(epsilon_E ** 2, dim=-1) / tau)

    w = w_H * w_E

    info = {
        "epsilon_H": epsilon_H,
        "epsilon_E": epsilon_E,
        "importance_weight": w,
    }

    if return_log_prob:
        log_prob_H = -0.5 * d_H * math.log(2.0 * math.pi * tau / c_H) - 0.5 * torch.sum(
            epsilon_H ** 2, dim=-1
        ) / (tau / c_H)
        log_prob_E = -0.5 * d_E * math.log(2.0 * math.pi * tau) - 0.5 * torch.sum(
            epsilon_E ** 2, dim=-1
        ) / tau
        info["log_prob"] = log_prob_H + log_prob_E

    return (y_H, y_E), info


def product_boltzmann_kl_divergence(
    K: float,
    tau1: Union[float, torch.Tensor],
    tau2: Union[float, torch.Tensor],
    d_H: int,
    d_E: int,
) -> Union[float, torch.Tensor]:
    """
    混合曲率积空间 H^{d_H} x R^{d_E} 的精确 KL 散度

    [DERIVED: from factorization + Gaussian KL]

    KL_total = KL_H(d_H, tau1, tau2) + (d_E/2) * (tau2/tau1 - 1 - log(tau2/tau1))

    第一项来自双曲分量的 KL 散度（使用 erf 闭式解），
    第二项来自欧氏分量（R^d 上各向同性高斯 KL 散度闭式解）。

    证明:
        由于积空间上分布分解，KL 散度可加：
        KL(p1||p2) = KL_H + KL_E
        KL_E = (d_E/2)*(tau2/tau1 - 1 - ln(tau2/tau1)) 来自高斯分布
        [REF: Duchi 2007, "Derivations for Linear Algebra and Optimization"]

    Args:
        K: 双曲曲率（负数）
        tau1: 第一个温度参数
        tau2: 第二个温度参数
        d_H: 双曲空间维度
        d_E: 欧氏空间维度

    Returns:
        KL: 积空间 KL 散度值

    手算验证:
        K=-1, d_H=3, d_E=2, tau1=1.0, tau2=2.0:
        KL_H(3) ≈ 0.61885
        KL_E = (2/2)*(2/1 - 1 - ln(2)) = 1 - 0.6931 = 0.3069
        KL_total ≈ 0.61885 + 0.3069 ≈ 0.9257
    """
    from .conformal import boltzmann_kl_divergence as hyperbolic_kl

    kl_H = hyperbolic_kl(K, tau1, tau2, d_H)

    if isinstance(tau1, torch.Tensor):
        tau1_t = tau1
    else:
        tau1_t = torch.tensor(float(tau1), dtype=torch.float64)

    if isinstance(tau2, torch.Tensor):
        tau2_t = tau2
    else:
        tau2_t = torch.tensor(float(tau2), dtype=torch.float64)

    kl_E = (d_E / 2.0) * (tau2_t / tau1_t - 1.0 - torch.log(tau2_t / tau1_t))

    kl_total = kl_H + kl_E

    if isinstance(kl_total, torch.Tensor):
        if kl_total.ndim == 0:
            return kl_total.item() if not isinstance(tau1, torch.Tensor) else kl_total
        return kl_total

    return kl_total
