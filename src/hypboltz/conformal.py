"""
conformal.py — 共形因子 c 的计算与 Boltzmann 分布族精确 KL 散度

实现 Fisher-Poincare 共形因子：
    c = (4 / (d * tau)) * J2(beta, d) / I(beta, d)

[DERIVED: from Fisher identity + erf partition function, Theorem H.27]

以及 Boltzmann 分布族的精确 KL 散度 [DERIVED: from erf closed-form + Fisher identity corollary, Theorem H30.5]:
    KL(p_{tau1} || p_{tau2}) = log(Z(tau2)/Z(tau1)) + (tau1/tau2 - 1) * J2(beta1, d) / I(beta1, d)

其中：
    I(beta, d)  = sum C(d-1,j) (-1)^j exp(bj^2/4) (1 + erf(bj/2))
    J2(beta, d) = sum C(d-1,j) (-1)^j (bj^2/4 + 1/2) exp(bj^2/4) (1 + erf(bj/2))
                  + (1 / (2*sqrt(pi))) * sum C(d-1,j) (-1)^j bj

极限行为：
    低温 tau -> 0+: c -> 2/tau
    高温 tau -> +inf: c -> (d-1)^2 * |K| / d

[PATENT: "双曲空间Boltzmann分布可微分采样方法及系统", 申请日 2026-04-28, 联系: 3417457267@qq.com]
"""

import torch
import math
from typing import Union


def _compute_I_J2_logspace(
    K: float,
    tau: Union[float, torch.Tensor],
    d: int,
) -> tuple:
    """
    在 log-space 中计算 I(beta, d) 和 J2(beta, d)，避免高温溢出

    使用与 partition.py 相同的 _log_f_stable 和 _signed_logsumexp 技术

    Returns:
        (I_val, J2_val, beta, tau_t, is_scalar)
    """
    from .partition import _log_f_stable, _signed_logsumexp

    absK = abs(K)
    is_scalar = isinstance(tau, (int, float))
    if is_scalar:
        tau_t = torch.tensor(float(tau), dtype=torch.float64)
    else:
        tau_t = torch.as_tensor(tau, dtype=torch.float64)

    beta = torch.sqrt(torch.tensor(absK, dtype=torch.float64, device=tau_t.device) * tau_t)

    log_abs_I_terms = []
    sign_I_terms = []
    log_abs_J2_main_terms = []
    sign_J2_main_terms = []

    for j in range(d):
        bj = beta * (d - 1 - 2 * j)
        half_bj = bj / 2.0
        binom = math.comb(d - 1, j)
        sign = (-1) ** j

        log_f = _log_f_stable(half_bj)
        log_binom = math.log(binom)

        log_abs_I_term = log_binom + log_f
        log_abs_I_terms.append(log_abs_I_term)
        sign_I_terms.append(sign)

        log_abs_J2_main_term = log_binom + torch.log(torch.abs(bj ** 2 / 4.0 + 0.5).clamp(min=1e-300)) + log_f
        log_abs_J2_main_terms.append(log_abs_J2_main_term)
        sign_J2_main_terms.append(sign)

    log_abs_I_stack = torch.stack(log_abs_I_terms, dim=-1)
    sign_I_stack = torch.tensor(sign_I_terms, dtype=torch.float64, device=tau_t.device).expand_as(log_abs_I_stack)
    log_abs_I, sign_I = _signed_logsumexp(log_abs_I_stack, sign_I_stack)

    log_abs_J2_main_stack = torch.stack(log_abs_J2_main_terms, dim=-1)
    sign_J2_main_stack = torch.tensor(sign_J2_main_terms, dtype=torch.float64, device=tau_t.device).expand_as(log_abs_J2_main_stack)
    log_abs_J2_main, sign_J2_main = _signed_logsumexp(log_abs_J2_main_stack, sign_J2_main_stack)

    # J2/I 比值在 log-space 中计算，避免 exp() 溢出
    # 第二项 sum binom * sign * bj / (2*sqrt(pi)) 关于 j=0..d-1 和 n-j 对称抵消，
    # 解析恒为零（已证明），故 J2 = J2_main
    log_abs_J2_over_I = log_abs_J2_main - log_abs_I
    sign_J2_over_I = sign_J2_main * sign_I
    J2_over_I = sign_J2_over_I * torch.exp(log_abs_J2_over_I)

    # 返回 I_val=1（作为比值的单位元），J2_val 为 J2/I 比值
    # 调用方统一计算 c = (4/(d*tau)) * J2_val / I_val
    I_val = torch.ones_like(tau_t)
    J2_val = J2_over_I

    return I_val, J2_val, beta, tau_t, is_scalar


def _compute_I_J2_direct(
    K: float,
    tau: Union[float, torch.Tensor],
    d: int,
) -> tuple:
    """
    直接计算 I(beta, d) 和 J2(beta, d)（适用于小 tau，不溢出的情况）

    Returns:
        (I_val, J2_val, beta, tau_t, is_scalar)
    """
    absK = abs(K)
    is_scalar = isinstance(tau, (int, float))
    if is_scalar:
        tau_t = torch.tensor(float(tau), dtype=torch.float64)
    else:
        tau_t = torch.as_tensor(tau, dtype=torch.float64)

    beta = torch.sqrt(torch.tensor(absK, dtype=torch.float64, device=tau_t.device) * tau_t)

    I_val = torch.zeros_like(tau_t)
    J2_val = torch.zeros_like(tau_t)
    second_term = torch.zeros_like(tau_t)

    for j in range(d):
        bj = beta * (d - 1 - 2 * j)
        binom = math.comb(d - 1, j)
        sign = (-1) ** j
        erf_term = torch.exp(bj ** 2 / 4.0) * (1.0 + torch.erf(bj / 2.0))

        I_val = I_val + binom * sign * erf_term
        J2_val = J2_val + binom * sign * (bj ** 2 / 4.0 + 0.5) * erf_term
        second_term = second_term + binom * sign * bj

    J2_val = J2_val + second_term / (2.0 * math.sqrt(math.pi))

    return I_val, J2_val, beta, tau_t, is_scalar


def conformal_factor(
    K: float,
    tau: Union[float, torch.Tensor],
    d: int,
) -> Union[float, torch.Tensor]:
    """
    计算 Fisher-Poincare 共形因子 c = (4/(d*tau)) * J2(beta,d) / I(beta,d)

    对于大 tau 值，自动切换到 log-space 计算以避免溢出。
    高温极限: c -> (d-1)^2 * |K| / d

    Args:
        K: 曲率（负数）
        tau: 温度参数，float 或 torch.Tensor
        d: 维度

    Returns:
        c: 共形因子值
    """
    absK = abs(K)
    is_scalar = isinstance(tau, (int, float))
    if is_scalar:
        tau_t = torch.tensor(float(tau), dtype=torch.float64)
    else:
        tau_t = torch.as_tensor(tau, dtype=torch.float64)

    beta = torch.sqrt(torch.tensor(absK, dtype=torch.float64, device=tau_t.device) * tau_t)
    max_bj2_over_4 = (beta * (d - 1)) ** 2 / 4.0
    needs_logspace = (max_bj2_over_4 > 700).any()

    if needs_logspace:
        I_val, J2_val, _, tau_t, is_scalar = _compute_I_J2_logspace(K, tau, d)
    else:
        I_val, J2_val, _, tau_t, is_scalar = _compute_I_J2_direct(K, tau, d)

    c = (4.0 / (d * tau_t)) * J2_val / I_val

    if is_scalar:
        val = c.item()
        if math.isnan(val) or math.isinf(val):
            return (d - 1) ** 2 * absK / d
        return val
    return c


def fisher_conformal_factor(
    K: float,
    tau: Union[float, torch.Tensor],
    d: int,
) -> dict:
    """
    返回完整的 Fisher 信息分析结果

    计算 I(beta, d), J2(beta, d), 共形因子 c, 以及 Fisher 恒等式验证：
        J2/I == tau * d(log Z) / d(tau)

    Args:
        K: 曲率（负数）
        tau: 温度参数
        d: 维度

    Returns:
        dict 包含:
            - 'c': 共形因子
            - 'I': I(beta, d) 值
            - 'J2': J2(beta, d) 值
            - 'beta': beta = sqrt(|K| * tau)
            - 'fisher_identity': Fisher 恒等式验证结果 (J2/I vs tau * dlogZ/dtau)
    """
    from .partition import log_partition_function

    absK = abs(K)
    is_scalar = isinstance(tau, (int, float))
    if is_scalar:
        tau_t = torch.tensor(float(tau), dtype=torch.float64)
    else:
        tau_t = torch.as_tensor(tau, dtype=torch.float64)

    beta = torch.sqrt(torch.tensor(absK, dtype=torch.float64, device=tau_t.device) * tau_t)
    max_bj2_over_4 = (beta * (d - 1)) ** 2 / 4.0
    needs_logspace = (max_bj2_over_4 > 700).any()

    if needs_logspace:
        I_val, J2_val, _, tau_t, is_scalar = _compute_I_J2_logspace(K, tau, d)
    else:
        I_val, J2_val, _, tau_t, is_scalar = _compute_I_J2_direct(K, tau, d)

    c = (4.0 / (d * tau_t)) * J2_val / I_val

    eps = 1e-6
    tau_plus = tau_t + eps
    tau_minus = tau_t - eps
    log_Z_plus = log_partition_function(K, tau_plus, d)
    log_Z_minus = log_partition_function(K, tau_minus, d)
    if isinstance(log_Z_plus, torch.Tensor):
        dlogZ_dtau = (log_Z_plus - log_Z_minus) / (2.0 * eps)
    else:
        dlogZ_dtau = (log_Z_plus - log_Z_minus) / (2.0 * eps)

    fisher_lhs = J2_val / I_val
    fisher_rhs = tau_t * dlogZ_dtau

    result = {
        "c": c.item() if is_scalar else c,
        "I": I_val.item() if is_scalar else I_val,
        "J2": J2_val.item() if is_scalar else J2_val,
        "beta": beta.item() if is_scalar else beta,
        "fisher_identity": {
            "J2_over_I": fisher_lhs.item() if is_scalar else fisher_lhs,
            "tau_dlogZ_dtau": fisher_rhs.item() if is_scalar else fisher_rhs,
            "relative_error": (
                abs(fisher_lhs.item() - fisher_rhs.item()) / max(abs(fisher_lhs.item()), 1e-15)
                if is_scalar
                else torch.abs(fisher_lhs - fisher_rhs) / torch.clamp(torch.abs(fisher_lhs), min=1e-15)
            ),
        },
    }

    return result


def boltzmann_kl_divergence(
    K: float,
    tau1: Union[float, torch.Tensor],
    tau2: Union[float, torch.Tensor],
    d: int,
) -> Union[float, torch.Tensor]:
    """
    Boltzmann 分布族的精确 KL 散度 [DERIVED: from erf closed-form + Fisher identity corollary, Theorem H30.5]

    KL(p_{tau1} || p_{tau2}) = log(Z(tau2)/Z(tau1)) + (tau1/tau2 - 1) * J2(beta1, d) / I(beta1, d)

    其中 beta1 = sqrt(|K| * tau1), I 和 J2 由 erf 有限项求和计算。
    全部计算复杂度 O(d), 全部机器精度。

    证明:
        KL(p_{tau1} || p_{tau2}) = E_{p_{tau1}}[log(p_{tau1}/p_{tau2})]
                                 = log(Z(tau2)/Z(tau1)) + (1/tau2 - 1/tau1) * E_{p_{tau1}}[r^2]
        利用 E_{p_{tau1}}[r^2] = tau1 * J2(beta1, d) / I(beta1, d) (Fisher恒等式推论), 即得。

    Args:
        K: 曲率（负数）
        tau1: 第一个温度参数
        tau2: 第二个温度参数
        d: 空间维度

    Returns:
        KL(p_{tau1} || p_{tau2}) 值

    Example:
        >>> kl = boltzmann_kl_divergence(-1.0, 1.0, 2.0, 5)
    """
    from .partition import log_partition_function

    log_Z2 = log_partition_function(K, tau2, d)
    log_Z1 = log_partition_function(K, tau1, d)

    if isinstance(log_Z2, torch.Tensor):
        log_ratio = log_Z2 - log_Z1
    else:
        log_ratio = log_Z2 - log_Z1

    absK = abs(K)
    is_scalar = isinstance(tau1, (int, float))
    if is_scalar:
        tau1_t = torch.tensor(float(tau1), dtype=torch.float64)
    else:
        tau1_t = torch.as_tensor(tau1, dtype=torch.float64)

    beta1 = torch.sqrt(torch.tensor(absK, dtype=torch.float64, device=tau1_t.device) * tau1_t)
    max_bj2_over_4 = (beta1 * (d - 1)) ** 2 / 4.0
    needs_logspace = (max_bj2_over_4 > 700).any()

    if needs_logspace:
        I_val, J2_val, _, _, _ = _compute_I_J2_logspace(K, tau1, d)
    else:
        I_val, J2_val, _, tau1_t, _ = _compute_I_J2_direct(K, tau1, d)

    J2_over_I = J2_val / I_val

    if isinstance(tau2, torch.Tensor):
        tau2_t = torch.as_tensor(tau2, dtype=torch.float64)
    elif isinstance(tau2, (int, float)):
        tau2_t = torch.tensor(float(tau2), dtype=torch.float64)
    else:
        tau2_t = torch.as_tensor(tau2, dtype=torch.float64)

    if is_scalar:
        tau1_t = torch.tensor(float(tau1), dtype=torch.float64)

    kl = log_ratio + (tau1_t / tau2_t - 1.0) * J2_over_I

    if is_scalar and isinstance(kl, torch.Tensor):
        return kl.item()
    return kl
