"""
partition.py — 配分函数 Z 的 erf 闭式解

实现双曲空间 Boltzmann 分布配分函数的解析表达式：
    Z = omega_{d-1} * sqrt(pi * tau) / (2^d * |K|^((d-1)/2))
        * sum_{j=0}^{d-1} C(d-1,j) * (-1)^j * exp(bj^2/4) * (1 + erf(bj/2))

其中 bj = sqrt(|K| * tau) * (d-1-2j), omega_{d-1} = 2*pi^(d/2) / Gamma(d/2)

[DERIVED: from binomial expansion of sinh^{d-1} + Gaussian integral, Theorem H.22]
[REF: Gradshteyn & Ryzhik 2015, Eq. 3.322 for per-term integration]
[REF: Said et al. 2017, IEEE TIT for confluent hypergeometric representation]
[PATENT: "双曲空间Boltzmann分布可微分采样方法及系统", 申请日 2026-04-28, 联系: 3417457267@qq.com]
"""

import torch
import math
from typing import Union


def _log_f_stable(x: torch.Tensor) -> torch.Tensor:
    """
    计算 log(exp(x^2) * (1 + erf(x))) 的数值稳定版本

    对于 x >= 0: log(exp(x^2) * (1 + erf(x))) = x^2 + log(2 - erfc(x))
    对于 x < 0:  exp(x^2) * (1 + erf(x)) = exp(x^2) * erfc(-x)
                 对于 |x| < 26: 直接计算 x^2 + log(erfc(-x))
                 对于 |x| >= 26: 使用渐近展开 log(2/(sqrt(pi)*|x|))
    """
    result = torch.empty_like(x)
    pos = x >= 0
    neg = ~pos

    if pos.any():
        xp = x[pos]
        x2 = xp ** 2
        erfc_xp = torch.erfc(xp)
        result[pos] = x2 + torch.log((2.0 - erfc_xp).clamp(min=1e-300))

    if neg.any():
        xn = x[neg]
        abs_xn = -xn
        abs_x2 = abs_xn ** 2
        moderate = abs_xn < 26.0
        large = ~moderate

        if moderate.any():
            ax = abs_xn[moderate]
            ax2 = ax ** 2
            erfc_ax = torch.erfc(ax)
            result[neg] = torch.where(
                moderate,
                ax2 + torch.log(erfc_ax.clamp(min=1e-300)),
                torch.zeros_like(abs_x2),
            )

        if large.any():
            ax = abs_xn[large]
            asym = -torch.log(math.sqrt(math.pi) * ax)
            result[neg] = torch.where(
                large,
                asym,
                result[neg],
            )

        if moderate.any() and large.any():
            mod_vals = abs_x2[moderate] + torch.log(torch.erfc(abs_xn[moderate]).clamp(min=1e-300))
            large_vals = -torch.log(math.sqrt(math.pi) * abs_xn[large])
            combined = torch.empty_like(abs_x2)
            combined[moderate] = mod_vals
            combined[large] = large_vals
            result[neg] = combined
        elif moderate.any():
            result[neg] = abs_x2 + torch.log(torch.erfc(abs_xn).clamp(min=1e-300))
        elif large.any():
            result[neg] = -torch.log(math.sqrt(math.pi) * abs_xn)

    return result


def _signed_logsumexp(log_abs: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """
    带符号的 logsumexp: 计算 log(|sum(signs_i * exp(log_abs_i))|) 和符号

    Args:
        log_abs: log(|a_i|), shape (n,) or (..., n)
        signs: sign(a_i), shape same as log_abs

    Returns:
        (log_abs_result, sign_result)
    """
    pos_mask = signs > 0
    neg_mask = signs < 0

    log_abs_pos = torch.where(pos_mask, log_abs, torch.tensor(float('-inf'), dtype=log_abs.dtype, device=log_abs.device))
    log_abs_neg = torch.where(neg_mask, log_abs, torch.tensor(float('-inf'), dtype=log_abs.dtype, device=log_abs.device))

    log_sum_pos = torch.logsumexp(log_abs_pos, dim=-1)
    log_sum_neg = torch.logsumexp(log_abs_neg, dim=-1)

    result_sign = torch.where(log_sum_pos >= log_sum_neg, torch.ones_like(log_sum_pos), -torch.ones_like(log_sum_pos))

    max_log = torch.maximum(log_sum_pos, log_sum_neg)
    min_log = torch.minimum(log_sum_pos, log_sum_neg)

    log_abs_result = max_log + torch.log1p(-torch.exp(min_log - max_log).clamp(max=1.0 - 1e-15))

    return log_abs_result, result_sign


def log_partition_function(
    K: float,
    tau: Union[float, torch.Tensor],
    d: int,
) -> Union[float, torch.Tensor]:
    """
    log Z，数值稳定版本（log-space 计算，无溢出）

    log(Z) = log(omega) + 0.5*log(pi*tau) - d*log(2) - ((d-1)/2)*log(|K|)
             + log(|S|) + sign_correction

    其中 S = sum_{j=0}^{d-1} C(d-1,j) * (-1)^j * exp(bj^2/4) * (1 + erf(bj/2))

    Args:
        K: 曲率（负数）
        tau: 温度参数
        d: 空间维度

    Returns:
        log Z 值
    """
    absK = abs(K)
    omega = 2.0 * math.pi ** (d / 2.0) / math.gamma(d / 2.0)
    log_prefactor = math.log(omega) + 0.5 * math.log(math.pi) - d * math.log(2.0) - ((d - 1) / 2.0) * math.log(absK)

    is_scalar = isinstance(tau, (int, float))
    if is_scalar:
        tau_t = torch.tensor(float(tau), dtype=torch.float64)
    else:
        tau_t = torch.as_tensor(tau, dtype=torch.float64)

    beta = torch.sqrt(torch.tensor(absK, dtype=torch.float64, device=tau_t.device) * tau_t)

    n_terms = d
    log_abs_terms = []
    sign_terms = []

    for j in range(n_terms):
        bj = beta * (d - 1 - 2 * j)
        half_bj = bj / 2.0
        binom = math.comb(d - 1, j)
        sign = (-1) ** j

        log_f = _log_f_stable(half_bj)
        log_abs_term = math.log(binom) + log_f

        log_abs_terms.append(log_abs_term)
        sign_terms.append(sign)

    log_abs_stack = torch.stack(log_abs_terms, dim=-1)
    sign_stack = torch.tensor(sign_terms, dtype=torch.float64, device=tau_t.device)
    sign_stack = sign_stack.expand_as(log_abs_stack)

    log_abs_S, sign_S = _signed_logsumexp(log_abs_stack, sign_stack)

    log_Z = log_prefactor + 0.5 * torch.log(tau_t) + log_abs_S

    if is_scalar:
        val = log_Z.item()
        if sign_S.item() < 0:
            return float('nan')
        return val
    return log_Z


def partition_function(
    K: float,
    tau: Union[float, torch.Tensor],
    d: int,
) -> Union[float, torch.Tensor]:
    """
    计算双曲空间 Boltzmann 分布的配分函数 Z（erf 闭式解）

    Z = omega_{d-1} * sqrt(pi * tau) / (2^d * |K|^((d-1)/2))
        * sum_{j=0}^{d-1} C(d-1,j) * (-1)^j * exp(bj^2/4) * (1 + erf(bj/2))

    其中 bj = sqrt(|K| * tau) * (d-1-2j), omega_{d-1} = 2*pi^(d/2) / Gamma(d/2)

    对于大 tau 值，内部使用 log-space 计算以避免溢出。

    Args:
        K: 曲率（负数），如 K=-1
        tau: 温度参数，float 或 torch.Tensor
        d: 空间维度

    Returns:
        Z: 配分函数值，与 tau 同类型

    Example:
        >>> Z = partition_function(-1, 1.0, 10)
        >>> Z_tensor = partition_function(-1, torch.tensor([0.1, 1.0, 5.0]), 10)
    """
    absK = abs(K)
    omega = 2.0 * math.pi ** (d / 2.0) / math.gamma(d / 2.0)
    prefactor = omega * math.sqrt(math.pi) / (2 ** d * absK ** ((d - 1) / 2.0))

    is_scalar = isinstance(tau, (int, float))
    if is_scalar:
        tau_t = torch.tensor(float(tau), dtype=torch.float64)
    else:
        tau_t = torch.as_tensor(tau, dtype=torch.float64)

    beta = torch.sqrt(torch.tensor(absK, dtype=torch.float64, device=tau_t.device) * tau_t)

    max_bj2_over_4 = (beta * (d - 1)) ** 2 / 4.0
    needs_logspace = (max_bj2_over_4 > 500).any()

    if needs_logspace:
        log_Z = log_partition_function(K, tau, d)
        if isinstance(log_Z, torch.Tensor):
            return torch.exp(log_Z.clamp(max=700.0))
        if not math.isfinite(log_Z) or log_Z > 700.0:
            return float('inf')
        return math.exp(log_Z)

    S = torch.zeros_like(tau_t)
    for j in range(d):
        bj = beta * (d - 1 - 2 * j)
        binom = math.comb(d - 1, j)
        sign = (-1) ** j
        term = binom * sign * torch.exp(bj ** 2 / 4.0) * (1.0 + torch.erf(bj / 2.0))
        S = S + term

    Z = prefactor * torch.sqrt(tau_t) * S

    if is_scalar:
        val = Z.item()
        if not math.isfinite(val):
            return float('inf')
        return val
    return torch.where(torch.isfinite(Z), Z, torch.tensor(float('inf'), dtype=Z.dtype))
