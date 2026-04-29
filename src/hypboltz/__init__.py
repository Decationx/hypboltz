"""
hypboltz — 双曲空间 Boltzmann 分布的可微分采样库

提供配分函数闭式解、共形因子、Boltzmann分布族精确KL散度、可微分重参数化采样和曲率自动估计。

基于中国发明专利"双曲空间Boltzmann分布可微分采样方法及系统"（申请号 2026XXXXXX.X，申请日 2026-04-28）。
联系/商业许可: 3417457267@qq.com
"""

from .partition import partition_function, log_partition_function
from .conformal import conformal_factor, fisher_conformal_factor, boltzmann_kl_divergence
from .sampling import boltzmann_sample, importance_weight, approx_boltzmann_sample
from .curvature import estimate_curvature, gromov_hyperbolicity, cycle_density
from .models import (
    poincare_to_klein,
    klein_to_poincare,
    klein_distance,
    klein_exp_map,
    klein_boltzmann_sample,
    klein_importance_weight,
    poincare_to_half_space,
    half_space_to_poincare,
    half_space_distance,
    half_space_exp_map,
    half_space_boltzmann_sample,
    half_space_importance_weight,
    product_partition_function,
    product_log_partition_function,
    product_conformal_factors,
    product_boltzmann_sample,
    product_boltzmann_kl_divergence,
)

__version__ = "0.1.1"
__all__ = [
    "partition_function",
    "log_partition_function",
    "conformal_factor",
    "fisher_conformal_factor",
    "boltzmann_kl_divergence",
    "boltzmann_sample",
    "importance_weight",
    "approx_boltzmann_sample",
    "estimate_curvature",
    "gromov_hyperbolicity",
    "cycle_density",
    "poincare_to_klein",
    "klein_to_poincare",
    "klein_distance",
    "klein_exp_map",
    "klein_boltzmann_sample",
    "klein_importance_weight",
    "poincare_to_half_space",
    "half_space_to_poincare",
    "half_space_distance",
    "half_space_exp_map",
    "half_space_boltzmann_sample",
    "half_space_importance_weight",
    "product_partition_function",
    "product_log_partition_function",
    "product_conformal_factors",
    "product_boltzmann_sample",
    "product_boltzmann_kl_divergence",
]
