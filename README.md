# hypboltz

**双曲空间 Boltzmann 分布的可微分采样库**

**作者**: 关志田 (Decationx)，厦门大学

> ⚠️ **注意**: 本仓库即将公开，GitHub URL 暂为占位符。正式公开后更新。

hypboltz 是一个基于 PyTorch 的 Python 库，实现了双曲空间上 Boltzmann 分布的配分函数闭式解、共形因子计算、可微分重参数化采样以及曲率自动估计。同时提供了双曲空间的三种坐标模型（Poincaré 球、Klein 球、上半平面）和混合曲率积空间操作。所有核心运算均支持 GPU 加速和自动微分。

## 核心特性

- **配分函数闭式解**：基于 erf 函数的配分函数 Z 的解析表达式，支持任意维度和温度参数的 batch 计算
- **共形因子**：Fisher-Poincare 共形因子 c = (4/(d*tau)) * J2/I 的精确计算，满足 Fisher 恒等式。广义 Fisher-Poincare 等距定理 F = c*g 在所有迷向群表示不可约的齐性空间上成立（H^n, S^n, R^n, G/K），在混合曲率积空间 H^{d_H} x R^{d_E} 上破缺
- **可微分采样**：基于 Poincare 球指数映射的重参数化采样，支持反向传播；附带重要性加权实现精确 Boltzmann 期望
- **坐标模型**：双曲空间的三种模型——Poincaré 球、Klein 球（线性测地线，图表中为直线）、上半平面（带无穷远边界的共形模型）；三者通过等距变换相连，支持混合曲率积空间 H^{d_H} x R^{d_E}
- **曲率自动估计**：基于图 Gromov 双曲性和环密度的曲率参数自动选择

## 安装

```bash
pip install -e .
```

或安装开发依赖：

```bash
pip install -e ".[dev]"
```

## 快速开始

```python
import torch
from hypboltz import partition_function, conformal_factor, boltzmann_sample, estimate_curvature

# 1. 计算配分函数
K = -1.0       # 曲率
tau = 1.0      # 温度
d = 10         # 维度
Z = partition_function(K, tau, d)
print(f"配分函数 Z = {Z}")

# 2. 计算共形因子
c = conformal_factor(K, tau, d)
print(f"共形因子 c = {c}")

# 3. 双曲空间 Boltzmann 采样
x = torch.zeros(d)  # 原点作为基准点
y, info = boltzmann_sample(x, K, tau, c=c)
print(f"采样点: {y}")
print(f"重要性权重: {info['importance_weight']}")

# 4. 自动估计曲率
edge_index = torch.tensor([[0,1,1,2,2,3], [1,2,3,3,4,4]])
K_opt = estimate_curvature(edge_index, num_nodes=5)
print(f"估计的最优曲率: {K_opt['K_opt']}")
```

## API 文档

### `partition.py` — 配分函数

| 函数 | 说明 |
|------|------|
| `partition_function(K, tau, d)` | 配分函数 Z 的 erf 闭式解 |
| `log_partition_function(K, tau, d)` | log Z，数值更稳定 |

### `conformal.py` — 共形因子与 KL 散度

| 函数 | 说明 |
|------|------|
| `conformal_factor(K, tau, d)` | Fisher-Poincare 共形因子 c |
| `fisher_conformal_factor(K, tau, d)` | 完整 Fisher 信息分析结果 |
| `boltzmann_kl_divergence(K, tau1, tau2, d)` | Boltzmann 分布族精确 KL 散度（O(d)，机器精度） |

### `sampling.py` — 采样

| 函数 | 说明 |
|------|------|
| `boltzmann_sample(x, K, tau, c)` | 可微分重参数化采样 + 重要性加权 |
| `importance_weight(y, x, K, tau, c)` | 重要性权重计算 |
| `approx_boltzmann_sample(x, K, tau, c)` | 近似 Boltzmann 采样（无重要性加权） |

### `models.py` — 坐标模型

| 函数 | 说明 |
|------|------|
| `poincare_to_klein(p, K)` | Poincaré 球到 Klein 球坐标变换 |
| `klein_to_poincare(k, K)` | Klein 球到 Poincaré 球坐标变换 |
| `klein_distance(x, y, K)` | Klein 球测地距离 |
| `klein_exp_map(x, v, K)` | Klein 球指数映射 |
| `klein_boltzmann_sample(x, K, tau)` | Klein 球 Boltzmann 采样 |
| `klein_importance_weight(z, x, K, tau, c)` | Klein 球重要性权重 |
| `poincare_to_half_space(p, K)` | Poincaré 球到上半平面（Cayley 变换） |
| `half_space_to_poincare(z, K)` | 上半平面到 Poincaré 球（Cayley 逆变换） |
| `half_space_distance(z1, z2, K)` | 上半平面测地距离 |
| `half_space_exp_map(x, v, K)` | 上半平面指数映射（通过 Poincaré 等距） |
| `half_space_boltzmann_sample(x, K, tau)` | 上半平面 Boltzmann 采样 |
| `half_space_importance_weight(z, x, K, tau, c)` | 上半平面重要性权重 |
| `product_partition_function(K, tau, d_H, d_E)` | H^{d_H} x R^{d_E} 配分函数 |
| `product_log_partition_function(K, tau, d_H, d_E)` | 积空间 log Z |
| `product_conformal_factors(K, tau, d_H, d_E)` | 积空间共形因子 |
| `product_boltzmann_sample(x_H, x_E, K, tau)` | 积空间 Boltzmann 采样 |
| `product_boltzmann_kl_divergence(K, tau1, tau2, d_H, d_E)` | 积空间 KL 散度 |

### `curvature.py` — 曲率估计

| 函数 | 说明 |
|------|------|
| `estimate_curvature(edge_index, num_nodes)` | 基于图结构的曲率自动估计 |
| `gromov_hyperbolicity(edge_index, num_nodes)` | Gromov delta-双曲性 |
| `cycle_density(edge_index, num_nodes)` | 环密度 |

## 许可证

本项目采用**双许可证模式**，详见 [LICENSE](LICENSE)。

版权所有 © 2026 关志田 (Decationx)

### 选项一：GNU General Public License v3.0 (GPL-3.0)

适用于**非商业性学术研究和开源项目**。使用 hypboltz 的衍生作品必须同样采用 GPL-3.0 协议开源（开源传染）。

### 选项二：商业许可证

适用于**商业闭源使用**或任何不符合 GPL-3.0 条款的使用方式。需向版权所有者购买商业许可。

**联系/商业许可**: [3417457267@qq.com](mailto:3417457267@qq.com)

### 专利说明

本项目包含已申请中国发明专利的技术：
- **"双曲空间Boltzmann分布可微分采样方法及系统"**
- 申请日：2026-04-28（专利申请中）

商业使用本项目的核心技术（包括但不限于配分函数闭式解、共形因子计算、可微分采样）可能涉及该专利的权利主张。

## 引用

如果您在研究中使用了 hypboltz，请引用：

```bibtex
@article{hypboltz2026,
  title   = {Differentiable Boltzmann Sampling on Hyperbolic Spaces
             with Closed-Form Partition Functions},
  author  = {Z. Guan and Decationx},
  journal = {arXiv preprint},
  year    = {2026},
  note    = {Available at \url{https://github.com/Decationx/hypboltz}}
}
```

## 相关工作

本库的构建基于以下重要先验工作：

- **Pennec (2006)**. "Intrinsic Statistics on Riemannian Manifolds." *JMIV* 25, 127-154. — 定义了黎曼高斯分布，首次系统讨论了配分函数的计算问题。
- **Said, Bombrun, Berthoumieu, Manton (2017)**. "Riemannian Gaussian distributions on symmetric spaces." *IEEE TIT* 63, 6049-6061. — 给出了对称空间（包括双曲空间）上配分函数的合流超几何函数表示。
- **Mathieu, Le Lan, Maddison, Tomioka, Teh (2019)**. "Continuous Hierarchical Representations with Poincaré VAE." *NeurIPS 2019*. — 首次定义了 Poincaré 球上的 wrapped normal 分布。
- **Nagano, Yamaguchi, Takahashi, Miyamoto (2019)**. "A Wrapped Normal Distribution on Hyperbolic Space for Gradient-Based Learning." *ICML 2019*. — 实现了双曲空间上的可微分采样。
- **Ganea, Bécigneul, Hofmann (2018)**. "Hyperbolic Neural Networks." *NeurIPS 2018*. — 定义了 Poincaré 球上的 Möbius 运算和指数映射。
- **Skopek, Bécigneul, Ganea (2020)**. "Mixed-curvature Variational Autoencoders." *ICLR 2020*. — 将 wrapped normal 推广到混合曲率积空间。
