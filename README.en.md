# hypboltz

**Differentiable Boltzmann Sampling Library on Hyperbolic Spaces**

**Author**: Zhitian Guan (Decationx), Xiamen University

> ⚠️ **Note**: This repository is about to go public. The GitHub URL is a placeholder and will be updated upon official release.

hypboltz is a PyTorch-based Python library that implements closed-form partition functions, conformal factor computation, differentiable reparameterized sampling, and automatic curvature estimation for Boltzmann distributions on hyperbolic spaces. It also provides three coordinate models of hyperbolic space (Poincaré ball, Klein ball, upper half-plane) and mixed-curvature product space operations. All core operations support GPU acceleration and automatic differentiation.

## Core Features

- **Closed-Form Partition Function**: Analytical expression for the partition function Z based on the erf function, supporting batch computation across arbitrary dimensions and temperature parameters
- **Conformal Factor**: Exact computation of the Fisher-Poincare conformal factor c = (4/(d*tau)) * J2/I, satisfying the Fisher identity. The generalized Fisher-Poincare isometry theorem F = c*g holds on all homogeneous spaces with irreducible isotropy representations (H^n, S^n, R^n, G/K), and breaks on mixed-curvature product spaces H^{d_H} x R^{d_E}
- **Differentiable Sampling**: Reparameterized sampling via Poincare ball exponential map, supporting backpropagation; includes importance-weighted implementation for exact Boltzmann expectations
- **Coordinate Models**: Three models of hyperbolic space — Poincaré ball, Klein ball (linear geodesics, straight lines in chart), and upper half-plane (conformal model with boundary at infinity); all connected by isometric transforms with mixed-curvature product space H^{d_H} x R^{d_E} support
- **Automatic Curvature Estimation**: Curvature parameter selection based on graph Gromov hyperbolicity and cycle density

## Installation

```bash
pip install -e .
```

Or install with development dependencies:

```bash
pip install -e ".[dev]"
```

## Quick Start

```python
import torch
from hypboltz import partition_function, conformal_factor, boltzmann_sample, estimate_curvature

# 1. Compute partition function
K = -1.0       # curvature
tau = 1.0      # temperature
d = 10         # dimension
Z = partition_function(K, tau, d)
print(f"Partition function Z = {Z}")

# 2. Compute conformal factor
c = conformal_factor(K, tau, d)
print(f"Conformal factor c = {c}")

# 3. Boltzmann sampling on hyperbolic space
x = torch.zeros(d)  # origin as reference point
y, info = boltzmann_sample(x, K, tau, c=c)
print(f"Sample: {y}")
print(f"Importance weight: {info['importance_weight']}")

# 4. Automatic curvature estimation
edge_index = torch.tensor([[0,1,1,2,2,3], [1,2,3,3,4,4]])
K_opt = estimate_curvature(edge_index, num_nodes=5)
print(f"Estimated optimal curvature: {K_opt['K_opt']}")
```

## API Documentation

### `partition.py` — Partition Function

| Function | Description |
|----------|-------------|
| `partition_function(K, tau, d)` | Partition function Z via erf closed-form solution |
| `log_partition_function(K, tau, d)` | log Z, numerically more stable |

### `conformal.py` — Conformal Factor and KL Divergence

| Function | Description |
|----------|-------------|
| `conformal_factor(K, tau, d)` | Fisher-Poincare conformal factor c |
| `fisher_conformal_factor(K, tau, d)` | Full Fisher information analysis results |
| `boltzmann_kl_divergence(K, tau1, tau2, d)` | Exact KL divergence for Boltzmann family (O(d), machine precision) |

### `sampling.py` — Sampling

| Function | Description |
|----------|-------------|
| `boltzmann_sample(x, K, tau, c)` | Differentiable reparameterized sampling + importance weighting |
| `importance_weight(y, x, K, tau, c)` | Importance weight computation |
| `approx_boltzmann_sample(x, K, tau, c)` | Approximate Boltzmann sampling (without importance weighting) |

### `models.py` — Coordinate Models

| Function | Description |
|----------|-------------|
| `poincare_to_klein(p, K)` | Poincaré ball to Klein ball coordinate transform |
| `klein_to_poincare(k, K)` | Klein ball to Poincaré ball coordinate transform |
| `klein_distance(x, y, K)` | Klein ball distance (geodesic) |
| `klein_exp_map(x, v, K)` | Klein ball exponential map |
| `klein_boltzmann_sample(x, K, tau)` | Boltzmann sampling on Klein ball |
| `klein_importance_weight(z, x, K, tau, c)` | Importance weight for Klein ball |
| `poincare_to_half_space(p, K)` | Poincaré ball to upper half-plane (Cayley transform) |
| `half_space_to_poincare(z, K)` | Upper half-plane to Poincaré ball (inverse Cayley transform) |
| `half_space_distance(z1, z2, K)` | Upper half-plane geodesic distance |
| `half_space_exp_map(x, v, K)` | Upper half-plane exponential map (via Poincaré isometry) |
| `half_space_boltzmann_sample(x, K, tau)` | Boltzmann sampling on upper half-plane |
| `half_space_importance_weight(z, x, K, tau, c)` | Importance weight for upper half-plane |
| `product_partition_function(K, tau, d_H, d_E)` | Partition function for H^{d_H} x R^{d_E} |
| `product_log_partition_function(K, tau, d_H, d_E)` | log Z for product space |
| `product_conformal_factors(K, tau, d_H, d_E)` | Conformal factors for product space |
| `product_boltzmann_sample(x_H, x_E, K, tau)` | Boltzmann sampling on product space |
| `product_boltzmann_kl_divergence(K, tau1, tau2, d_H, d_E)` | KL divergence for product space |

### `curvature.py` — Curvature Estimation

| Function | Description |
|----------|-------------|
| `estimate_curvature(edge_index, num_nodes)` | Automatic curvature estimation from graph structure |
| `gromov_hyperbolicity(edge_index, num_nodes)` | Gromov delta-hyperbolicity |
| `cycle_density(edge_index, num_nodes)` | Cycle density |

## License

This project is **dual-licensed** under the following terms. See [LICENSE](LICENSE) for details.

Copyright © 2026 Zhitian Guan (Decationx)

### Option 1: GNU General Public License v3.0 (GPL-3.0)

For **non-commercial academic research and open source projects**. Derivative works must be distributed under GPL-3.0 (copyleft).

### Option 2: Commercial License

For **proprietary/commercial use** or any use not compliant with GPL-3.0 terms. A commercial license must be purchased from the copyright holder.

**Contact / Commercial Licensing**: [3417457267@qq.com](mailto:3417457267@qq.com)

### Patent Notice

This project incorporates technology covered by a pending Chinese patent application:
- **"Differentiable Boltzmann Sampling Method and System on Hyperbolic Spaces"**
- Filing date: 2026-04-28 (Patent Pending)

Commercial use of the core technologies (including but not limited to closed-form partition functions, conformal factor computation, differentiable sampling) may be subject to patent claims.

## Citation

If you use hypboltz in your research, please cite:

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

## Related Work

This library is built upon the following important prior work:

- **Pennec (2006)**. "Intrinsic Statistics on Riemannian Manifolds." *JMIV* 25, 127-154. — Defined Riemannian Gaussian distributions, first systematic discussion of partition function computation.
- **Said, Bombrun, Berthoumieu, Manton (2017)**. "Riemannian Gaussian distributions on symmetric spaces." *IEEE TIT* 63, 6049-6061. — Confluent hypergeometric representation of partition functions on symmetric spaces including hyperbolic spaces.
- **Mathieu, Le Lan, Maddison, Tomioka, Teh (2019)**. "Continuous Hierarchical Representations with Poincaré VAE." *NeurIPS 2019*. — First to define the wrapped normal distribution on the Poincaré ball.
- **Nagano, Yamaguchi, Takahashi, Miyamoto (2019)**. "A Wrapped Normal Distribution on Hyperbolic Space for Gradient-Based Learning." *ICML 2019*. — Implemented differentiable sampling on hyperbolic spaces.
- **Ganea, Bécigneul, Hofmann (2018)**. "Hyperbolic Neural Networks." *NeurIPS 2018*. — Defined Möbius operations and exponential maps on the Poincaré ball.
- **Skopek, Bécigneul, Ganea (2020)**. "Mixed-curvature Variational Autoencoders." *ICLR 2020*. — Generalized wrapped normal to mixed-curvature product spaces.
