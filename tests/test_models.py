"""
test_models.py — Klein 模型、上半平面模型、混合曲率积空间的单元测试

每个测试均包含手算验证值，确保数值正确性。
"""

import torch
import math
import pytest
from hypboltz.models import (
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
from hypboltz.sampling import _poincare_distance
from hypboltz import partition_function, boltzmann_kl_divergence


@pytest.fixture(autouse=True)
def _set_dtype():
    torch.set_default_dtype(torch.float64)


# ===========================================================================
# Klein 球模型
# ===========================================================================

class TestKleinCoordinateTransforms:

    def test_poincare_to_klein_hand_verification(self):
        """p=(0, 0.5), K=-1 => k=(0, 0.8)"""
        p = torch.tensor([0.0, 0.5])
        k = poincare_to_klein(p, -1.0)
        assert abs(k[0].item()) < 1e-14
        assert abs(k[1].item() - 0.8) < 1e-14

    def test_klein_to_poincare_hand_verification(self):
        """k=(0, 0.8), K=-1 => p=(0, 0.5)"""
        k = torch.tensor([0.0, 0.8])
        p = klein_to_poincare(k, -1.0)
        assert abs(p[0].item()) < 1e-14
        assert abs(p[1].item() - 0.5) < 1e-14

    def test_roundtrip_random(self):
        """1000 随机点 roundtrip 误差"""
        torch.manual_seed(42)
        p = torch.rand(1000, 5) * 0.5
        k = poincare_to_klein(p, -1.0)
        p_back = klein_to_poincare(k, -1.0)
        max_err = (p - p_back).abs().max().item()
        assert max_err < 1e-14, f"Roundtrip error too large: {max_err}"

    def test_general_curvature(self):
        """不同曲率下的 roundtrip"""
        for K in [-0.5, -2.0, -10.0]:
            # 确保 p 在所有曲率下都在 Poincare 球内 (||p|| < 1/√c)
            # K=-10.0: 1/√10 ≈ 0.316，所以用 ||p|| < 0.2
            p = torch.tensor([0.1, 0.15])
            k = poincare_to_klein(p, K)
            p_back = klein_to_poincare(k, K)
            assert (p - p_back).abs().max().item() < 1e-14

    def test_batch_shape(self):
        """批量输入测试"""
        p = torch.tensor([[0.0, 0.5], [0.3, 0.4]])
        k = poincare_to_klein(p, -1.0)
        assert k.shape == (2, 2)
        p_back = klein_to_poincare(k, -1.0)
        assert (p - p_back).abs().max().item() < 1e-14

    def test_gpu_compatibility(self):
        """GPU 兼容性测试"""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        p = torch.tensor([0.0, 0.5], device='cuda')
        k = poincare_to_klein(p, -1.0)
        assert k.device.type == 'cuda'
        p_back = klein_to_poincare(k, -1.0)
        assert p_back.device.type == 'cuda'


class TestKleinDistance:

    def test_distance_hand_verification(self):
        """d_K(0, (0,0.8)) = arccosh(5/3) = ln(3) ≈ 1.0986122887"""
        x = torch.tensor([0.0, 0.0])
        y = torch.tensor([0.0, 0.8])
        d = klein_distance(x, y, -1.0)
        expected = math.log(3.0)
        assert abs(d.item() - expected) < 1e-14

    def test_distance_matches_poincare(self):
        """Klein 距离与 Poincare 距离一致"""
        p0 = torch.tensor([0.0, 0.0])
        p1 = torch.tensor([0.0, 0.5])
        k0 = poincare_to_klein(p0, -1.0)
        k1 = poincare_to_klein(p1, -1.0)
        d_klein = klein_distance(k0, k1, -1.0)
        d_poin = _poincare_distance(p0, p1, -1.0)
        assert abs(d_klein.item() - d_poin.item()) < 1e-14

    def test_zero_distance(self):
        """相同点的距离为 0"""
        x = torch.tensor([0.3, 0.4])
        d = klein_distance(x, x, -1.0)
        assert d.item() == 0.0

    def test_symmetry(self):
        """距离对称性"""
        x = torch.tensor([0.2, 0.3])
        y = torch.tensor([0.4, 0.1])
        d1 = klein_distance(x, y, -1.0)
        d2 = klein_distance(y, x, -1.0)
        assert abs(d1.item() - d2.item()) < 1e-14

    def test_non_zero_center(self):
        """非原点距离测试"""
        x = klein_to_poincare(torch.tensor([0.2, 0.3]), -1.0)
        y = klein_to_poincare(torch.tensor([0.4, 0.1]), -1.0)
        kx = poincare_to_klein(x, -1.0)
        ky = poincare_to_klein(y, -1.0)
        d_klein = klein_distance(kx, ky, -1.0)
        d_poin = _poincare_distance(x, y, -1.0)
        assert abs(d_klein.item() - d_poin.item()) < 1e-14


class TestKleinExpMap:

    def test_exp_map_hand_verification(self):
        """exp_0((0.5,0)) = (0.46211715726, 0), d=0.5"""
        v = torch.tensor([0.5, 0.0])
        y = klein_exp_map(torch.zeros(2), v, -1.0)
        assert abs(y[0].item() - math.tanh(0.5)) < 1e-14
        assert abs(y[1].item()) < 1e-14
        d = klein_distance(torch.zeros(2), y, -1.0)
        assert abs(d.item() - 0.5) < 1e-14

    def test_exp_map_distances(self):
        """原点指数映射保持距离 d(0, exp(v)) = ||v||"""
        for norm_val in [0.1, 0.5, 0.8]:
            v = torch.tensor([norm_val, 0.0])
            y_k = klein_exp_map(torch.zeros(2), v, -1.0)
            d = klein_distance(torch.zeros(2), y_k, -1.0)
            assert abs(d.item() - norm_val) < 1e-14, f"norm={norm_val}: d={d.item()}"


class TestKleinBoltzmannSample:

    def test_sample_basic(self):
        """Klein 采样基本功能"""
        torch.manual_seed(42)
        x = torch.tensor([0.0, 0.0])
        y, info = klein_boltzmann_sample(x, -1.0, 1.0)
        assert y.shape == (2,)
        assert 'epsilon' in info
        assert 'importance_weight' in info

    def test_sample_batch(self):
        """批量采样"""
        torch.manual_seed(42)
        x = torch.zeros(10, 3)
        y, info = klein_boltzmann_sample(x, -1.0, 1.0)
        assert y.shape == (10, 3)
        assert info['importance_weight'].shape == (10,)


# ===========================================================================
# 上半平面模型
# ===========================================================================

class TestCayleyTransform:

    def test_forward_hand_verification_1(self):
        """p=(0.5, 0) => z=(0.8, 0.6)"""
        p = torch.tensor([0.5, 0.0])
        z = poincare_to_half_space(p, -1.0)
        assert abs(z[0].item() - 0.8) < 1e-14
        assert abs(z[1].item() - 0.6) < 1e-14

    def test_forward_hand_verification_2(self):
        """p=(0, 0.5) => z=(0, 3)"""
        p = torch.tensor([0.0, 0.5])
        z = poincare_to_half_space(p, -1.0)
        assert abs(z[0].item()) < 1e-14
        assert abs(z[1].item() - 3.0) < 1e-14

    def test_forward_hand_verification_3(self):
        """p=(0, 0) => z=(0, 1)"""
        p = torch.tensor([0.0, 0.0])
        z = poincare_to_half_space(p, -1.0)
        assert abs(z[0].item()) < 1e-14
        assert abs(z[1].item() - 1.0) < 1e-14

    def test_inverse_hand_verification_1(self):
        """z=(0.8, 0.6) => p=(0.5, 0)"""
        z = torch.tensor([0.8, 0.6])
        p = half_space_to_poincare(z, -1.0)
        assert abs(p[0].item() - 0.5) < 1e-14
        assert abs(p[1].item()) < 1e-14

    def test_inverse_hand_verification_2(self):
        """z=(0, 3) => p=(0, 0.5)"""
        z = torch.tensor([0.0, 3.0])
        p = half_space_to_poincare(z, -1.0)
        assert abs(p[0].item()) < 1e-14
        assert abs(p[1].item() - 0.5) < 1e-14

    def test_roundtrip_random(self):
        """1000 随机点 Cayley roundtrip 误差"""
        torch.manual_seed(42)
        p = torch.rand(1000, 3) * 0.5
        z = poincare_to_half_space(p, -1.0)
        p_back = half_space_to_poincare(z, -1.0)
        max_err = (p - p_back).abs().max().item()
        assert max_err < 1e-14, f"Roundtrip error too large: {max_err}"

    def test_general_curvature(self):
        """不同曲率下的 Cayley roundtrip"""
        for K in [-0.5, -2.0, -10.0]:
            p = torch.tensor([0.3, 0.4])
            z = poincare_to_half_space(p, K)
            p_back = half_space_to_poincare(z, K)
            assert (p - p_back).abs().max().item() < 1e-14

    def test_high_dimension(self):
        """高维上半平面"""
        p = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.15])
        for K in [-0.5, -2.0]:
            z = poincare_to_half_space(p, K)
            p_back = half_space_to_poincare(z, K)
            assert (p - p_back).abs().max().item() < 1e-14

    def test_batch_shape(self):
        """批量输入测试"""
        p = torch.tensor([[0.0, 0.5], [0.3, 0.4]])
        z = poincare_to_half_space(p, -1.0)
        assert z.shape == (2, 2)
        p_back = half_space_to_poincare(z, -1.0)
        assert (p - p_back).abs().max().item() < 1e-14

    def test_gpu_compatibility(self):
        """GPU 兼容性测试"""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        p = torch.tensor([0.5, 0.0], device='cuda')
        z = poincare_to_half_space(p, -1.0)
        assert z.device.type == 'cuda'
        p_back = half_space_to_poincare(z, -1.0)
        assert p_back.device.type == 'cuda'


class TestHalfSpaceDistance:

    def test_distance_matches_poincare(self):
        """上半平面距离与 Poincare 距离一致"""
        p0 = torch.tensor([0.0, 0.0])
        p1 = torch.tensor([0.0, 0.5])
        z0 = poincare_to_half_space(p0, -1.0)
        z1 = poincare_to_half_space(p1, -1.0)
        d_half = half_space_distance(z0, z1, -1.0)
        d_poin = _poincare_distance(p0, p1, -1.0)
        assert abs(d_half.item() - d_poin.item()) < 1e-14

    def test_zero_distance(self):
        """相同点的距离为 0"""
        z = torch.tensor([0.8, 0.6])
        d = half_space_distance(z, z, -1.0)
        assert d.item() == 0.0

    def test_symmetry(self):
        """距离对称性"""
        z1 = torch.tensor([0.8, 0.6])
        z2 = torch.tensor([0.3, 2.0])
        d1 = half_space_distance(z1, z2, -1.0)
        d2 = half_space_distance(z2, z1, -1.0)
        assert abs(d1.item() - d2.item()) < 1e-14


class TestHalfSpaceExpMap:

    def test_exp_map_basic(self):
        """上半平面原点 (0,1) 指数映射，d = 2*||v||"""
        origin = torch.tensor([0.0, 1.0])  # 对应于 Poincare 盘原点 (0,0)
        v = torch.tensor([0.5, 0.0])
        y = half_space_exp_map(origin, v, -1.0)
        assert y.shape == (2,)
        d = half_space_distance(origin, y, -1.0)
        # 庞加莱 _exp_map 约定 r = 2*||v||
        assert abs(d.item() - 1.0) < 1e-14, f"Expected 2*||v||=1.0, got {d.item()}"

    def test_exp_map_multiple_norms(self):
        """不同范数下验证距离保持 2*||v||"""
        origin = torch.tensor([0.0, 1.0])
        for norm_val in [0.1, 0.3, 0.8]:
            v = torch.tensor([norm_val, 0.0])
            y = half_space_exp_map(origin, v, -1.0)
            d = half_space_distance(origin, y, -1.0)
            assert abs(d.item() - 2.0 * norm_val) < 1e-14


class TestHalfSpaceBoltzmannSample:

    def test_sample_basic(self):
        """上半平面采样基本功能"""
        torch.manual_seed(42)
        x = torch.tensor([0.0, 0.0])
        z, info = half_space_boltzmann_sample(x, -1.0, 1.0)
        assert z.shape == (2,)
        assert z[..., -1].item() > 0  # 虚部为正
        assert 'epsilon' in info
        assert 'importance_weight' in info

    def test_sample_batch(self):
        """批量采样"""
        torch.manual_seed(42)
        x = torch.zeros(10, 3)
        z, info = half_space_boltzmann_sample(x, -1.0, 1.0)
        assert z.shape == (10, 3)
        assert (z[..., -1] > 0).all()
        assert info['importance_weight'].shape == (10,)


# ===========================================================================
# 混合曲率积空间 H^{d_H} x R^{d_E}
# ===========================================================================

class TestProductPartitionFunction:

    def test_factorization_hand_verification(self):
        """Z_total = Z_H * (pi)^(d_E/2)"""
        Z_H = partition_function(-1.0, 1.0, 3)
        Z_E = math.pi ** 1.0
        Z_total = product_partition_function(-1.0, 1.0, 3, 2)
        assert abs(Z_total - Z_H * Z_E) < 1e-10

    def test_log_partition(self):
        """log(Z_total) = log(Z_H) + (d_E/2)*log(pi*tau)"""
        log_Z = product_log_partition_function(-1.0, 1.0, 3, 2)
        expected = math.log(product_partition_function(-1.0, 1.0, 3, 2))
        assert abs(log_Z - expected) < 1e-10


class TestProductConformalFactors:

    def test_c_H_matches_hyperbolic(self):
        """c_H 与标准双曲共形因子一致"""
        from hypboltz.conformal import conformal_factor
        c_H_expected = conformal_factor(-1.0, 1.0, 3)
        cf = product_conformal_factors(-1.0, 1.0, 3, 2)
        assert abs(cf['c_H'] - c_H_expected) < 1e-10

    def test_c_E_formula(self):
        """c_E = 2/tau"""
        cf = product_conformal_factors(-1.0, 1.0, 3, 2)
        assert abs(cf['c_E'] - 2.0) < 1e-10


class TestProductBoltzmannSample:

    def test_sample_basic(self):
        """积空间采样基本功能"""
        torch.manual_seed(42)
        x_H = torch.zeros(3)
        x_E = torch.zeros(2)
        (y_H, y_E), info = product_boltzmann_sample(x_H, x_E, -1.0, 1.0)
        assert y_H.shape == (3,)
        assert y_E.shape == (2,)
        assert 'importance_weight' in info
        assert info['importance_weight'].item() > 0


class TestProductKLDivergence:

    def test_kl_hand_verification(self):
        """KL_total = KL_H + (d_E/2)*(tau2/tau1 - 1 - ln(tau2/tau1))"""
        KL_H = boltzmann_kl_divergence(-1.0, 1.0, 2.0, 3)
        KL_total = product_boltzmann_kl_divergence(-1.0, 1.0, 2.0, 3, 2)
        KL_E = (2.0/2.0) * (2.0/1.0 - 1.0 - math.log(2.0))
        assert abs(KL_H - 0.6188469244) < 1e-6
        assert abs(KL_E - 0.3068528194) < 1e-10
        assert abs(KL_total - (KL_H + KL_E)) < 1e-10

    def test_equal_temperature(self):
        """tau1=tau2 => KL=0"""
        KL = product_boltzmann_kl_divergence(-1.0, 1.0, 1.0, 3, 2)
        assert abs(KL) < 1e-14

    def test_symmetry_violation(self):
        """KL(tau1,tau2) != KL(tau2,tau1)"""
        KL_12 = product_boltzmann_kl_divergence(-1.0, 1.0, 2.0, 3, 2)
        KL_21 = product_boltzmann_kl_divergence(-1.0, 2.0, 1.0, 3, 2)
        assert KL_12 > 0
        assert KL_21 > 0
        assert abs(KL_12 - KL_21) > 1e-6  # 不对称
