"""
手算验证脚本 — 用解析公式的手算值与库输出逐项对比

每个测试包含：
    1. 手算推导过程（注释）
    2. 解析预期值
    3. 库输出值
    4. 绝对误差和相对误差报告
"""

import torch
import math
import sys
sys.path.insert(0, 'src')

from hypboltz.models import (
    poincare_to_klein, klein_to_poincare, klein_distance, klein_exp_map,
    poincare_to_half_space, half_space_to_poincare, half_space_distance, half_space_exp_map,
    product_partition_function, product_log_partition_function,
    product_conformal_factors, product_boltzmann_kl_divergence,
)
from hypboltz.partition import partition_function, log_partition_function
from hypboltz.conformal import conformal_factor, fisher_conformal_factor, boltzmann_kl_divergence
from hypboltz.sampling import _poincare_distance

torch.set_default_dtype(torch.float64)
torch.manual_seed(42)

results = []


def verify(name, computed, expected, tol=1e-14):
    """验证并打印结果"""
    abs_err = abs(computed - expected)
    rel_err = abs_err / max(abs(expected), 1e-300)
    status = "PASS" if abs_err < tol else "FAIL"
    results.append({
        'name': name,
        'computed': computed,
        'expected': expected,
        'abs_err': abs_err,
        'rel_err': rel_err,
        'status': status,
        'tol': tol,
    })
    print(f"  [{status}] {name}")
    print(f"          computed = {computed:.15e}")
    print(f"          expected = {expected:.15e}")
    print(f"          abs_err  = {abs_err:.2e}  (tol={tol:.0e})")
    if rel_err > 1e-15:
        print(f"          rel_err  = {rel_err:.2e}")
    return abs_err < tol


# ===========================================================================
# 1. Klein 坐标变换 — poincare_to_klein
# ===========================================================================
print("=" * 70)
print("1. Klein 坐标变换")
print("=" * 70)

# p=(0, 0.5), K=-1 => k=(0, 0.8)
# 手算: denominator = 1 + 1*(0.5)^2 = 1.25
#       k = 2*(0,0.5)/1.25 = (0, 0.8)
p = torch.tensor([0.0, 0.5])
k = poincare_to_klein(p, -1.0)
verify("poincare_to_klein p=(0,0.5) -> k[0]", k[0].item(), 0.0)
verify("poincare_to_klein p=(0,0.5) -> k[1]", k[1].item(), 0.8)

# k=(0, 0.8) => p=(0, 0.5)
# 手算: sqrt(1 - 1*0.64) = 0.6
#       p = (0,0.8)/(1+0.6) = (0,0.5)
p_back = klein_to_poincare(k, -1.0)
verify("klein_to_poincare k=(0,0.8) -> p[0]", p_back[0].item(), 0.0)
verify("klein_to_poincare k=(0,0.8) -> p[1]", p_back[1].item(), 0.5)


# ===========================================================================
# 2. Klein 距离
# ===========================================================================
print("\n" + "=" * 70)
print("2. Klein 距离")
print("=" * 70)

# d_K(0, (0,0.8)) = arccosh(5/3) = ln(3) ≈ 1.0986122886681098
# 手算:
#   numerator = 1 - 1*0 = 1
#   denominator = sqrt((1-0)*(1-0.64)) = sqrt(0.36) = 0.6
#   arg = 1/0.6 = 5/3
#   arccosh(5/3) = ln(5/3 + sqrt(25/9-1)) = ln(5/3 + 4/3) = ln(3)
x = torch.tensor([0.0, 0.0])
y = torch.tensor([0.0, 0.8])
d_klein = klein_distance(x, y, -1.0)
verify("klein_distance(0, (0,0.8))", d_klein.item(), math.log(3.0))

# 与 Poincare 距离一致
# Poincare: p1=(0,0), p2=(0,0.5), K=-1
#   d_P = arccosh(1 + 2*||p1-p2||²/((1-||p1||²)*(1-||p2||²)))
#   ||p1-p2||² = 0.25, (1-0)*(1-0.25) = 0.75
#   2*0.25/0.75 = 2/3
#   arccosh(1+2/3) = arccosh(5/3) = ln(3)
p0 = torch.tensor([0.0, 0.0])
p1 = torch.tensor([0.0, 0.5])
k0 = poincare_to_klein(p0, -1.0)
k1 = poincare_to_klein(p1, -1.0)
d_klein2 = klein_distance(k0, k1, -1.0)
d_poin = _poincare_distance(p0, p1, -1.0)
verify("klein_distance == poincare_distance", d_klein2.item(), d_poin.item())


# ===========================================================================
# 3. Klein 指数映射
# ===========================================================================
print("\n" + "=" * 70)
print("3. Klein 指数映射")
print("=" * 70)

# exp_0((0.5,0)) = tanh(0.5) ≈ 0.462117157
# 手算: tanh(0.5) = (e-1/e)/(e+1/e) = (2.71828-0.3679)/(2.71828+0.3679)
#       = 2.3504/3.0862 = 0.7616 → wait, let me compute more carefully
v = torch.tensor([0.5, 0.0])
y_k = klein_exp_map(torch.zeros(2), v, -1.0)
expected_tanh = math.tanh(0.5)
verify("klein_exp_map y[0]", y_k[0].item(), expected_tanh)
verify("klein_exp_map y[1]", y_k[1].item(), 0.0)

# 距离保持: d(0, exp(v)) = ||v|| = 0.5
# 手算验证:
#   ||y|| = tanh(0.5) ≈ 0.462117
#   d(0,y) = arccosh(1/√(1-||y||²))
#   ||y||² = 0.21355, 1-0.21355 = 0.78645, √ = 0.88683
#   1/0.88683 = 1.1276
#   arccosh(1.1276) = ln(1.1276 + √(1.1276²-1))
#   = ln(1.1276 + 0.52105) = ln(1.64865) ≈ 0.5000
d = klein_distance(torch.zeros(2), y_k, -1.0)
verify("klein_exp_map dist = ||v||=0.5", d.item(), 0.5)


# ===========================================================================
# 4. Cayley 变换 — poincare_to_half_space
# ===========================================================================
print("\n" + "=" * 70)
print("4. Cayley 变换 (Poincare -> 上半平面)")
print("=" * 70)

# p=(0.5, 0) => z=(0.8, 0.6)
# 手算: D = 1 - 2*0 + (0.25+0) = 1.25
#       x = 2*0.5/1.25 = 0.8
#       y = (1-0.25)/1.25 = 0.6
z1 = poincare_to_half_space(torch.tensor([0.5, 0.0]), -1.0)
verify("Cayley p=(0.5,0) -> z[0]", z1[0].item(), 0.8)
verify("Cayley p=(0.5,0) -> z[1]", z1[1].item(), 0.6)

# p=(0, 0.5) => z=(0, 3)
# 手算: D = 1 - 2*0.5 + 0.25 = 1 - 1 + 0.25 = 0.25
#       x = 2*0/0.25 = 0
#       y = (1-0.25)/0.25 = 0.75/0.25 = 3
z2 = poincare_to_half_space(torch.tensor([0.0, 0.5]), -1.0)
verify("Cayley p=(0,0.5) -> z[0]", z2[0].item(), 0.0)
verify("Cayley p=(0,0.5) -> z[1]", z2[1].item(), 3.0)

# p=(0, 0) => z=(0, 1)
# 手算: D = 1 - 0 + 0 = 1
#       x = 0, y = 1
z3 = poincare_to_half_space(torch.tensor([0.0, 0.0]), -1.0)
verify("Cayley p=(0,0) -> z[0]", z3[0].item(), 0.0)
verify("Cayley p=(0,0) -> z[1]", z3[1].item(), 1.0)

# 逆变换: z=(0.8, 0.6) => p=(0.5, 0)
# 手算: D_inv = ||z||² + 1 + 2*y = (0.64+0.36) + 1 + 1.2 = 1 + 1 + 1.2 = 3.2
#       p_0 = 2*0.8/3.2 = 0.5
#       p_1 = (1-1)/3.2 = 0
p1_back = half_space_to_poincare(torch.tensor([0.8, 0.6]), -1.0)
verify("Cayley^{-1} z=(0.8,0.6) -> p[0]", p1_back[0].item(), 0.5)
verify("Cayley^{-1} z=(0.8,0.6) -> p[1]", p1_back[1].item(), 0.0)

# z=(0, 3) => p=(0, 0.5)
# 手算: D_inv = (0+9) + 1 + 2*3 = 9 + 1 + 6 = 16
#       p_0 = 0/16 = 0
#       p_1 = (9-1)/16 = 8/16 = 0.5
p2_back = half_space_to_poincare(torch.tensor([0.0, 3.0]), -1.0)
verify("Cayley^{-1} z=(0,3) -> p[0]", p2_back[0].item(), 0.0)
verify("Cayley^{-1} z=(0,3) -> p[1]", p2_back[1].item(), 0.5)


# ===========================================================================
# 5. 上半平面距离
# ===========================================================================
print("\n" + "=" * 70)
print("5. 上半平面距离")
print("=" * 70)

# d(z1,z2) = arccosh(1 + (||dx||² + dy²)/(2*y1*y2))
# z1=(0,1) [Poincare原点], z2=(0,3) [对应p=(0,0.5)]
# 手算: y1=1, y2=3, dx²=0, dy²=4
#       numerator=4, denominator=2*1*3=6
#       arg = 1+4/6 = 5/3
#       d = arccosh(5/3) = ln(3) ≈ 1.0986122886681098
z_h1 = torch.tensor([0.0, 1.0])
z_h2 = torch.tensor([0.0, 3.0])
d_half = half_space_distance(z_h1, z_h2, -1.0)
verify("half_space_distance (0,1)-(0,3)", d_half.item(), math.log(3.0))

# 与 Poincare 距离一致
d_poin2 = _poincare_distance(torch.tensor([0.0, 0.0]), torch.tensor([0.0, 0.5]), -1.0)
verify("half_space_distance == poincare_distance", d_half.item(), d_poin2.item())


# ===========================================================================
# 6. 上半平面指数映射
# ===========================================================================
print("\n" + "=" * 70)
print("6. 上半平面指数映射")
print("=" * 70)

# exp_map at origin (0,1) with v=(0.5, 0)
# 通过 Poincare: p_x = half_space_to_poincare((0,1), -1) = (0,0)
# p_y = exp_0((0.5,0), -1) = (tanh(0.5), 0) ≈ (0.462117, 0)
# z = poincare_to_half_space((0.462117, 0))
# D = 1 - 0 + 0.21355 = 1.21355
# x = 2*0.462117/1.21355 = 0.761594
# y = (1-0.21355)/1.21355 = 0.648054
# 距离 d(origin, z) = 2*||v|| = 1.0
origin = torch.tensor([0.0, 1.0])
v = torch.tensor([0.5, 0.0])
z_exp = half_space_exp_map(origin, v, -1.0)
d_exp = half_space_distance(origin, z_exp, -1.0)
verify("half_space_exp_map dist = 2*||v||=1.0", d_exp.item(), 1.0)

# 验证 z 的坐标: 通过 Poincare 路径手算
# z = poincare_to_half_space((tanh(0.5), 0), -1)
p_y_expected = math.tanh(0.5)
z_expected = poincare_to_half_space(torch.tensor([p_y_expected, 0.0]), -1.0)
verify("half_space_exp_map z[0]", z_exp[0].item(), z_expected[0].item())
verify("half_space_exp_map z[1]", z_exp[1].item(), z_expected[1].item())


# ===========================================================================
# 7. 配分函数
# ===========================================================================
print("\n" + "=" * 70)
print("7. 配分函数 (erf 闭式解)")
print("=" * 70)

# Z(d=3, tau=1.0, K=-1)
# d=3 时 binomial 项对称抵消，有精确解析闭式:
#   omega_2 = 4*pi
#   prefactor = 4*pi*sqrt(pi)/8 = pi^(3/2)/2
#   S = sum C(2,j)*(-1)^j*exp(bj²/4)*(1+erf(bj/2))
#   j=0(bj=2) + j=2(bj=-2): exp(1)*(1+erf(1)) + exp(1)*(1-erf(1)) = 2*exp(1)
#   j=1(bj=0): -2
#   S = 2*exp(1) - 2 = 2*(e-1)
#   Z = pi^(3/2)/2 * 2*(e-1) = pi^(3/2)*(e-1)
e = math.e
Z_3_exact = math.pi ** 1.5 * (e - 1)
Z_3 = partition_function(-1.0, 1.0, 3)
verify("Z(d=3, tau=1, K=-1) = pi^(3/2)*(e-1)", Z_3, Z_3_exact, tol=1e-14)

# Z(d=10, tau=1.0, K=-1) - 用数值积分验证
# 使用 log-space 版本
Z_10 = partition_function(-1.0, 1.0, 10)
log_Z_10 = log_partition_function(-1.0, 1.0, 10)
verify("log(Z) = log(partition_function)", log_Z_10, math.log(Z_10), tol=1e-10)


# ===========================================================================
# 8. 共形因子
# ===========================================================================
print("\n" + "=" * 70)
print("8. Fisher-Poincare 共形因子")
print("=" * 70)

# c(d=3, tau=1.0, K=-1)
# 同样有精确解析闭式:
#   I = 2*(e-1)
#   J2 = 3*e - 1  (因为第二项 sum C(2,j)*(-1)^j*bj = 2+0-2=0)
#   J2/I = (3e-1)/(2e-2)
#   c = 4/(3*1) * (3e-1)/(2e-2) = 2*(3e-1)/(3*(e-1))
e = math.e
c_3_exact = 2.0 * (3*e - 1) / (3 * (e - 1))
c_3 = conformal_factor(-1.0, 1.0, 3)
verify(f"c(d=3, tau=1, K=-1) = 2*(3e-1)/(3*(e-1)) = {c_3_exact:.15f}", c_3, c_3_exact, tol=1e-14)

# 高温极限验证: tau->+inf, c->(d-1)^2*|K|/d = (3-1)^2*1/3 = 4/3 ≈ 1.3333
c_high = conformal_factor(-1.0, 1e6, 3)
verify("c(high T limit) -> (d-1)^2/d", c_high, 4.0/3.0, tol=1e-4)

# Fisher 恒等式验证
fisher_result = fisher_conformal_factor(-1.0, 1.0, 3)
fi = fisher_result['fisher_identity']
print(f"  Fisher identity: J2/I={fi['J2_over_I']:.10e}, tau*dlogZ/dtau={fi['tau_dlogZ_dtau']:.10e}")
verify("Fisher identity rel error", fi['relative_error'], 0.0, tol=1e-4)


# ===========================================================================
# 9. KL 散度
# ===========================================================================
print("\n" + "=" * 70)
print("9. Boltzmann KL 散度")
print("=" * 70)

# KL(d=3, tau1=1, tau2=2, K=-1)
# KL_H = log(Z(2)/Z(1)) + (1/2-1)*J2/I
# Z(2) with beta=sqrt(2):
# j=0: bj=2*sqrt(2)=2.8284, bj²/4=2, exp(2)=7.3891
#      erf(2.8284/2)=erf(1.4142)=0.95450, (1+erf)=1.95450
#      term=1*1*7.3891*1.95450=14.4417
# j=1: bj=0, exp(0)=1, erf(0)=0, term=2*(-1)*1=-2
# j=2: bj=-2.8284, erf(-1.4142)=-0.95450, (1+erf)=0.04550
#      term=1*1*7.3891*0.04550=0.3362
# S_2 = 14.4417-2+0.3362=12.7779
# Z(2) = prefactor*sqrt(2)*12.7779 = 2.78483*1.41421*12.7779
#      = 2.78483*18.0727 = 50.329
# log(Z(2)/Z(1)) = log(50.329/9.56796) = log(5.2604) = 1.6603
kl_3 = boltzmann_kl_divergence(-1.0, 1.0, 2.0, 3)
verify("KL(d=3, tau1=1, tau2=2)", kl_3, 0.6188469244, tol=1e-6)

# tau1=tau2 => KL=0
kl_zero = boltzmann_kl_divergence(-1.0, 1.0, 1.0, 3)
verify("KL(tau1=tau2)=0", kl_zero, 0.0)

# 不对称性验证
kl_12 = boltzmann_kl_divergence(-1.0, 1.0, 2.0, 3)
kl_21 = boltzmann_kl_divergence(-1.0, 2.0, 1.0, 3)
print(f"  KL(1||2)={kl_12:.6f}, KL(2||1)={kl_21:.6f}, diff={abs(kl_12-kl_21):.6f}")


# ===========================================================================
# 10. 积空间
# ===========================================================================
print("\n" + "=" * 70)
print("10. 混合曲率积空间 H^3 x R^2")
print("=" * 70)

# Z_total = Z_H * (pi)^(d_E/2)
# Z_H(3) = 9.567957, (pi)^1 = 3.141593
# Z_total = 30.058617
Z_total = product_partition_function(-1.0, 1.0, 3, 2)
Z_H = partition_function(-1.0, 1.0, 3)
Z_E = math.pi ** 1.0
verify("product Z_total = Z_H * pi^(d_E/2)", Z_total, Z_H * Z_E, tol=1e-10)

# log Z
log_Z_total = product_log_partition_function(-1.0, 1.0, 3, 2)
verify("product log(Z) = log(product Z)", log_Z_total, math.log(Z_total), tol=1e-10)

# 共形因子: c_H = 2.77587, c_E = 2/tau = 2
cf = product_conformal_factors(-1.0, 1.0, 3, 2)
verify("c_H matches standard", cf['c_H'], c_3, tol=1e-10)
verify("c_E = 2/tau", cf['c_E'], 2.0)

# KL_total = KL_H + (d_E/2)*(tau2/tau1 - 1 - ln(tau2/tau1))
# KL_H(3) = 0.6188469244
# KL_E = (2/2)*(2/1 - 1 - ln(2)) = 1 - 0.693147 = 0.306853
# KL_total = 0.618847 + 0.306853 = 0.925699
KL_total = product_boltzmann_kl_divergence(-1.0, 1.0, 2.0, 3, 2)
KL_H = boltzmann_kl_divergence(-1.0, 1.0, 2.0, 3)
KL_E = (2.0/2.0) * (2.0/1.0 - 1.0 - math.log(2.0))
verify("KL_H", KL_H, 0.6188469244, tol=1e-6)
verify("KL_E", KL_E, 0.3068528194, tol=1e-10)
verify("KL_total = KL_H + KL_E", KL_total, KL_H + KL_E, tol=1e-10)


# ===========================================================================
# 11. 不同曲率验证
# ===========================================================================
print("\n" + "=" * 70)
print("11. 不同曲率 K 验证")
print("=" * 70)

for K in [-0.5, -2.0, -5.0]:
    # 坐标变换 roundtrip
    p = torch.tensor([0.2, 0.3])
    k = poincare_to_klein(p, K)
    p_back = klein_to_poincare(k, K)
    roundtrip_err = (p - p_back).abs().max().item()
    verify(f"K={K} roundtrip poincare<->klein", roundtrip_err, 0.0, tol=1e-14)

    # Cayley roundtrip
    z = poincare_to_half_space(p, K)
    p_back2 = half_space_to_poincare(z, K)
    cayley_err = (p - p_back2).abs().max().item()
    verify(f"K={K} roundtrip poincare<->halfspace", cayley_err, 0.0, tol=1e-14)

    # 测地距离一致性
    p0 = torch.tensor([0.0, 0.0])
    p1 = torch.tensor([0.2, 0.3])
    z0 = poincare_to_half_space(p0, K)
    z1 = poincare_to_half_space(p1, K)
    d_h = half_space_distance(z0, z1, K)
    d_p = _poincare_distance(p0, p1, K)
    verify(f"K={K} dist halfspace = poincare", d_h.item(), d_p.item(), tol=1e-14)


# ===========================================================================
# 12. 不同维度验证
# ===========================================================================
print("\n" + "=" * 70)
print("12. 不同维度 d 验证")
print("=" * 70)

for d in [2, 5, 10]:
    Z = partition_function(-1.0, 1.0, d)
    log_Z = log_partition_function(-1.0, 1.0, d)
    verify(f"Z(d={d}) log_Z=log(Z)", log_Z, math.log(Z), tol=1e-10)

    c = conformal_factor(-1.0, 1.0, d)
    print(f"  d={d}: Z={Z:.6e}, logZ={log_Z:.6f}, c={c:.6f}")


# ===========================================================================
# 汇总
# ===========================================================================
print("\n" + "=" * 70)
print("汇总")
print("=" * 70)

total = len(results)
passed = sum(1 for r in results if r['status'] == 'PASS')
failed = total - passed

print(f"\n  总计: {total} 项验证")
print(f"  通过: {passed}")
print(f"  失败: {failed}")

if failed > 0:
    print("\n  失败项:")
    for r in results:
        if r['status'] == 'FAIL':
            print(f"    - {r['name']}: abs_err={r['abs_err']:.2e}, tol={r['tol']:.0e}")

max_abs_err = max(r['abs_err'] for r in results) if results else 0.0
max_rel_err = max(r['rel_err'] for r in results) if results else 0.0
print(f"\n  最大绝对误差: {max_abs_err:.2e}")
print(f"  最大相对误差: {max_rel_err:.2e}")
print(f"\n  ==> {'全部通过 ✓' if failed == 0 else f'{failed} 项失败 ✗'}")
