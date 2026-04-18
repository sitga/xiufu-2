import numpy as np
from scipy import stats
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

print("=" * 60)
print("文丘里管流量测量实验拟合分析")
print("=" * 60)

d1 = 50 / 1000
d2 = 25 / 1000
beta = d2 / d1
rho = 998.2
C_d_theory = 0.98

print("\n【1. 数据准备与基础计算】")
Q_Lmin = np.arange(10, 101, 10)
Q = Q_Lmin / 60 / 1000
A2 = np.pi * (d2 / 2) ** 2
print(f"喉口截面积 A2 = {A2:.8f} m²")
print(f"管径比 β = {beta:.2f}")

deltaP_true_Pa = (Q ** 2) * rho * (1 - beta ** 4) / (2 * (C_d_theory ** 2) * (A2 ** 2))
deltaP_true = deltaP_true_Pa / 1000

max_deltaP = np.max(deltaP_true)
noise_std = max_deltaP * 0.02
deltaP_noisy = deltaP_true + np.random.normal(0, noise_std, size=len(Q))
deltaP_noisy = np.maximum(deltaP_noisy, 0.01)
deltaP_noisy_Pa = deltaP_noisy * 1000

Q_squared = Q ** 2
deltaP_linear = deltaP_noisy

print(f"\n噪声标准差 = {noise_std:.3f} kPa (最大压差的2%)")
print("\n前5组实验数据:")
print(f"{'流量 Q (L/min)':>15} {'压差 ΔP (kPa)':>15} {'Q² (m⁶/s²)':>18}")
print("-" * 52)
for i in range(5):
    print(f"{Q_Lmin[i]:>15.1f} {deltaP_noisy[i]:>15.2f} {Q_squared[i]:>18.9f}")

print("\n【2. 线性回归分析】")
slope, intercept, r_value, p_value, std_err = stats.linregress(deltaP_noisy_Pa, Q_squared)
r_squared = r_value ** 2

print(f"线性回归结果:")
print(f"  斜率 k = {slope:.12e}")
print(f"  截距 b = {intercept:.12e}")
print(f"  相关系数 R² = {r_squared:.6f}")
print(f"  p 值 = {p_value:.6e}")

C_d_linear = np.sqrt(slope * rho * (1 - beta ** 4) / (2 * (A2 ** 2)))
print(f"\n流量系数计算:")
print(f"  线性回归得到 C_d = {C_d_linear:.4f}")
print(f"  理论值 C_d = {C_d_theory:.4f}")
print(f"  相对误差 = {abs(C_d_linear - C_d_theory) / C_d_theory * 100:.2f}%")

print("\n【3. 非线性曲线拟合】")
def venturi_model(deltaP_kPa, C_d):
    d1 = 50 / 1000
    d2 = 25 / 1000
    beta = d2 / d1
    rho = 998.2
    A2 = np.pi * (d2 / 2) ** 2
    deltaP_Pa = deltaP_kPa * 1000
    Q_m3s = C_d * A2 * np.sqrt(2 * deltaP_Pa / (rho * (1 - beta ** 4)))
    Q_Lmin = Q_m3s * 60 * 1000
    return Q_Lmin

popt, pcov = curve_fit(venturi_model, deltaP_noisy, Q_Lmin, p0=[0.98])
C_d_nonlinear = popt[0]
perr = np.sqrt(np.diag(pcov))

print(f"非线性拟合结果:")
print(f"  拟合得到 C_d = {C_d_nonlinear:.4f} ± {perr[0]:.4f}")
print(f"  理论值 C_d = {C_d_theory:.4f}")
print(f"  相对误差 = {abs(C_d_nonlinear - C_d_theory) / C_d_theory * 100:.2f}%")

print("\n方法对比分析:")
print(f"  线性回归法 C_d 误差: {abs(C_d_linear - C_d_theory) / C_d_theory * 100:.2f}%")
print(f"  非线性拟合法 C_d 误差: {abs(C_d_nonlinear - C_d_theory) / C_d_theory * 100:.2f}%")
print(f"  两种方法 C_d 差值: {abs(C_d_linear - C_d_nonlinear):.6f}")

print("\n【4. 数据可视化】")
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

ax1.scatter(deltaP_noisy, Q_Lmin ** 2, marker='*', color='purple', s=150, label='实验测量值')
deltaP_range = np.linspace(min(deltaP_noisy), max(deltaP_noisy), 100)
Q_squared_fit = slope * deltaP_range * 1000 + intercept
Q_Lmin_squared_fit = Q_squared_fit * (60 * 1000) ** 2
ax1.plot(deltaP_range, Q_Lmin_squared_fit, 'g--', linewidth=2, label=f'线性拟合线 (R²={r_squared:.4f})')
ax1.set_xlabel('压差 ΔP (kPa)')
ax1.set_ylabel('流量平方 Q^2 (L^2/min^2)')
ax1.set_title(f'线性拟合：ΔP 与 Q^2 的关系\nC_d = {C_d_linear:.4f}')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.scatter(deltaP_noisy, Q_Lmin, marker='o', color='blue', s=80, label='实验测量值')
deltaP_range_fine = np.linspace(min(deltaP_noisy), max(deltaP_noisy), 100)
Q_fit_curve = venturi_model(deltaP_range_fine, C_d_nonlinear)
ax2.plot(deltaP_range_fine, Q_fit_curve, 'r-', linewidth=2, label=f'拟合曲线 (C_d={C_d_nonlinear:.4f})')
ax2.set_xlabel('压差 ΔP (kPa)')
ax2.set_ylabel('流量 Q (L/min)')
ax2.set_title(f'文丘里管流量-压差特性曲线\n理论值 C_d = {C_d_theory:.4f}')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('venturi_flow_fixed.png', dpi=300, bbox_inches='tight')
print("图片已保存为: venturi_flow_fixed.png")

print("\n" + "=" * 60)
print("关键结论:")
print("=" * 60)
print(f"1. 文丘里管流量与压差呈非线性的平方根关系")
print(f"2. 流量100L/min时理论压差 ≈ {deltaP_true[-1]:.2f} kPa (符合工程实际约5kPa)")
print(f"3. 线性回归相关系数 R² = {r_squared:.6f} (接近1，拟合有效)")
print(f"4. 线性回归得到的流量系数 C_d = {C_d_linear:.4f}")
print(f"5. 非线性拟合得到的流量系数 C_d = {C_d_nonlinear:.4f}")
print(f"6. 理论流量系数 C_d = 0.98")
print(f"7. 两种方法均能准确得到 C_d，非线性拟合物理意义更明确")
print("=" * 60)

print("\n" + "=" * 60)
print("Bug修复总结:")
print("=" * 60)
print("1. 单位制修复: 管径mm→m, 流量L/min→m³/s, 压差kPa→Pa")
print("2. 公式修复: 由Q推导ΔP的正确公式, β的幂次从2改为4")
print("3. 线性化修复: Q²与ΔP线性, 而非Q与ΔP")
print("4. 噪声修复: 从±10kPa改为最大压差的2%")
print("5. 拟合修复: 正确的模型函数, 初始值改为0.98")
print("6. 可视化修复: 修正坐标对应关系")
print("=" * 60)

plt.show()
