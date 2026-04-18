import numpy as np
from scipy import stats
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

print("=" * 60)
print("文丘里管流量测量实验拟合分析")
print("=" * 60)

# 物理参数设置（统一使用国际单位制 SI）
d1 = 0.050  # 主管直径，单位：m（50 mm）
d2 = 0.025  # 喉口直径，单位：m（25 mm）
beta = d2 / d1  # 管径比
rho = 998.2  # 水的密度，单位：kg/m³
C_d_theory = 0.98  # 理论流量系数

print("\n【1. 数据准备与基础计算】")
# 流量范围：10~100 L/min，转换为 m³/s
Q_L_min = np.arange(10, 101, 10)  # 流量，单位：L/min
Q = Q_L_min * 1e-3 / 60  # 转换为 m³/s

# 喉口截面积，单位：m²
A2 = np.pi * (d2 / 2) ** 2

print(f"主管直径 d1 = {d1*1000:.0f} mm")
print(f"喉口直径 d2 = {d2*1000:.0f} mm")
print(f"喉口截面积 A2 = {A2:.6f} m² = {A2*1e6:.2f} mm²")
print(f"管径比 β = {beta:.2f}")
print(f"β⁴ = {beta**4:.4f}")

# 根据文丘里管流量公式 Q = C_d * A2 * sqrt(2*ΔP/(ρ*(1-β⁴)))
# 反推压差 ΔP = (ρ*(1-β⁴)/2) * (Q/(C_d*A2))²
# 单位：ΔP 为 Pa
deltaP_true = (rho * (1 - beta**4) / 2) * (Q / (C_d_theory * A2)) ** 2

# 噪声设置：最大压差的约 2%
noise_std = np.max(deltaP_true) * 0.02  # 约 2% 的噪声水平
deltaP_noisy = deltaP_true + np.random.normal(0, noise_std, size=len(Q))

# 确保压差不为负（物理约束）
deltaP_noisy = np.maximum(deltaP_noisy, 0.1)

# 线性化：Q² 与 ΔP 呈线性关系
Q_squared = Q ** 2

print(f"\n流量范围: {Q_L_min[0]:.0f} ~ {Q_L_min[-1]:.0f} L/min")
print(f"对应压差范围: {np.min(deltaP_true)/1000:.2f} ~ {np.max(deltaP_true)/1000:.2f} kPa")
print(f"噪声标准差: {noise_std/1000:.3f} kPa (约最大压差的 {noise_std/np.max(deltaP_true)*100:.1f}%)")

print("\n前5组实验数据:")
print(f"{'流量 Q (L/min)':>15} {'压差 ΔP (kPa)':>15} {'Q² (m⁶/s²)':>15}")
print("-" * 50)
for i in range(5):
    print(f"{Q_L_min[i]:>15.1f} {deltaP_noisy[i]/1000:>15.2f} {Q_squared[i]:>15.6e}")

print("\n【2. 线性回归分析】")
# 线性回归：Q² 对 ΔP 回归（Q² = k * ΔP，理论上截距为0）
# 自变量：ΔP，因变量：Q²
slope, intercept, r_value, p_value, std_err = stats.linregress(deltaP_noisy, Q_squared)
r_squared = r_value ** 2

print(f"线性回归结果 (Q² vs ΔP):")
print(f"  斜率 k = {slope:.6e}")
print(f"  截距 b = {intercept:.6e}")
print(f"  相关系数 R² = {r_squared:.6f}")
print(f"  p 值 = {p_value:.6e}")

# 由斜率计算 C_d：k = (C_d*A2)² * 2/(ρ*(1-β⁴))
# 因此 C_d = sqrt(k * ρ * (1-β⁴) / 2) / A2
C_d_linear = np.sqrt(slope * rho * (1 - beta**4) / 2) / A2

print(f"\n流量系数计算:")
print(f"  线性回归得到 C_d = {C_d_linear:.4f}")
print(f"  理论值 C_d = {C_d_theory:.4f}")
print(f"  相对误差 = {abs(C_d_linear - C_d_theory) / C_d_theory * 100:.2f}%")

print("\n【3. 非线性曲线拟合】")
# 非线性拟合模型：ΔP = f(Q) = (ρ*(1-β⁴)/2) * (Q/(C_d*A2))²
def venturi_model(Q, C_d):
    d1 = 0.050
    d2 = 0.025
    beta = d2 / d1
    rho = 998.2
    A2 = np.pi * (d2 / 2) ** 2
    return (rho * (1 - beta**4) / 2) * (Q / (C_d * A2)) ** 2

# 初始值设置为接近理论值 0.98
popt, pcov = curve_fit(venturi_model, Q, deltaP_noisy, p0=[0.95])
C_d_nonlinear = popt[0]
param_error = np.sqrt(pcov[0, 0])

print(f"非线性拟合结果:")
print(f"  拟合得到 C_d = {C_d_nonlinear:.4f}")
print(f"  参数标准差 = {param_error:.6f}")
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

# 图1：线性拟合 Q² vs ΔP
ax1.scatter(deltaP_noisy/1000, Q_squared, marker='*', color='purple', s=150, label='实验测量值')
deltaP_range = np.linspace(min(deltaP_noisy), max(deltaP_noisy), 100)
Q_squared_fit = slope * deltaP_range + intercept
ax1.plot(deltaP_range/1000, Q_squared_fit, 'g--', linewidth=2, label='线性拟合线')
ax1.set_xlabel('压差 ΔP (kPa)')
ax1.set_ylabel('Q² (m⁶/s²)')
ax1.set_title(f'线性拟合：Q² 与 ΔP 的关系 (R²={r_squared:.4f})')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 图2：非线性拟合 Q vs ΔP
ax2.scatter(deltaP_noisy/1000, Q_L_min, marker='o', color='blue', s=80, label='实验测量值')
# 生成拟合曲线
Q_range = np.linspace(min(Q), max(Q), 100)
deltaP_fit_curve = venturi_model(Q_range, C_d_nonlinear)
Q_range_L_min = Q_range * 60 / 1e-3  # 转换回 L/min 用于绘图
ax2.plot(deltaP_fit_curve/1000, Q_range_L_min, 'r-', linewidth=2, 
         label=f'非线性拟合 (C_d={C_d_nonlinear:.3f})')
ax2.set_xlabel('压差 ΔP (kPa)')
ax2.set_ylabel('流量 Q (L/min)')
ax2.set_title('文丘里管流量-压差特性曲线')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('venturi_flow_fixed.png', dpi=300, bbox_inches='tight')
print("图片已保存为: venturi_flow_fixed.png")

print("\n" + "=" * 60)
print("关键结论:")
print("=" * 60)
print(f"1. 文丘里管流量与压差呈非线性的平方根关系: Q ∝ √ΔP")
print(f"2. 线性化后 Q² 与 ΔP 呈线性关系，R² = {r_squared:.4f}")
print(f"3. 线性回归得到的流量系数 C_d = {C_d_linear:.4f}")
print(f"4. 非线性拟合得到的流量系数 C_d = {C_d_nonlinear:.4f}")
print(f"5. 理论流量系数 C_d = {C_d_theory:.4f}")
print(f"6. 两种方法均能有效拟合，非线性拟合更符合物理模型本质")
print("=" * 60)

plt.show()
