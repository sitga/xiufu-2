import numpy as np
from scipy import stats
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

print("=" * 60)
print("文丘里管流量测量实验拟合分析")
print("=" * 60)

d1_mm = 50
d2_mm = 25
d1 = d1_mm / 1000
d2 = d2_mm / 1000
beta = d2 / d1
rho = 998.2
C_d_theory = 0.98

print("\n【1. 数据准备与基础计算】")
print(f"管道直径 d1 = {d1_mm} mm = {d1} m")
print(f"喉口直径 d2 = {d2_mm} mm = {d2} m")

Q_L_min = np.arange(10, 101, 10)
Q = Q_L_min / 60000
A2 = np.pi * (d2 / 2) ** 2
print(f"喉口截面积 A2 = {A2:.6e} m²")
print(f"管径比 β = {beta:.4f}")

deltaP_true = (Q / (C_d_theory * A2)) ** 2 * rho * (1 - beta ** 4) / 2
deltaP_true_kPa = deltaP_true / 1000

noise_std = np.max(deltaP_true_kPa) * 0.02
np.random.seed(42)
deltaP_noisy_kPa = deltaP_true_kPa + np.random.normal(0, noise_std, size=len(Q))
deltaP_noisy = deltaP_noisy_kPa * 1000

print(f"\n噪声标准差: {noise_std:.4f} kPa (最大压差的2%)")
print(f"\n前5组实验数据:")
print(f"{'流量 Q (L/min)':>15} {'压差 ΔP (kPa)':>15} {'Q^2 (m^6/s^2)':>15}")
print("-" * 50)
for i in range(5):
    print(f"{Q_L_min[i]:>15.1f} {deltaP_noisy_kPa[i]:>15.4f} {Q[i]**2:>15.6e}")

print("\n【2. 线性回归分析】")
Q_squared = Q ** 2
slope, intercept, r_value, p_value, std_err = stats.linregress(deltaP_noisy, Q_squared)
r_squared = r_value ** 2

print(f"线性回归结果 (Q² = k·ΔP):")
print(f"  斜率 k = {slope:.10e}")
print(f"  截距 b = {intercept:.10e}")
print(f"  相关系数 R² = {r_squared:.6f}")
print(f"  p 值 = {p_value:.6e}")

C_d_linear = np.sqrt(slope * rho * (1 - beta ** 4) / (2 * A2 ** 2))
print(f"\n流量系数计算:")
print(f"  线性回归得到 C_d = {C_d_linear:.4f}")
print(f"  理论值 C_d = {C_d_theory:.4f}")
print(f"  相对误差 = {abs(C_d_linear - C_d_theory) / C_d_theory * 100:.2f}%")

print("\n【3. 非线性曲线拟合】")
def venturi_model(deltaP, C_d):
    return C_d * A2 * np.sqrt(2 * deltaP / (rho * (1 - beta ** 4)))

popt, pcov = curve_fit(venturi_model, deltaP_noisy, Q, p0=[0.98])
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

ax1.scatter(deltaP_noisy_kPa, Q_squared * 1e6, marker='*', color='purple', s=150, label='实验测量值')
deltaP_range_kPa = np.linspace(min(deltaP_noisy_kPa), max(deltaP_noisy_kPa), 100)
deltaP_range = deltaP_range_kPa * 1000
Q_squared_fit = slope * deltaP_range + intercept
ax1.plot(deltaP_range_kPa, Q_squared_fit * 1e6, 'g--', linewidth=2, label='线性拟合线')
ax1.set_xlabel('压差 ΔP (kPa)')
ax1.set_ylabel('Q^2 (x10^-6 m^6/s^2)')
ax1.set_title(f'线性拟合: Q^2 与 dP 的关系 (R^2={r_squared:.4f})')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.scatter(deltaP_noisy_kPa, Q_L_min, marker='o', color='blue', s=80, label='实验测量值')
Q_fit_L_min = venturi_model(deltaP_range, C_d_nonlinear) * 60000
ax2.plot(deltaP_range_kPa, Q_fit_L_min, 'r-', linewidth=2, label='非线性拟合曲线')
ax2.set_xlabel('压差 ΔP (kPa)')
ax2.set_ylabel('流量 Q (L/min)')
ax2.set_title(f'文丘里管流量-压差特性曲线 (C_d={C_d_nonlinear:.4f})')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('venturi_flow_fixed.png', dpi=300, bbox_inches='tight')
print("图片已保存为: venturi_flow_fixed.png")

print("\n" + "=" * 60)
print("修复前后核心参数对比")
print("=" * 60)
print(f"{'参数':<25} {'修复前':>15} {'修复后':>15}")
print("-" * 60)
print(f"{'理论 C_d':<25} {'0.98':>15} {'0.98':>15}")
print(f"{'线性回归 C_d':<25} {'负数/离谱':>15} {C_d_linear:>15.4f}")
print(f"{'线性回归 R²':<25} {'负数':>15} {r_squared:>15.6f}")
print(f"{'非线性拟合 C_d':<25} {'负数/上百':>15} {C_d_nonlinear:>15.4f}")
print(f"{'噪声标准差':<25} {'10 kPa':>15} {noise_std:>15.4f} kPa")

print("\n" + "=" * 60)
print("关键结论")
print("=" * 60)
print(f"1. 文丘里管流量与压差呈平方根关系: Q = Cd*A2*sqrt(2*dP/(rho*(1-beta^4)))")
print(f"2. 线性化后: Q^2 与 dP 呈线性关系，R^2 = {r_squared:.6f}")
print(f"3. 线性回归得到 C_d = {C_d_linear:.4f}，误差 {abs(C_d_linear - C_d_theory) / C_d_theory * 100:.2f}%")
print(f"4. 非线性拟合得到 C_d = {C_d_nonlinear:.4f}，误差 {abs(C_d_nonlinear - C_d_theory) / C_d_theory * 100:.2f}%")
print(f"5. 两种方法结果接近，均能准确估计流量系数")
print("=" * 60)

print("\n" + "=" * 60)
print("Bug修复总结")
print("=" * 60)
print("Bug 1-3: 单位制错误")
print("  - 管径从mm转换为m (x10^-3)")
print("  - 流量从L/min转换为m^3/s (/60000)")
print("  - 截面积单位从mm^2改为m^2")
print("Bug 4: 物理公式错误")
print("  - 正确公式: dP = (Q/(Cd*A2))^2 * rho * (1-beta^4)/2")
print("  - 修正beta幂次从(1-beta^2)改为(1-beta^4)")
print("Bug 5: 噪声设置不合理")
print("  - 从固定10kPa改为最大压差的2%")
print("Bug 6-7: 线性回归逻辑错误")
print("  - 因变量从Q改为Q²")
print("  - C_d计算公式修正")
print("Bug 8-9: 非线性拟合错误")
print("  - 模型函数改为正确的正向公式")
print("  - 初始值从[100]改为[0.98]")
print("Bug 10: 可视化逻辑错误")
print("  - 修正x/y轴数据对应关系")
print("=" * 60)

print("\n方法优劣分析:")
print("线性回归法优点:")
print("  - 计算简单，有解析解")
print("  - 可直接得到R²评估拟合优度")
print("  - 适合快速验证数据线性关系")
print("线性回归法缺点:")
print("  - 需要对原始公式进行线性化变换")
print("  - 变换后的误差分布可能改变")
print("非线性拟合法优点:")
print("  - 直接使用原始物理模型")
print("  - 误差分布更符合实际")
print("  - 可得到参数置信区间")
print("非线性拟合法缺点:")
print("  - 需要合理的初始值")
print("  - 可能收敛到局部最优")
print("=" * 60)

plt.show()
