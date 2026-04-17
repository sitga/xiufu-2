import numpy as np
from scipy import stats
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

print("=" * 60)
print("文丘里管流量测量实验拟合分析")
print("=" * 60)

d1 = 50
d2 = 25
beta = d2 / d1
rho = 998.2
C_d_theory = 0.98

print("\n【1. 数据准备与基础计算】")
Q = np.arange(10, 101, 10)
A2 = np.pi * (d2 / 2) ** 2
print(f"喉口截面积 A2 = {A2:.2f} mm²")
print(f"管径比 β = {beta:.2f}")

deltaP_true = Q * C_d_theory * A2 * np.sqrt(2 * rho * (1 - beta ** 2))
deltaP_noisy = deltaP_true + np.random.normal(0, 10, size=len(Q))
Q_sqrt = np.sqrt(Q)
deltaP_linear = deltaP_noisy

print("\n前5组实验数据:")
print(f"{'流量 Q (L/min)':>15} {'压差 ΔP (kPa)':>15} {'√Q':>12}")
print("-" * 45)
for i in range(5):
    print(f"{Q[i]:>15.1f} {deltaP_noisy[i]:>15.2f} {Q_sqrt[i]:>12.4f}")

print("\n【2. 线性回归分析】")
slope, intercept, r_value, p_value, std_err = stats.linregress(deltaP_noisy, Q)
r_squared = r_value ** 2

print(f"线性回归结果:")
print(f"  斜率 k = {slope:.6f}")
print(f"  截距 b = {intercept:.6f}")
print(f"  相关系数 R² = {r_squared:.6f}")
print(f"  p 值 = {p_value:.6e}")

C_d_linear = slope / (A2 * np.sqrt(2 * rho * (1 - beta ** 2)))
print(f"\n流量系数计算:")
print(f"  线性回归得到 C_d = {C_d_linear:.4f}")
print(f"  理论值 C_d = {C_d_theory:.4f}")
print(f"  相对误差 = {abs(C_d_linear - C_d_theory) / C_d_theory * 100:.2f}%")

print("\n【3. 非线性曲线拟合】")
def venturi_model(Q, C_d):
    d1 = 50
    d2 = 25
    beta = d2 / d1
    rho = 998.2
    A2 = np.pi * (d2 / 2) ** 2
    return C_d * A2 * np.sqrt(2 * Q * rho * (1 - beta ** 2))

popt, pcov = curve_fit(venturi_model, Q, deltaP_noisy, p0=[100])
C_d_nonlinear = popt[0]

print(f"非线性拟合结果:")
print(f"  拟合得到 C_d = {C_d_nonlinear:.4f}")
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

ax1.scatter(deltaP_noisy, Q, marker='*', color='purple', s=150, label='实验测量值')
deltaP_range = np.linspace(min(deltaP_noisy), max(deltaP_noisy), 100)
Q_fit_line = slope * deltaP_range + intercept
ax1.plot(deltaP_range, Q_fit_line, 'g--', linewidth=2, label='线性拟合线')
ax1.set_xlabel('压差 ΔP (kPa)')
ax1.set_ylabel('流量 Q (L/min)')
ax1.set_title('线性拟合：ΔP 与 Q 的关系')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.scatter(deltaP_noisy, Q, marker='o', color='blue', s=80, label='实验测量值')
Q_range = np.linspace(min(Q), max(Q), 100)
deltaP_fit_curve = venturi_model(Q_range, C_d_nonlinear)
ax2.plot(deltaP_fit_curve, Q_range, 'r-', linewidth=2, label='拟合曲线')
ax2.set_xlabel('压差 ΔP (kPa)')
ax2.set_ylabel('流量 Q (L/min)')
ax2.set_title('文丘里管流量-压差特性曲线')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('venturi_flow_fit.png', dpi=300, bbox_inches='tight')
print("图片已保存为: venturi_flow_fit.png")

print("\n" + "=" * 60)
print("关键结论:")
print("=" * 60)
print(f"1. 文丘里管流量与压差呈非线性的平方根关系")
print(f"2. 线性回归得到的流量系数 C_d = {C_d_linear:.4f}")
print(f"3. 非线性拟合得到的流量系数 C_d = {C_d_nonlinear:.4f}")
print(f"4. 理论流量系数 C_d = 0.98")
print(f"5. 非线性拟合方法更符合物理模型，精度通常更高")
print("=" * 60)

plt.show()
