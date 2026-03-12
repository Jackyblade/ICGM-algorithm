# -*- coding: utf-8 -*-
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Wedge
from mpl_toolkits.mplot3d import Axes3D

# ======================
# 参数
# ======================
Delta = 0.5
beta = 1e-4
delta = 0.5
eps = 1e-6
max_iter = 100
max_backtrack = 50
sub_tol = 1e-12
tol_tangent = 1e-10

# ======================
# 你的具体数据
# F(x)=Ax
# ======================
A = np.array([
    [1.0, 0.0, 0.0],
    [0.0, np.sqrt(2)/2, -np.sqrt(2)/2],
    [0.0, np.sqrt(2)/2,  np.sqrt(2)/2]
], dtype=float)

x0 = np.array([0.0, 0.0, 1.0], dtype=float)
y0 = A @ x0   # 已经在 S^2 上

# ======================
# T_{y0}S^2 的一组标准正交基
# y0=(0,-sqrt(2)/2,sqrt(2)/2)^T
# 可取：
# e1=(1,0,0)^T
# e2=(0,1/sqrt(2),1/sqrt(2))^T
# ======================
e1 = np.array([1.0, 0.0, 0.0], dtype=float)
e2 = np.array([0.0, 1/np.sqrt(2), 1/np.sqrt(2)], dtype=float)
B = np.column_stack([e1, e2])   # 3x2

# ======================
# 几何函数
# ======================
def exp_map_s2(y, v):
    nv = np.linalg.norm(v)
    if nv < 1e-14:
        return y.copy()
    return np.cos(nv) * y + np.sin(nv) * (v / nv)

def from_coords(c):
    """二维切空间坐标 -> 三维切向量"""
    return B @ c

def to_coords(v):
    """三维切向量 -> 二维切空间坐标"""
    return B.T @ v

def is_in_tangent_space(v3d, y, tol=1e-10):
    """检查 v 是否属于 T_y S^2，即 y^T v = 0"""
    return abs(np.dot(y, v3d)) <= tol

# ======================
# 锥与定向距离
# C = 第一象限
# ======================
def cone_contains(c, tol=1e-12):
    return c[0] >= -tol and c[1] >= -tol

def phi_C(w):
    """
    定向距离函数
    w 为二维坐标
    """
    proj_minus_C = np.minimum(w, 0.0)
    d_minus = np.linalg.norm(w - proj_minus_C)

    if w[0] <= 0.0 and w[1] <= 0.0:
        d_comp = min(abs(w[0]), abs(w[1]))
    else:
        d_comp = 0.0

    return d_minus - d_comp

def subgrad_phi(w):
    """
    phi_C 的一个子梯度（对 w）
    """
    if w[0] <= 0.0 and w[1] <= 0.0:
        if w[0] > w[1]:
            return np.array([1.0, 0.0])
        elif w[1] > w[0]:
            return np.array([0.0, 1.0])
        else:
            return np.array([0.5, 0.5])

    p = np.maximum(w, 0.0)
    np_norm = np.linalg.norm(p)
    if np_norm < 1e-14:
        return np.zeros(2)
    return p / np_norm

# ======================
# 子问题
# min_{||s||<=Delta} phi_C(z-s)
# ======================
# ======================
# 子问题的精确解
# min_{||s||<=Delta} phi_C(z-s)
# ======================
def solve_subproblem(z):
    """
    精确求解
        min_{||s||<=Delta} phi_C(z-s)

    对当前第一象限锥 C=R_+^2 以及当前 phi_C，
    当 z in Omega 时，最优值一定 <= 0，因此最优解满足 z-s <= 0，即 s >= z.
    子问题可等价写成

        min max(z1-s1, z2-s2)
        s.t. ||s|| <= Delta

    再等价于最大化 lambda >= 0:
        s_i >= z_i + lambda, i=1,2
        ||s|| <= Delta

    对固定 lambda，满足下界约束时范数最小的可行点为
        s(lambda) = max(z + lambda*1, 0)   (逐分量)

    因而只需找最大的 lambda，使
        || max(z + lambda*1, 0) || <= Delta.

    返回:
        s_star     : 精确最优解
        theta_star : 精确最优值
    """
    one = np.ones(2, dtype=float)

    def s_of_lambda(lam):
        return np.maximum(z + lam * one, 0.0)

    def feasible(lam):
        return np.linalg.norm(s_of_lambda(lam)) <= Delta + sub_tol

    # lambda = 0 总是可行，因为 z 本身就在球内
    lo = 0.0
    hi = 1.0

    # 扩大上界，直到不可行
    while feasible(hi):
        hi *= 2.0
        if hi > 1e8:
            raise RuntimeError("子问题二分上界搜索失败：hi 过大")

    # 二分求最大的可行 lambda
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if feasible(mid):
            lo = mid
        else:
            hi = mid

    lam_star = lo
    s_star = s_of_lambda(lam_star)

    # 理论最优值
    theta_star = -lam_star

    # 可选：做一致性校验
    theta_check = phi_C(z - s_star)
    if abs(theta_check - theta_star) > 1e-8:
        print("Warning: theta consistency check:",
              theta_star, theta_check)

    return s_star, theta_star

# ======================
# 初值处理
# mode = "coord" 使用二维坐标输入
# mode = "3d"    使用三维切向量输入
# ======================
def prepare_initial_z(mode="coord", z0_coord=None, z0_3d=None, require_in_ball=True):
    """
    返回:
        z0    : 二维坐标形式
        z0v   : 对应三维切向量
    """
    if mode == "coord":
        if z0_coord is None:
            raise ValueError("mode='coord' 时，必须提供 z0_coord")
        z0 = np.array(z0_coord, dtype=float).reshape(2,)
        z0v = from_coords(z0)

    elif mode == "3d":
        if z0_3d is None:
            raise ValueError("mode='3d' 时，必须提供 z0_3d")
        z0v = np.array(z0_3d, dtype=float).reshape(3,)

        if not is_in_tangent_space(z0v, y0, tol=tol_tangent):
            raise ValueError("给定的 z0_3d 不属于 T_{y0}S^2：需满足 y0^T z0_3d = 0")
        z0 = to_coords(z0v)

    else:
        raise ValueError("mode 只能取 'coord' 或 '3d'")

    if require_in_ball and np.linalg.norm(z0) > Delta + 1e-12:
        raise ValueError(
            f"初值 z0 不在 Omega 内：||z0|| = {np.linalg.norm(z0):.6e} > Delta = {Delta:.6e}"
        )

    return z0, z0v

# ======================
# ICGM + Armijo
# ======================
# ======================
# 理论版 ICGM + Armijo
# 1) 步长初值 t=1
# 2) 子问题精确解
# ======================
def icgm(z0):
    z = z0.copy()
    z_list = [z.copy()]
    hist = []

    for k in range(max_iter):
        # 精确解子问题
        s, theta = solve_subproblem(z)
        d = s - z

        # 停机判据
        if abs(theta) <= eps:
            hist.append((k, theta, 0.0, np.linalg.norm(d), np.linalg.norm(z)))
            break

        # Armijo: 
        t = 0.5
        accepted = False

        for _ in range(max_backtrack):
            lhs = -(z + t * d)          # V(z+td), 因为 V(z)=-z
            rhs = -z + beta * t * (-d)  # V(z)+beta*t*JV(z)d, JV=-I

            # lhs <=_C rhs  <=> rhs-lhs in C
            if cone_contains(rhs - lhs):
                accepted = True
                break

            t *= delta

        if not accepted:
            raise RuntimeError("Armijo 线搜索失败")

        hist.append((k, theta, t, np.linalg.norm(d), np.linalg.norm(z)))

        # 更新
        z = z + t * d
        z_list.append(z.copy())

    return z, np.array(z_list), hist


# ======================
# 打印初值信息
# ======================
def print_initial_info(z0, z0v):
    print("========== 初值信息 ==========")
    print("x0 =")
    print(x0)
    print("\ny0 = A x0 =")
    print(y0)

    print("\n切空间基:")
    print("e1 =", e1)
    print("e2 =", e2)

    print("\n初始点 z0（二维坐标）=")
    print(z0)
    print("||z0|| =", np.linalg.norm(z0))

    print("\n初始点对应三维切向量 B z0 =")
    print(z0v)

    print("\n切空间检查 y0^T(B z0) =")
    print(np.dot(y0, z0v))

    print("\n是否满足 ||z0|| <= Delta ? ", np.linalg.norm(z0) <= Delta + 1e-12)
    print("Delta =", Delta)
    print("==============================\n")

# ======================
# 可视化：
# ======================
def plot_results(z_path, hist, y_star):
    fig = plt.figure(figsize=(18, 8), dpi=140)
    fig.suptitle("ICGM Algorithm Visualization", fontsize=16, y=0.98)

    # =========================
    # 左图：2D 切空间视图
    # =========================
    ax1 = fig.add_subplot(121)

    # 1. 画约束球 Omega
    theta_circ = np.linspace(0, 2*np.pi, 300)
    ax1.plot(
        Delta * np.cos(theta_circ),
        Delta * np.sin(theta_circ),
        linestyle='--',
        color='black',
        linewidth=1.6,
        label='Trust Region $\\Omega$'
    )

    # 2. 画锥 C_{y0}
    wedge = Wedge(
        center=(0, 0),
        r=Delta * 1.15,
        theta1=0,
        theta2=90,
        facecolor='cyan',
        alpha=0.18,
        edgecolor='none',
        label='Cone $C_{y_0}$'
    )
    ax1.add_patch(wedge)

    # 3. 坐标轴
    ax1.axhline(0, color='gray', linewidth=0.8, alpha=0.8)
    ax1.axvline(0, color='gray', linewidth=0.8, alpha=0.8)

    # 4. 轨迹连线
    ax1.plot(
        z_path[:, 0], z_path[:, 1],
        color='black',
        alpha=0.75,
        linewidth=1.8
    )

    # 5. 逐点绘制
    n_pts = len(z_path)
    label_indices = {0, 1, n_pts - 1} if n_pts >= 2 else {0}

    for i in range(n_pts):
        z_pt = z_path[i]

        if i == 0:
            ax1.scatter(
                z_pt[0], z_pt[1],
                c='green', s=130, marker='s',
                edgecolors='black', linewidths=0.8,
                zorder=10, label='Start $z_0$'
            )
        elif i == n_pts - 1:
            ax1.scatter(
                z_pt[0], z_pt[1],
                c='red', s=180, marker='*',
                edgecolors='darkred', linewidths=0.8,
                zorder=12, label='Solution $z^*$'
            )
        else:
            ax1.scatter(
                z_pt[0], z_pt[1],
                c='royalblue', s=65,
                edgecolors='navy', linewidths=0.4,
                zorder=10
            )

        # 只标前两个和最后一个
        if i in label_indices:
            ax1.annotate(
                f"$k={i}$",
                (z_pt[0], z_pt[1]),
                xytext=(6, 6),
                textcoords='offset points',
                fontsize=10,
                fontweight='bold',
                color='black'
            )

    ax1.set_title("2D View: Optimization in $T_{y_0}S^2$", fontsize=13)
    ax1.set_xlabel("Coordinate 1 ($e_1$)")
    ax1.set_ylabel("Coordinate 2 ($e_2$)")
    ax1.axis('equal')
    ax1.grid(True, linestyle='--', alpha=0.25)
    ax1.legend(frameon=True, fontsize=9)

    # =========================
    # 右图：3D 球面视图
    # =========================
    ax2 = fig.add_subplot(122, projection='3d')

    # 1. 画球面
    u = np.linspace(0, 2 * np.pi, 50)
    v = np.linspace(0, np.pi, 30)
    x_sphere = np.outer(np.cos(u), np.sin(v))
    y_sphere = np.outer(np.sin(u), np.sin(v))
    z_sphere = np.outer(np.ones(np.size(u)), np.cos(v))
    ax2.plot_surface(
        x_sphere, y_sphere, z_sphere,
        color='lightblue', alpha=0.2, edgecolor='none'
    )

    # 2. 把 z_path 映射到球面
    Y = np.array([exp_map_s2(y0, from_coords(zc)) for zc in z_path])

    # 3. 起点 y0
    ax2.scatter(
        y0[0], y0[1], y0[2],
        c='green', s=100, marker='s',
        label='Start/Ref $y_0$'
    )

    # 4. 迭代点 y_k
    ax2.scatter(
        Y[:, 0], Y[:, 1], Y[:, 2],
        c='blue', s=45, depthshade=False,
        label='Iterations $y_k$'
    )

    # 5. 球面路径
    ax2.plot(
        Y[:, 0], Y[:, 1], Y[:, 2],
        'k-', alpha=0.5, linewidth=1.2
    )

    # 6. 最终点 y*
    ax2.scatter(
        y_star[0], y_star[1], y_star[2],
        c='red', s=150, marker='*',
        label='Solution $y^*$'
    )

    # 7. 最终切向量 z*
    final_z = z_path[-1]
    final_v_3d = from_coords(final_z)

    ax2.quiver(
        y0[0], y0[1], y0[2],
        final_v_3d[0], final_v_3d[1], final_v_3d[2],
        color='purple',
        linewidth=2,
        arrow_length_ratio=0.1,
        label='Vector $z^*$'
    )

    # 8. 主测地线 exp_{y0}(t z*)
    norm_v = np.linalg.norm(final_v_3d)
    if norm_v > 1e-8:
        unit_v = final_v_3d / norm_v
        t_vals = np.linspace(0, norm_v, 80)
        geodesic_points = np.array([
            y0 * np.cos(t) + unit_v * np.sin(t)
            for t in t_vals
        ])
        ax2.plot(
            geodesic_points[:, 0],
            geodesic_points[:, 1],
            geodesic_points[:, 2],
            'm--', linewidth=2.2,
            label='Geodesic $\\exp_{y_0}(z^*)$'
        )

    # 9. 切平面示意圆
    rr = Delta
    t_grid = np.linspace(0, 2*np.pi, 100)
    circle_x = [y0[0] + rr * (e1[0]*np.cos(t) + e2[0]*np.sin(t)) for t in t_grid]
    circle_y = [y0[1] + rr * (e1[1]*np.cos(t) + e2[1]*np.sin(t)) for t in t_grid]
    circle_z = [y0[2] + rr * (e1[2]*np.cos(t) + e2[2]*np.sin(t)) for t in t_grid]
    ax2.plot(
        circle_x, circle_y, circle_z,
        'g--', alpha=0.6,
        label='Tangent Plane $T_{y_0}S^2$'
    )

    # 10. 在 3D 切平面中画锥 C_{y0}
    # C_{y0} = {a e1 + b e2 : a>=0, b>=0}
    # 这里画成一个扇形面片，以 y0 为顶点
    r_cone = Delta * 0.9
    theta_cone = np.linspace(0, np.pi/2, 50)   # 第一象限
    rho_cone = np.linspace(0, r_cone, 30)

    Theta, Rho = np.meshgrid(theta_cone, rho_cone)

    # 切平面中的向量：v = rho*(cos(theta)e1 + sin(theta)e2)
    X_cone = y0[0] + Rho * (np.cos(Theta) * e1[0] + np.sin(Theta) * e2[0])
    Y_cone = y0[1] + Rho * (np.cos(Theta) * e1[1] + np.sin(Theta) * e2[1])
    Z_cone = y0[2] + Rho * (np.cos(Theta) * e1[2] + np.sin(Theta) * e2[2])

    ax2.plot_surface(
        X_cone, Y_cone, Z_cone,
        color='cyan', alpha=0.35, edgecolor='none'
    )

    # 11. 画锥的两条边界射线
    edge1 = y0[:, None] + np.outer(np.linspace(0, r_cone, 50), e1).T
    edge2 = y0[:, None] + np.outer(np.linspace(0, r_cone, 50), e2).T

    ax2.plot(edge1[0], edge1[1], edge1[2], color='teal', linewidth=2.5)
    ax2.plot(edge2[0], edge2[1], edge2[2], color='teal', linewidth=2.5)

    cone_mid = y0 + 0.55 * r_cone * (e1 + e2) / np.linalg.norm(e1 + e2)
    ax2.text(cone_mid[0], cone_mid[1], cone_mid[2], r'$C_{y_0}$', color='black', fontsize=12)

    ax2.set_title("3D View: Mapping to Manifold $S^2$")
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Z")
    ax2.set_xlim([-1, 1])
    ax2.set_ylim([-1, 1])
    ax2.set_zlim([-1, 1])
    ax2.legend(loc='upper left', fontsize=8)

    plt.tight_layout()
    plt.show()

    # =========================
    # 收敛图
    # =========================
    ks = list(range(len(hist)))
    thetas = [abs(h[1]) for h in hist]
    steps = [h[2] for h in hist]

    fig2, axes = plt.subplots(1, 2, figsize=(12, 4), dpi=140)

    axes[0].semilogy(ks, thetas, '-o', color='tab:blue', linewidth=1.8, markersize=5)
    axes[0].set_xlabel("k")
    axes[0].set_ylabel(r"$|\theta(z_k)|$")
    axes[0].set_title("Convergence of $\\theta(z_k)$")
    axes[0].grid(True, linestyle='--', alpha=0.3)

    axes[1].plot(ks, steps, '-o', color='tab:red', linewidth=1.8, markersize=5)
    axes[1].set_xlabel("k")
    axes[1].set_ylabel(r"$t_k$")
    axes[1].set_title("Armijo Step Sizes")
    axes[1].grid(True, linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.show()

# ======================
# 主程序
# ======================
def main():
    # ----------------------
    # 方式一：二维坐标输入
    # ----------------------
    mode = "coord"
    z0_coord = [0.0, 0.0]
    z0_3d = None

    # ----------------------
    # 如果想用三维输入：
    # mode = "3d"
    # z0_coord = None
    # z0_3d = [0.05, 0.03, 0.03]
    # ----------------------

    z0, z0v = prepare_initial_z(
        mode=mode,
        z0_coord=z0_coord,
        z0_3d=z0_3d,
        require_in_ball=True
    )

    print_initial_info(z0, z0v)

    z_star, z_path, hist = icgm(z0)

    # 回到球面
    y_star = exp_map_s2(y0, from_coords(z_star))

    # 由 y*=Ax* 得 x*=A^T y*
    x_star = A.T @ y_star

    print("========== 迭代记录 ==========")
    print("k    theta(z_k)          ||d_k||       ||z_k||")
    for k, th, t, nd, nz in hist:
        print(f"{k:<3d}  {th:>14.6e}   {nd:>10.3e}   {nz:>10.3e}")

    print("\n========== 最终结果 ==========")
    print("z* (二维坐标) =")
    print(z_star)

    print("\nB z* (三维切向量) =")
    print(from_coords(z_star))

    print("\ny* = exp_{y0}(B z*) =")
    print(y_star)

    print("\nx* = A^T y* =")
    print(x_star)

    print("\n检验 ||y*|| = ", np.linalg.norm(y_star))
    print("检验 ||x*|| = ", np.linalg.norm(x_star))

    plot_results(z_path, hist, y_star)

if __name__ == "__main__":
    main()
