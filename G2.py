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

# 外层参考点更新轮数
outer_iter = 5

# 每轮局部算法初值（二维局部坐标）
# 若设为 [0,0]，在 V(z)=-z 情形下往往会直接停
z0_each_stage = np.array([0.0, 0.0], dtype=float)

# ======================
# 数据
# F(x)=Ax
# ======================
A = np.array([
    [1.0, 0.0, 0.0],
    [0.0, np.sqrt(2)/2, -np.sqrt(2)/2],
    [0.0, np.sqrt(2)/2,  np.sqrt(2)/2]
], dtype=float)

x0 = np.array([0.0, 0.0, 1.0], dtype=float)
y0 = A @ x0   # 在 S^2 上

# ======================
# 初始切空间基
# T_{y0}S^2
# ======================
e1 = np.array([1.0, 0.0, 0.0], dtype=float)
e2 = np.array([0.0, 1/np.sqrt(2), 1/np.sqrt(2)], dtype=float)
B0 = np.column_stack([e1, e2])   # 3x2

# ======================
# 基础几何函数
# ======================
def normalize(v, tol=1e-14):
    nv = np.linalg.norm(v)
    if nv < tol:
        return v.copy()
    return v / nv

def exp_map_s2(y, v):
    nv = np.linalg.norm(v)
    if nv < 1e-14:
        return y.copy()
    return np.cos(nv) * y + np.sin(nv) * (v / nv)

def log_map_s2(y, x):
    """
    球面 S^2 上的对数映射:
        v = exp_y^{-1}(x) ∈ T_y S^2
    """
    y = normalize(y)
    x = normalize(x)

    dot_val = np.clip(np.dot(y, x), -1.0, 1.0)
    theta = np.arccos(dot_val)

    if theta < 1e-14:
        return np.zeros(3)

    u = x - dot_val * y
    nu = np.linalg.norm(u)
    if nu < 1e-14:
        return np.zeros(3)

    return theta * (u / nu)

def from_coords(c, B):
    """二维局部坐标 -> 三维切向量"""
    return B @ c

def to_coords(v, B):
    """三维切向量 -> 二维局部坐标"""
    return B.T @ v

def is_in_tangent_space(v3d, y, tol=1e-10):
    return abs(np.dot(y, v3d)) <= tol

# ======================
# 平行传输
# ======================
def rodrigues_rotate(v, axis, theta):
    axis = normalize(axis)
    return (
        v * np.cos(theta)
        + np.cross(axis, v) * np.sin(theta)
        + axis * np.dot(axis, v) * (1.0 - np.cos(theta))
    )

def parallel_transport_s2(y_from, y_to, v):
    """
    沿 y_from 到 y_to 的最短测地线，
    将 v ∈ T_{y_from}S^2 平行传输到 T_{y_to}S^2
    """
    y_from = normalize(y_from)
    y_to = normalize(y_to)

    dot_val = np.clip(np.dot(y_from, y_to), -1.0, 1.0)

    if np.linalg.norm(y_from - y_to) < 1e-12:
        return v.copy()

    # 对踵点处理
    if abs(dot_val + 1.0) < 1e-12:
        if abs(y_from[0]) < 0.9:
            tmp = np.array([1.0, 0.0, 0.0])
        else:
            tmp = np.array([0.0, 1.0, 0.0])
        axis = normalize(np.cross(y_from, tmp))
        v_new = rodrigues_rotate(v, axis, np.pi)
        v_new = v_new - np.dot(v_new, y_to) * y_to
        return v_new

    theta = np.arccos(dot_val)
    axis = np.cross(y_from, y_to)
    axis_norm = np.linalg.norm(axis)

    if axis_norm < 1e-14:
        return v.copy()

    axis = axis / axis_norm
    v_new = rodrigues_rotate(v, axis, theta)
    v_new = v_new - np.dot(v_new, y_to) * y_to
    return v_new

def orthonormalize_basis_at_y(B, y):
    """
    对 3x2 基做数值正交化，并保证其落在 T_y S^2
    """
    e1 = B[:, 0].copy()
    e2 = B[:, 1].copy()

    e1 = e1 - np.dot(y, e1) * y
    e2 = e2 - np.dot(y, e2) * y

    e1 = normalize(e1)
    e2 = e2 - np.dot(e1, e2) * e1
    e2 = e2 - np.dot(y, e2) * y
    e2 = normalize(e2)

    return np.column_stack([e1, e2])

def parallel_transport_basis(y_from, y_to, B_from):
    """
    将当前锥基 B_from 的两列向量平行传输到 T_{y_to}S^2
    """
    e1_new = parallel_transport_s2(y_from, y_to, B_from[:, 0])
    e2_new = parallel_transport_s2(y_from, y_to, B_from[:, 1])
    B_new = np.column_stack([e1_new, e2_new])
    return orthonormalize_basis_at_y(B_new, y_to)

# ======================
# 锥与定向距离
# 在当前局部坐标中，锥始终视作第一象限
# C = {(c1,c2): c1>=0,c2>=0}
# ======================
def cone_contains(c, tol=1e-12):
    return c[0] >= -tol and c[1] >= -tol

def phi_C(w):
    """
    定向距离函数
    w 为二维局部坐标
    """
    proj_minus_C = np.minimum(w, 0.0)
    d_minus = np.linalg.norm(w - proj_minus_C)

    if w[0] <= 0.0 and w[1] <= 0.0:
        d_comp = min(abs(w[0]), abs(w[1]))
    else:
        d_comp = 0.0

    return d_minus - d_comp

def subgrad_phi(w):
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
# 子问题精确解
# min_{||s||<=Delta} phi_C(z-s)
# ======================
def solve_subproblem(z):
    one = np.ones(2, dtype=float)

    def s_of_lambda(lam):
        return np.maximum(z + lam * one, 0.0)

    def feasible(lam):
        return np.linalg.norm(s_of_lambda(lam)) <= Delta + sub_tol

    lo = 0.0
    hi = 1.0

    while feasible(hi):
        hi *= 2.0
        if hi > 1e8:
            raise RuntimeError("子问题二分上界搜索失败：hi 过大")

    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if feasible(mid):
            lo = mid
        else:
            hi = mid

    lam_star = lo
    s_star = s_of_lambda(lam_star)
    theta_star = -lam_star

    theta_check = phi_C(z - s_star)
    if abs(theta_check - theta_star) > 1e-8:
        print("Warning: theta consistency check:", theta_star, theta_check)

    return s_star, theta_star

# ======================
# 单轮局部 ICGM
# 在当前参考点 p、当前基 B_ref 下运行
# ======================
def local_icgm(p, B_ref, z0):
    if np.linalg.norm(z0) > Delta + 1e-12:
        raise ValueError("局部初值超出信赖域球 Omega")

    z = z0.copy()
    z_list = [z.copy()]
    hist = []

    for k in range(max_iter):
        s, theta = solve_subproblem(z)
        d = s - z

        if abs(theta) <= eps:
            hist.append((k, theta, 0.0, np.linalg.norm(d), np.linalg.norm(z)))
            break

        t = 0.5
        accepted = False

        for _ in range(max_backtrack):
            lhs = -(z + t * d)          # V(z+td), 因为 V(z) = -z
            rhs = -z + beta * t * (-d)  # V(z) + beta*t*JV(z)d, JV = -I

            if cone_contains(rhs - lhs):
                accepted = True
                break

            t *= delta

        if not accepted:
            raise RuntimeError("Armijo 线搜索失败")

        hist.append((k, theta, t, np.linalg.norm(d), np.linalg.norm(z)))
        z = z + t * d
        z_list.append(z.copy())

    z_star = z
    z_path = np.array(z_list)
    v_star = from_coords(z_star, B_ref)
    y_star = exp_map_s2(p, v_star)

    return {
        "p": p.copy(),
        "B_ref": B_ref.copy(),
        "z0": z0.copy(),
        "z_star": z_star.copy(),
        "z_path": z_path.copy(),
        "v_star": v_star.copy(),
        "y_star": y_star.copy(),
        "hist": hist
    }

# ======================
# 多阶段算法
# p_{m+1} = exp_{p_m}(B_m z_m^*)
# B_{m+1} = P_{p_m -> p_{m+1}}(B_m)
# ======================
def multistage_icgm(y_init, B_init, outer_iter, z0_stage):
    p = y_init.copy()
    B_ref = B_init.copy()

    stages = []
    reference_points = [p.copy()]

    for m in range(outer_iter):
        result = local_icgm(p, B_ref, z0_stage.copy())
        stages.append(result)

        p_next = result["y_star"]
        B_next = parallel_transport_basis(p, p_next, B_ref)

        p = p_next
        B_ref = B_next
        reference_points.append(p.copy())

    return stages, np.array(reference_points)

# ======================
# 验证：
# 对某一轮，检查终点 y* 相对于该轮所有历史点 y_k
# 是否满足搬回当前参考切空间后属于该轮锥
# ======================
def verify_cone_condition_stage(stage, tol=1e-10):
    """
    对该轮验证：
        P_{y_k -> p}( exp_{y_k}^{-1}(y*) ) ∈ C_p
    其中:
        p   = 该轮参考点
        y*  = 该轮最终点
        C_p = 该轮参考点处锥（在 B_ref 下为第一象限）
    """
    p = stage["p"]
    B_ref = stage["B_ref"]
    z_path = stage["z_path"]
    y_star = stage["y_star"]

    print("  --- 验证条件  P_{y_k -> p}(Exp^{-1}_{y_k}(y*)) ∈ C_p ---")
    all_valid = True
    records = []

    for i, z_k in enumerate(z_path):
        y_k = exp_map_s2(p, from_coords(z_k, B_ref))
        v_log = log_map_s2(y_k, y_star)   # 属于 T_{y_k}S^2

        if np.allclose(y_k, p):
            v_back = v_log.copy()
        else:
            v_back = parallel_transport_s2(y_k, p, v_log)

        coeffs = to_coords(v_back, B_ref)
        is_in = cone_contains(coeffs, tol=tol)

        print(f"    k={i}: {'满足' if is_in else '不满足'} (系数: {coeffs})")

        if not is_in:
            all_valid = False

        records.append({
            "k": i,
            "z_k": z_k.copy(),
            "y_k": y_k.copy(),
            "v_log": v_log.copy(),
            "v_back": v_back.copy(),
            "coeffs": coeffs.copy(),
            "in_cone": is_in
        })

    print("  --> 总结：", "全部满足" if all_valid else "存在不满足的历史点")
    print("")
    return all_valid, records

# ======================
# 球面最短测地线
# ======================
def geodesic_arc_s2(y_from, y_to, n_points=120):
    y_from = normalize(y_from)
    y_to = normalize(y_to)

    dot_val = np.clip(np.dot(y_from, y_to), -1.0, 1.0)

    if np.linalg.norm(y_from - y_to) < 1e-12:
        return np.tile(y_from, (n_points, 1))

    theta = np.arccos(dot_val)

    if abs(theta) < 1e-12:
        ts = np.linspace(0.0, 1.0, n_points)
        pts = np.array([(1 - t) * y_from + t * y_to for t in ts])
        pts = np.array([normalize(p) for p in pts])
        return pts

    ts = np.linspace(0.0, 1.0, n_points)
    sin_theta = np.sin(theta)
    pts = []

    for t in ts:
        p = (np.sin((1 - t) * theta) / sin_theta) * y_from \
            + (np.sin(t * theta) / sin_theta) * y_to
        pts.append(normalize(p))

    return np.array(pts)

# ======================
# 3D 总览图：
# 只画每轮最优点 + 测地线 + 第一轮切向量
# ======================
def plot_stage_optima_geodesics(stages, reference_points):
    fig = plt.figure(figsize=(14, 8), dpi=140, facecolor="white")
    ax = fig.add_subplot(111, projection='3d')
    ax.set_facecolor("white")
    ax.set_title("Optimization Path on $S^2$ Manifold", fontsize=16, pad=18)

    # 尽量铺满整个画布
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.04, top=0.92)

    # =========================
    # 球面
    # =========================
    u = np.linspace(0, 2 * np.pi, 120)
    v = np.linspace(0, np.pi, 80)
    x_sphere = np.outer(np.cos(u), np.sin(v))
    y_sphere = np.outer(np.sin(u), np.sin(v))
    z_sphere = np.outer(np.ones_like(u), np.cos(v))

    ax.plot_surface(
        x_sphere, y_sphere, z_sphere,
        color='lightgrey', alpha=0.23,
        edgecolor='none', shade=False, zorder=0
    )

    colors = ["#9319DA", "#1273E3", "#13E478", "#DFCE15", "#D60DAB", "#15E4D7"]

    # =========================
    # 起点
    # =========================
    ax.scatter(
        reference_points[0, 0], reference_points[0, 1], reference_points[0, 2],
        c='black', s=180, marker='s',
        depthshade=False, label=r'Start $y_0$'
    )

    # =========================
    # 每轮最优点及测地线
    # =========================
    for m, st in enumerate(stages):
        color = colors[m % len(colors)]
        y_from = st["p"]
        y_to = st["y_star"]

        arc = geodesic_arc_s2(y_from, y_to, n_points=120)

        ax.plot(
            arc[:, 0], arc[:, 1], arc[:, 2],
            color=color, linewidth=2,
            label=f'Round {m} geodesic'
        )

        ax.scatter(
            y_to[0], y_to[1], y_to[2],
            color=color, s=80, marker='o',
            depthshade=False, label=f'Round {m} optimum'
        )

    # =========================
    # 第一轮切向量
    # =========================
    if len(stages) > 0:
        p0 = stages[0]["p"]
        v0 = stages[0]["v_star"]

        ax.quiver(
            p0[0], p0[1], p0[2],
            v0[0], v0[1], v0[2],
            color='green',
            linewidth=2.4,
            arrow_length_ratio=0.12
        )

        tip = p0 + v0
        ax.text(
            tip[0], tip[1], tip[2],
            r'  $v_0^\ast$',
            color='green', fontsize=12
        )

    # =========================
    # 最终点强调
    # =========================
    y_final = reference_points[-1]
    ax.scatter(
        y_final[0], y_final[1], y_final[2],
        c='red', s=240, marker='*',
        depthshade=False, label=r'Final $y^\ast$'
    )

    # =========================
    # 坐标轴设置
    # =========================
    ax.set_xlabel("X", fontsize=12, labelpad=10)
    ax.set_ylabel("Y", fontsize=12, labelpad=10)
    ax.set_zlabel("Z", fontsize=12, labelpad=10)

    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])

    ax.set_box_aspect([1, 1, 1])
    ax.view_init(elev=24, azim=-35)

    # 网格保留，但更柔和
    ax.grid(True, alpha=0.25)

    # 3D pane 颜色改成白色
    try:
        ax.xaxis.pane.set_facecolor((1.0, 1.0, 1.0, 1.0))
        ax.yaxis.pane.set_facecolor((1.0, 1.0, 1.0, 1.0))
        ax.zaxis.pane.set_facecolor((1.0, 1.0, 1.0, 1.0))

        ax.xaxis.pane.set_edgecolor((0.85, 0.85, 0.85, 1.0))
        ax.yaxis.pane.set_edgecolor((0.85, 0.85, 0.85, 1.0))
        ax.zaxis.pane.set_edgecolor((0.85, 0.85, 0.85, 1.0))
    except:
        pass

    # atplotlib 版本：设置坐标区背景白色
    try:
        ax.xaxis.set_pane_color((1.0, 1.0, 1.0, 1.0))
        ax.yaxis.set_pane_color((1.0, 1.0, 1.0, 1.0))
        ax.zaxis.set_pane_color((1.0, 1.0, 1.0, 1.0))
    except:
        pass

    # =========================
    # 去重图例
    # =========================
    handles, labels = ax.get_legend_handles_labels()
    seen = set()
    hh, ll = [], []
    for h, l in zip(handles, labels):
        if l not in seen:
            hh.append(h)
            ll.append(l)
            seen.add(l)

    ax.legend(
        hh, ll,
        loc='upper left',
        bbox_to_anchor=(1, 1),
        fontsize=11,
        framealpha=1.0,
        facecolor='white',
        edgecolor='0.8'
    )

    plt.show()

# ======================
# 2D 局部图：画最后一轮
# ======================
def plot_last_stage_local(stages):
    last = stages[-1]
    z_path = last["z_path"]

    fig, ax = plt.subplots(figsize=(7, 7), dpi=140)

    theta_circ = np.linspace(0, 2*np.pi, 300)
    ax.plot(
        Delta * np.cos(theta_circ),
        Delta * np.sin(theta_circ),
        'k--', linewidth=1.5, label='Trust Region $\\Omega$'
    )

    wedge = Wedge(
        (0, 0), Delta * 1.15, 0, 90,
        color='cyan', alpha=0.20, label='Cone $C_p$'
    )
    ax.add_patch(wedge)

    ax.axhline(0, color='gray', linewidth=0.8)
    ax.axvline(0, color='gray', linewidth=0.8)

    ax.plot(z_path[:, 0], z_path[:, 1], 'k-', alpha=0.7, linewidth=1.5)

    for i, z_pt in enumerate(z_path):
        if i == 0:
            ax.scatter(z_pt[0], z_pt[1], c='green', s=120, marker='s', label='Start $z_0$')
        elif i == len(z_path) - 1:
            ax.scatter(z_pt[0], z_pt[1], c='red', s=160, marker='*', label='Solution $z^*$')
        else:
            ax.scatter(z_pt[0], z_pt[1], c='royalblue', s=55)

        if i in {0, 1, len(z_path)-1}:
            ax.annotate(f"$k={i}$", (z_pt[0], z_pt[1]),
                        xytext=(5, 5), textcoords='offset points', fontsize=10)

    ax.set_title("Last Stage in Local Coordinates")
    ax.set_xlabel("Coordinate 1")
    ax.set_ylabel("Coordinate 2")
    ax.axis('equal')
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.show()

# ======================
# 收敛图
# ======================
def plot_stage_histories(stages):
    n_stage = len(stages)
    fig, axes = plt.subplots(n_stage, 2, figsize=(12, 4 * n_stage), dpi=140)

    if n_stage == 1:
        axes = np.array([axes])

    for m, st in enumerate(stages):
        hist = st["hist"]
        ks = list(range(len(hist)))
        thetas = [abs(h[1]) for h in hist]
        steps = [h[2] for h in hist]

        axes[m, 0].semilogy(ks, thetas, '-o', color='tab:blue')
        axes[m, 0].set_title(f"Stage {m}: $|\\theta(z_k)|$")
        axes[m, 0].set_xlabel("k")
        axes[m, 0].set_ylabel(r"$|\theta(z_k)|$")
        axes[m, 0].grid(True, linestyle='--', alpha=0.3)

        axes[m, 1].plot(ks, steps, '-o', color='tab:red')
        axes[m, 1].set_title(f"Stage {m}: Armijo step size")
        axes[m, 1].set_xlabel("k")
        axes[m, 1].set_ylabel(r"$t_k$")
        axes[m, 1].grid(True, linestyle='--', alpha=0.3)

    plt.tight_layout()
    plt.show()
# ======================
# 主程序
# ======================
def main():
    print("========== 初始设置 ==========")
    print("x0 =", x0)
    print("y0 = A x0 =", y0)
    print("B0 =")
    print(B0)
    print("outer_iter =", outer_iter)
    print("z0_each_stage =", z0_each_stage)
    print("Delta =", Delta)
    print("=============================\n")

    stages, reference_points = multistage_icgm(
        y_init=y0,
        B_init=B0,
        outer_iter=outer_iter,
        z0_stage=z0_each_stage
    )

    # 打印每轮结果并验证
    for m, st in enumerate(stages):
        print(f"\n========== Stage {m} ==========")
        print("reference point p_m =")
        print(st["p"])

        print("local z0 =")
        print(st["z0"])

        print("local z* =")
        print(st["z_star"])

        print("3D tangent vector v* = B_m z* =")
        print(st["v_star"])

        print("new point p_{m+1} = exp_{p_m}(v*) =")
        print(st["y_star"])
        print("||p_{m+1}|| =", np.linalg.norm(st["y_star"]))

        print("\n迭代记录:")
        print("k    theta(z_k)           ||d_k||       ||z_k||")
        for k, th, t, nd, nz in st["hist"]:
            print(f"{k:<3d}  {th:>14.6e}     {nd:>10.3e}   {nz:>10.3e}")

        print("")
        verify_cone_condition_stage(st, tol=1e-10)

    y_final = reference_points[-1]
    x_final = A.T @ y_final

    print("\n========== 最终结果 ==========")
    print("final reference point y_final =")
    print(y_final)
    print("x_final = A^T y_final =")
    print(x_final)
    print("||y_final|| =", np.linalg.norm(y_final))
    print("||x_final|| =", np.linalg.norm(x_final))

    # 作图
    plot_stage_optima_geodesics(stages, reference_points)
    plot_last_stage_local(stages)
    plot_stage_histories(stages)

if __name__ == "__main__":
    main()
