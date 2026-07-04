# -*- coding: utf-8 -*-
# 智能优化技术课程报告实验代码
# 题目：基于差分进化算法的移动机器人二维路径规划优化研究
# 说明：路径中间点的 x 坐标固定，只优化每个中间点的 y 坐标。

import math
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


# 起点、终点和中间控制点
start = np.array([5.0, 5.0])
goal = np.array([45.0, 45.0])
ctrl_x = np.array([10.0, 18.0, 26.0, 34.0, 42.0])
dim = len(ctrl_x)

# 地图大小和障碍物，障碍物格式为：(xmin, xmax, ymin, ymax)
map_xlim = (0.0, 50.0)
map_ylim = (0.0, 50.0)
obstacles = [
    (12.0, 20.0, 8.0, 31.0),
    (26.0, 34.0, 18.0, 42.0),
    (36.0, 43.0, 6.0, 25.0),
]

lower = np.zeros(dim)
upper = np.ones(dim) * 50.0


def get_path(y_list):
    """把 5 个 y 坐标还原成完整路径点。"""
    middle = np.column_stack((ctrl_x, np.asarray(y_list, dtype=float)))
    return np.vstack((start, middle, goal))


def point_in_obs(p, obs, margin=0.0):
    xmin, xmax, ymin, ymax = obs
    return xmin - margin <= p[0] <= xmax + margin and ymin - margin <= p[1] <= ymax + margin


def point_rect_distance(p, obs):
    """点到矩形障碍物的距离，点在障碍物内时距离为 0。"""
    xmin, xmax, ymin, ymax = obs
    dx = max(xmin - p[0], 0.0, p[0] - xmax)
    dy = max(ymin - p[1], 0.0, p[1] - ymax)
    return math.sqrt(dx * dx + dy * dy)


def make_points(p1, p2, step=1.0):
    """在线段上取一些采样点，用来近似判断是否穿过障碍物。"""
    length = np.linalg.norm(p2 - p1)
    n = max(2, int(math.ceil(length / step)) + 1)
    t = np.linspace(0.0, 1.0, n)
    return p1 * (1 - t[:, None]) + p2 * t[:, None]


def cal_value(y_list, need_detail=False):
    """目标函数：路径长度 + 碰撞惩罚 + 安全距离惩罚 + 平滑惩罚。"""
    path = get_path(y_list)

    # 1. 路径长度
    seg = np.diff(path, axis=0)
    path_len = np.sum(np.linalg.norm(seg, axis=1))

    # 2. 碰撞和安全距离
    hit_num = 0
    safe_penalty = 0.0
    min_dis = 1e9

    for i in range(len(path) - 1):
        sample_pts = make_points(path[i], path[i + 1], step=1.0)
        for p in sample_pts:
            for obs in obstacles:
                d = point_rect_distance(p, obs)
                min_dis = min(min_dis, d)

                if point_in_obs(p, obs):
                    hit_num += 1
                elif d < 1.5:
                    safe_penalty += (1.5 - d) ** 2

    # 3. 平滑性，拐角越大惩罚越大
    turn_penalty = 0.0
    for i in range(1, len(path) - 1):
        a = path[i] - path[i - 1]
        b = path[i + 1] - path[i]
        na = np.linalg.norm(a)
        nb = np.linalg.norm(b)

        if na > 1e-12 and nb > 1e-12:
            cos_v = np.dot(a, b) / (na * nb)
            cos_v = np.clip(cos_v, -1.0, 1.0)
            angle = math.acos(cos_v)
            turn_penalty += angle * angle

    ans = path_len + 1000.0 * hit_num + 30.0 * safe_penalty + 1.5 * turn_penalty

    if need_detail:
        detail = {
            "length": float(path_len),
            "collision_samples": float(hit_num),
            "clearance_penalty": float(safe_penalty),
            "smoothness": float(turn_penalty),
            "min_clearance": float(min_dis),
        }
        return float(ans), detail

    return float(ans)


def run_de(seed, pop_num=25, iter_num=80, F=0.5, CR=0.9, improve=False):
    """差分进化算法。improve=True 时使用随机 F，作为改进算法。"""
    np.random.seed(seed)

    pop = lower + (upper - lower) * np.random.rand(pop_num, dim)
    fit = np.array([cal_value(x) for x in pop])

    best_id = np.argmin(fit)
    best_x = pop[best_id].copy()
    best_y = float(fit[best_id])
    curve = [best_y]

    for _ in range(iter_num):
        for i in range(pop_num):
            # 随机选择 r1、r2、r3，不能和当前个体重复
            ids = list(range(pop_num))
            ids.remove(i)
            r1, r2, r3 = np.random.choice(ids, 3, replace=False)

            if improve:
                now_F = 0.4 + 0.5 * np.random.rand()
            else:
                now_F = F

            # 变异
            v = pop[r1] + now_F * (pop[r2] - pop[r3])
            v = np.clip(v, lower, upper)

            # 交叉
            mask = np.random.rand(dim) < CR
            mask[np.random.randint(dim)] = True
            u = np.where(mask, v, pop[i])

            # 选择
            u_fit = cal_value(u)
            if u_fit <= fit[i]:
                pop[i] = u
                fit[i] = u_fit

                if u_fit < best_y:
                    best_y = float(u_fit)
                    best_x = u.copy()

        curve.append(best_y)

    best_value, detail = cal_value(best_x, need_detail=True)

    return {
        "seed": seed,
        "best_vec": best_x,
        "best_path": get_path(best_x),
        "best_value": best_value,
        "curve": np.array(curve),
        "detail": detail,
    }


def get_stat(res_list):
    vals = np.array([r["best_value"] for r in res_list])
    lens = np.array([r["detail"]["length"] for r in res_list])
    cols = np.array([r["detail"]["collision_samples"] for r in res_list])

    return {
        "best": float(vals.min()),
        "mean": float(vals.mean()),
        "std": float(vals.std(ddof=1)),
        "worst": float(vals.max()),
        "mean_length": float(lens.mean()),
        "success_rate": float(np.mean(cols == 0.0)),
    }


def draw_map(save_path):
    fig, ax = plt.subplots(figsize=(6.5, 6), dpi=200)

    for obs in obstacles:
        xmin, xmax, ymin, ymax = obs
        ax.add_patch(Rectangle(
            (xmin, ymin), xmax - xmin, ymax - ymin,
            alpha=0.35, edgecolor="black"
        ))

    ax.scatter(start[0], start[1], s=80, marker="o", label="start")
    ax.scatter(goal[0], goal[1], s=120, marker="*", label="goal")

    for x in ctrl_x:
        ax.axvline(x, linestyle=":", linewidth=0.7, alpha=0.7)

    ax.set_xlim(map_xlim)
    ax.set_ylim(map_ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_title("map and obstacles")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def draw_path(res, save_path, title):
    fig, ax = plt.subplots(figsize=(6.5, 6), dpi=200)

    for obs in obstacles:
        xmin, xmax, ymin, ymax = obs
        ax.add_patch(Rectangle(
            (xmin, ymin), xmax - xmin, ymax - ymin,
            alpha=0.35, edgecolor="black"
        ))

    path = res["best_path"]
    ax.plot(path[:, 0], path[:, 1], marker="o", linewidth=2, label="path")
    ax.scatter(start[0], start[1], s=80, marker="o", label="start")
    ax.scatter(goal[0], goal[1], s=120, marker="*", label="goal")

    ax.set_xlim(map_xlim)
    ax.set_ylim(map_ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x / m")
    ax.set_ylabel("y / m")
    ax.set_title(title)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def draw_curve(de_res, new_res, save_path):
    de_curve = np.vstack([r["curve"] for r in de_res])
    new_curve = np.vstack([r["curve"] for r in new_res])

    fig, ax = plt.subplots(figsize=(7, 4.8), dpi=200)
    ax.plot(de_curve.mean(axis=0), label="DE")
    ax.plot(new_curve.mean(axis=0), label="improved DE")
    ax.set_xlabel("generation")
    ax.set_ylabel("best value")
    ax.set_title("average convergence curve")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def draw_sensitivity(df, save_path):
    fig, ax = plt.subplots(figsize=(7, 4.8), dpi=200)
    ax.errorbar(df["pop_size"], df["mean"], yerr=df["std"], marker="o", capsize=4)
    ax.set_xlabel("population size")
    ax.set_ylabel("objective value")
    ax.set_title("population size sensitivity")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def main():
    out_dir = "result"
    os.makedirs(out_dir, exist_ok=True)

    # 20 次独立运行
    seeds = list(range(2026070401, 2026070421))
    de_res = [run_de(s, pop_num=25, iter_num=80, F=0.5, CR=0.9, improve=False) for s in seeds]
    new_res = [run_de(s, pop_num=25, iter_num=80, F=0.5, CR=0.9, improve=True) for s in seeds]

    rows = []
    for i, (a, b) in enumerate(zip(de_res, new_res), start=1):
        rows.append({
            "run": i,
            "seed": a["seed"],
            "DE_best_value": a["best_value"],
            "DE_path_length": a["detail"]["length"],
            "DE_collision_samples": a["detail"]["collision_samples"],
            "Improved_best_value": b["best_value"],
            "Improved_path_length": b["detail"]["length"],
            "Improved_collision_samples": b["detail"]["collision_samples"],
        })

    pd.DataFrame(rows).to_csv(
        os.path.join(out_dir, "20_runs_results.csv"),
        index=False,
        encoding="utf-8-sig"
    )

    summary = pd.DataFrame([
        {"algorithm": "DE", **get_stat(de_res)},
        {"algorithm": "Improved DE", **get_stat(new_res)}
    ])
    summary.to_csv(os.path.join(out_dir, "summary_results.csv"), index=False, encoding="utf-8-sig")

    # 参数敏感性分析
    sens_rows = []
    for pop_num in [10, 25, 40]:
        tmp = [
            run_de(s + pop_num * 1000, pop_num=pop_num, iter_num=80, F=0.5, CR=0.9, improve=False)
            for s in seeds
        ]
        sens_rows.append({"pop_size": pop_num, **get_stat(tmp)})

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(os.path.join(out_dir, "population_sensitivity.csv"), index=False, encoding="utf-8-sig")

    best_de = min(de_res, key=lambda r: r["best_value"])
    best_new = min(new_res, key=lambda r: r["best_value"])

    best_path = pd.DataFrame(best_new["best_path"], columns=["x", "y"])
    best_path.insert(0, "point", ["S"] + [f"P{i}" for i in range(1, dim + 1)] + ["G"])
    best_path.to_csv(os.path.join(out_dir, "best_path_coordinates.csv"), index=False, encoding="utf-8-sig")

    # 画图
    draw_map(os.path.join(out_dir, "fig1_environment.png"))
    draw_path(best_de, os.path.join(out_dir, "fig2_de_best_path.png"), "best path by DE")
    draw_path(best_new, os.path.join(out_dir, "fig3_improved_de_best_path.png"), "best path by improved DE")
    draw_curve(de_res, new_res, os.path.join(out_dir, "fig4_convergence.png"))
    draw_sensitivity(sens_df, os.path.join(out_dir, "fig5_population_sensitivity.png"))

    curve_df = pd.DataFrame({
        "generation": np.arange(len(de_res[0]["curve"])),
        "DE_mean_curve": np.vstack([r["curve"] for r in de_res]).mean(axis=0),
        "Improved_mean_curve": np.vstack([r["curve"] for r in new_res]).mean(axis=0),
    })
    curve_df.to_csv(os.path.join(out_dir, "average_convergence_curves.csv"), index=False, encoding="utf-8-sig")

    print("结果已经保存到 result 文件夹")
    print(summary)
    print(sens_df)
    print(best_path)


if __name__ == "__main__":
    main()
