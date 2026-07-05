# -*- coding: utf-8 -*-
# 智能优化技术课程报告代码
# 题目：基于智能优化算法的校园快递驿站选址优化研究
# 这里使用差分进化算法求快递驿站的二维坐标，使加权距离总和最小

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 校园服务点数据：编号，x坐标，y坐标，日均需求量
point_data = np.array([
    [1, 5, 12, 120],
    [2, 10, 25, 180],
    [3, 15, 8, 100],
    [4, 18, 20, 150],
    [5, 22, 5, 80],
    [6, 25, 18, 160],
    [7, 30, 10, 140],
    [8, 32, 28, 110],
    [9, 38, 15, 170],
    [10, 42, 25, 190]
], dtype=float)

pos = point_data[:, 1:3]
need = point_data[:, 3]
low = np.array([0.0, 0.0])
high = np.array([50.0, 30.0])


def cal_value(xy):
    """计算某个快递驿站位置的加权距离总和"""
    dis = np.sqrt(np.sum((pos - xy) ** 2, axis=1))
    return float(np.sum(need * dis))


def run_de(seed, pop_num=20, iter_num=40, F=0.5, CR=0.9, improved=False):
    """运行一次差分进化算法"""
    rng = np.random.default_rng(seed)
    pop = low + (high - low) * rng.random((pop_num, 2))
    fit = np.array([cal_value(p) for p in pop])

    best_id = int(np.argmin(fit))
    best_x = pop[best_id].copy()
    best_y = float(fit[best_id])
    curve = [best_y]

    for g in range(iter_num):
        for i in range(pop_num):
            ids = [j for j in range(pop_num) if j != i]

            if improved:
                # 改进版本：加入当前最优个体的引导，同时F随机变化
                r1, r2 = rng.choice(ids, 2, replace=False)
                now_F = 0.4 + 0.5 * rng.random()
                mutant = pop[i] + 0.5 * (best_x - pop[i]) + now_F * (pop[r1] - pop[r2])
            else:
                # 原始DE/rand/1/bin
                r1, r2, r3 = rng.choice(ids, 3, replace=False)
                mutant = pop[r1] + F * (pop[r2] - pop[r3])

            mutant = np.clip(mutant, low, high)

            # 二项交叉
            cross = rng.random(2) < CR
            cross[rng.integers(2)] = True
            trial = np.where(cross, mutant, pop[i])

            trial_y = cal_value(trial)
            if trial_y <= fit[i]:
                pop[i] = trial
                fit[i] = trial_y
                if trial_y < best_y:
                    best_y = float(trial_y)
                    best_x = trial.copy()

        curve.append(best_y)

    return {
        "best_x": best_x[0],
        "best_y": best_x[1],
        "best_value": best_y,
        "curve": np.array(curve),
        "pop_num": pop_num,
        "iter_num": iter_num,
        "F": F,
        "CR": CR,
        "improved": improved
    }


def summary(ans_list):
    vals = np.array([a["best_value"] for a in ans_list])
    xs = np.array([a["best_x"] for a in ans_list])
    ys = np.array([a["best_y"] for a in ans_list])
    return {
        "best": float(vals.min()),
        "mean": float(vals.mean()),
        "std": float(vals.std(ddof=1)),
        "worst": float(vals.max()),
        "mean_x": float(xs.mean()),
        "mean_y": float(ys.mean())
    }


def save_figs(orig, imp, sens_df, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Noto Sans CJK SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # 图1：需求点分布图
    plt.figure(figsize=(6.2, 4.6), dpi=180)
    plt.scatter(pos[:, 0], pos[:, 1], s=need * 1.2, alpha=0.65, label="需求点")
    for i, (x, y, w) in enumerate(zip(pos[:, 0], pos[:, 1], need), start=1):
        plt.text(x + 0.4, y + 0.3, str(i), fontsize=9)
    plt.xlim(0, 50); plt.ylim(0, 30)
    plt.xlabel("X坐标"); plt.ylabel("Y坐标")
    plt.title("校园服务区域需求点分布")
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig1_demand_points.png"))
    plt.close()

    # 找到改进算法中最好的一次
    best_imp = min(imp, key=lambda z: z["best_value"])

    # 图2：最优位置图
    plt.figure(figsize=(6.2, 4.6), dpi=180)
    plt.scatter(pos[:, 0], pos[:, 1], s=need * 1.0, alpha=0.55, label="服务区域")
    plt.scatter(best_imp["best_x"], best_imp["best_y"], marker="*", s=260, label="最优驿站位置")
    for i, (x, y) in enumerate(pos[:, :2], start=1):
        plt.text(x + 0.4, y + 0.3, str(i), fontsize=9)
    plt.xlim(0, 50); plt.ylim(0, 30)
    plt.xlabel("X坐标"); plt.ylabel("Y坐标")
    plt.title("最优快递驿站位置示意图")
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig2_best_station.png"))
    plt.close()

    # 图3：收敛曲线
    oc = np.vstack([a["curve"] for a in orig])
    ic = np.vstack([a["curve"] for a in imp])
    plt.figure(figsize=(6.4, 4.4), dpi=180)
    plt.plot(oc.mean(axis=0), label="原始DE")
    plt.plot(ic.mean(axis=0), label="改进DE")
    plt.xlabel("迭代代数")
    plt.ylabel("当前最优目标函数值")
    plt.title("20次独立运行的平均收敛曲线")
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig3_convergence.png"))
    plt.close()

    # 图4：种群规模敏感性
    plt.figure(figsize=(6.4, 4.4), dpi=180)
    plt.errorbar(sens_df["pop_num"], sens_df["mean"], yerr=sens_df["std"], marker="o", capsize=4)
    plt.xlabel("种群规模 NP")
    plt.ylabel("目标函数值均值 ± 标准差")
    plt.title("种群规模敏感性分析")
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig4_sensitivity.png"))
    plt.close()

    # 图5：原算法与改进算法对比
    s1 = summary(orig)
    s2 = summary(imp)
    plt.figure(figsize=(5.5, 4.2), dpi=180)
    plt.bar(["原始DE", "改进DE"], [s1["mean"], s2["mean"]])
    plt.ylabel("20次运行目标函数均值")
    plt.title("原算法与改进算法结果对比")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig5_compare_bar.png"))
    plt.close()


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_dir = os.path.join(base_dir, "results")
    fig_dir = os.path.join(base_dir, "figs")
    os.makedirs(out_dir, exist_ok=True)

    seeds = list(range(2026070501, 2026070521))
    orig = [run_de(s, pop_num=20, iter_num=40, F=0.5, CR=0.9, improved=False) for s in seeds]
    imp = [run_de(s, pop_num=20, iter_num=40, F=0.5, CR=0.9, improved=True) for s in seeds]

    rows = []
    for k, (a, b) in enumerate(zip(orig, imp), start=1):
        rows.append({
            "run": k,
            "seed": seeds[k-1],
            "DE_x": a["best_x"],
            "DE_y": a["best_y"],
            "DE_value": a["best_value"],
            "Improved_x": b["best_x"],
            "Improved_y": b["best_y"],
            "Improved_value": b["best_value"]
        })
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "20_runs_results.csv"), index=False, encoding="utf-8-sig")

    summary_df = pd.DataFrame([
        {"algorithm": "原始DE", **summary(orig)},
        {"algorithm": "改进DE", **summary(imp)}
    ])
    summary_df.to_csv(os.path.join(out_dir, "summary_results.csv"), index=False, encoding="utf-8-sig")

    sens_rows = []
    for pnum in [10, 20, 30, 40]:
        tmp = [run_de(s + pnum * 100, pop_num=pnum, iter_num=40, F=0.5, CR=0.9, improved=False) for s in seeds]
        sens_rows.append({"pop_num": pnum, **summary(tmp)})
    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(os.path.join(out_dir, "population_sensitivity.csv"), index=False, encoding="utf-8-sig")

    curves_df = pd.DataFrame({
        "generation": np.arange(len(orig[0]["curve"])),
        "DE_mean_curve": np.vstack([a["curve"] for a in orig]).mean(axis=0),
        "Improved_mean_curve": np.vstack([a["curve"] for a in imp]).mean(axis=0)
    })
    curves_df.to_csv(os.path.join(out_dir, "average_convergence_curves.csv"), index=False, encoding="utf-8-sig")

    best_one = min(imp, key=lambda z: z["best_value"])
    pd.DataFrame([{
        "best_x": best_one["best_x"],
        "best_y": best_one["best_y"],
        "best_value": best_one["best_value"]
    }]).to_csv(os.path.join(out_dir, "best_station_result.csv"), index=False, encoding="utf-8-sig")

    save_figs(orig, imp, sens_df, fig_dir)

    print("实验完成，结果保存在 results 和 figs 文件夹中。")
    print(summary_df.round(6).to_string(index=False))
    print(sens_df.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
