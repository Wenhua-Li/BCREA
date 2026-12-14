# -*- coding: utf-8 -*-
"""Fig. S5 不确定实现误识别下的切换质量：误识别率 → 在线选用方案的期望值。

RC 是正确识别不确定实现时方案子集的最坏目标值，不是任意识别规则下的概率保证。
图中显示，10% 误识别时保留 94–99% 的（正确识别 − RC）增益；replay 均值
用于评估识别误差的影响，不改写 RC 的原始定义。
数据契约（v3 分析层，纯后处理，无新优化搜索）：
- 20261013_v3_analysis/v3_ident_replay.csv（analyze_v3_ident.py）：
  bcrea_band m=5 子集，6 个代表实例 × 5 种子，两误差模型（uniform 完全错认 /
  shared 认出一个退化分量），p∈{0,…,1}，每个实例—种子对 400 次 Monte Carlo；
  rc_floor 行 = 正确识别时的子集 RC（p 列无意义，恒 0）。
- n：30 个实例—种子对/规模；曲线取中位数，阴影为 IQR。
- rc_floor 行与 v3_menu_switch.csv（bcrea_band、m=5）的 menu_rc 逐规模核对，必须一致。
运行：py -3.11 figures/figS5_ident.py
"""
import style
style.apply()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_panel_alignment import require_matplotlib_panel_alignment  # noqa: E402

io = style.load_io()

P_GRID = [0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
MODELS = (("uniform", "uniformly wrong realization"), ("shared", "one degraded component shared"))


def check_rc_floor(d: pd.DataFrame) -> None:
    """rc_floor 行必须等于 v3_menu_switch.csv 里 bcrea_band、m=5 的子集 RC。

    分析层按规模给出 10 个实例—种子对的中位数与四分位，这里按同口径重算再比；
    产物保留 4 位小数，故对重算值取同样的舍入后再比。"""
    sw = io.load_analysis("v3_menu_switch")
    sw = sw[(sw.method == "bcrea_band") & (sw.m == 5)]
    per_unit = sw.groupby(["n_target", "instance", "seed"])["menu_rc"].max().reset_index()
    for n in io.SCALES:
        row = d[(d.n_target == n) & (d.model == "rc_floor")].iloc[0]
        v = per_unit[per_unit.n_target == n]["menu_rc"].to_numpy()
        assert int(row.n_units) == len(v), \
            f"rc_floor 单元数不符（{n} tgt）: {row.n_units} vs {len(v)}"
        got = np.array([row.mean_fielded_median, row.mean_fielded_q25, row.mean_fielded_q75])
        want = np.round([np.median(v), np.percentile(v, 25), np.percentile(v, 75)], 4)
        assert np.abs(got - want).max() < 1e-9, \
            f"rc_floor 与 v3_menu_switch.csv 的 menu_rc 不一致（{n} tgt）: {got} vs {want}"


def main() -> None:
    style.require_analysis()
    d = pd.read_csv(io.ANALYSIS_DIR / "v3_ident_replay.csv")
    check_rc_floor(d)
    style.QA_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(style.DOUBLE_COL, 56 * style.MM))
    for ax, (model, label) in zip(axes, MODELS):
        for n in io.SCALES:
            g = d[(d.n_target == n) & (d.model == model)].sort_values("p")
            floor = d[(d.n_target == n) & (d.model == "rc_floor")]["mean_fielded_median"].iloc[0]
            perf = d[(d.n_target == n) & (d.model == "perfect")]["mean_fielded_median"].iloc[0]
            gap = perf - floor
            scale = style.SCALE[n]
            # 归一化为 retention，使三个规模共用纵轴时 rho 的效应仍可见
            y = (g.mean_fielded_median - floor) / gap
            ylo = (g.mean_fielded_q25 - floor) / gap
            yhi = (g.mean_fielded_q75 - floor) / gap
            ax.plot(g.p, y, color=scale["color"], lw=style.LW_DATA,
                    marker=scale["marker"], ms=3.5, mfc="white", mew=0.8, zorder=3)
            ax.fill_between(g.p, ylo, yhi,
                            color=scale["color"], alpha=0.18, lw=0, zorder=2)
        ax.axhline(0.0, color="#666666", ls=(0, (1.2, 1.5)), lw=style.LW_REF, zorder=2)
        ax.axhline(1.0, color="#666666", ls=(0, (0.6, 1.4)), lw=style.LW_REF, zorder=2)
        ax.set_ylim(-0.05, 1.08)
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xlabel("identification error rate $\\rho$")
        ax.set_title(label, fontsize=9, pad=4)
        ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xticklabels(["0.0", "0.2", "0.4", "0.6", "0.8", "1.0"])
        ax.set_xlim(-0.02, 1.02)
    axes[0].set_ylabel("retention of switching gain over RC")
    handles = [
        plt.Line2D([], [], color="#666666", lw=style.LW_DATA, marker="s", ms=3.5,
                   mfc="white", mew=0.8, label="Selected-plan median (shaded IQR)"),
        plt.Line2D([], [], color="#666666", ls=(0, (1.2, 1.5)), lw=style.LW_REF,
                   label="RC (correct identification)"),
    ]
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=2, fontsize=8,
               handlelength=2.2, columnspacing=2.0, bbox_to_anchor=(0.5, 0.0))
    scale_handles = [
        plt.Line2D([], [], color=style.SCALE[n]["color"], lw=style.LW_DATA,
                   marker=style.SCALE[n]["marker"], ms=3.5, mfc="white", mew=0.8,
                   label=f"{n} targets") for n in io.SCALES
    ]
    fig.legend(handles=scale_handles, frameon=False, loc="upper center", ncol=3,
               fontsize=8, handlelength=1.6, columnspacing=1.6, bbox_to_anchor=(0.5, 1.0))
    for i, ax in enumerate(axes):
        style.panel_tag(ax, f"({chr(ord('a') + i)})", dx=-0.16, dy=1.06)
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.32, top=0.80, wspace=0.34)
    require_matplotlib_panel_alignment(
        fig, json_out=str(style.QA_DIR / "figS5_ident.alignment.json"),
        overlay_svg=str(style.QA_DIR / "figS5_ident.alignment.svg"),
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=False)
    style.save(fig, "figS5_ident")
    for n in io.SCALES:
        g = d[(d.n_target == n) & (d.model == "uniform")]
        print(f"{n} tgt uniform: " + ", ".join(f"p={p}: {v:.2f}" for p, v in zip(g.p, g.mean_fielded_median)))


if __name__ == "__main__":
    main()
