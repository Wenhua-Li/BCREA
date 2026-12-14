# -*- coding: utf-8 -*-
"""Fig.7 切换实验：固定方案、nominal 子集切换、BCREA 子集切换相对逐实现重解的损失。

比较预计算子集切换、固定方案和逐实现重新优化；三种策略与正文 V-F 及 Table VI 一致，
都以重解为零点。自本版起改为单栏图，箱体用 白/浅灰/蓝 三种填充保证灰度打印可分。
数据契约（v3 分析层，全部实测或存档，无外推）：
- 逐实现配对质量差：20261013_v3_analysis/v3_menu_switch.csv（6 实例 × 5 种子 × 66 实现），
  m=5；损失 = reopt_best − 策略值（expected destroyed targets，越小越好）：
  nominal_stick_qual = nominal 池名义最优单方案（全并列时按存储顺序取第一个）；
  method=nominal 的 switch_qual = nominal 池五方案子集切换；
  method=bcrea_band 的 switch_qual = BCREA (band) 五方案子集切换。
- 100 目标所有重解均达到 72.0 资源上限，因此"打平"表示子集也达到 72.0。
- n：逐实现配对 660/规模。
统计：中位数+IQR；图注使用脚本打印的计数。
运行：py -3.11 figures/fig7_switching.py
"""
import style
style.apply()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_panel_alignment import require_matplotlib_panel_alignment

io = style.load_io()
C = style.OI

MENU_M = 5
# key 由 (method, 列名) 组成；fill/edge/median 分开指定以保证灰度可分
STRATEGIES = (
    ("nominal_stick_qual", "bcrea_band", "Fixed nominal plan",
     "#ffffff", style.METHOD["nominal_kcea"]["color"], style.METHOD["nominal_kcea"]["color"]),
    ("switch_qual", "nominal", "Nominal subset",
     "#d9d9d9", "#666666", "#333333"),
    ("switch_qual", "bcrea_band", "BCREA subset",
     style.METHOD["bcrea_band"]["color"], style.METHOD["bcrea_band"]["color"], "#ffffff"),
)
JITTER_ANGLE = 2.39996323          # 黄金角：确定性抖动，重跑逐点一致


def load_switch() -> dict:
    s = io.load_analysis("v3_menu_switch")
    s = s[s.m == MENU_M]
    band = s[s.method == "bcrea_band"]
    nom = s[s.method == "nominal"]
    assert len(band) == len(nom) == 6 * 5 * 66, "切换配对行数应为 1980/方法"
    key = ["instance", "seed", "corner_idx"]
    chk = band[key + ["reopt_best"]].merge(nom[key + ["reopt_best"]], on=key,
                                           suffixes=("_b", "_n"), validate="one_to_one")
    assert np.allclose(chk.reopt_best_b, chk.reopt_best_n), "两方法的重解参照不一致"
    out = {}
    for n in io.SCALES:
        per = {}
        for col, method, _label, _f, _e, _med in STRATEGIES:
            src = band if method == "bcrea_band" else nom
            g = src[src.n_target == n]
            per[col + ":" + method] = (g.reopt_best - g[col]).to_numpy(float)
        out[n] = per
    return out


def panel_loss(ax, d: dict, ylim: float):
    centers = np.arange(len(io.SCALES)) * 3.4
    offsets = np.linspace(-0.85, 0.85, len(STRATEGIES))
    for center, n_target in zip(centers, io.SCALES):
        for i, (col, method, _label, face, edge, medc) in enumerate(STRATEGIES):
            v = d[n_target][col + ":" + method]
            pos = center + offsets[i]
            bp = ax.boxplot([v], positions=[pos], widths=0.62, showfliers=False,
                            whis=(5, 95), patch_artist=True)
            for box in bp["boxes"]:
                box.set(facecolor=face, edgecolor=edge, linewidth=0.9)
            for part in ("whiskers", "caps"):
                for line in bp[part]:
                    line.set(color=edge, linewidth=0.8)
            for line in bp["medians"]:
                line.set(color=medc, linewidth=1.6)
            x = pos + 0.17 * np.sin(np.arange(v.size) * JITTER_ANGLE)
            ax.plot(x, v, ls="", marker="o", ms=1.1, mfc=edge, mec="none",
                    alpha=0.20, zorder=1)
    ax.set_xticks(centers, [
        f"{n} targets\n($n$={len(d[n]['switch_qual:bcrea_band'])} realizations)"
        for n in io.SCALES
    ])
    ax.set_xlim(centers[0] - 1.3, centers[-1] + 1.3)
    ax.set_ylim(-0.1, ylim)
    ax.set_ylabel("loss vs re-optimization (expected destroyed targets)")
    ax.tick_params(axis="x", pad=3)


def main():
    style.require_analysis()
    style.QA_DIR.mkdir(parents=True, exist_ok=True)
    sw = load_switch()

    ymax = max(float(np.quantile(v, 0.995)) for n in io.SCALES for v in sw[n].values())

    fig = plt.figure(figsize=(style.SINGLE_COL, 62 * style.MM))
    ax = fig.add_axes([0.14, 0.20, 0.84, 0.60])
    panel_loss(ax, sw, ymax)

    handles = [plt.Line2D([], [], marker="s", ls="", ms=5, mfc=face, mec=edge,
                          mew=0.9, label=lab)
               for _c, _m, lab, face, edge, _med in STRATEGIES]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 0.995), handlelength=1.0, handletextpad=0.4,
               columnspacing=0.8)

    require_matplotlib_panel_alignment(
        fig, json_out=str(style.QA_DIR / "fig7_switching.alignment.json"),
        overlay_svg=str(style.QA_DIR / "fig7_switching.alignment.svg"),
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=False)
    style.save(fig, "fig7_switching")

    for n in io.SCALES:
        msg = [f"[fig7] N={n}: realizations={len(sw[n]['switch_qual:bcrea_band'])}"]
        for col, method, label, _f, _e, _med in STRATEGIES:
            v = sw[n][col + ":" + method]
            msg.append(f"{label}: med {np.median(v):.2f} IQR "
                       f"{np.quantile(v, 0.25):.2f}-{np.quantile(v, 0.75):.2f}")
        v = sw[n]["switch_qual:bcrea_band"]
        msg.append(f"BCREA subset ties reopt {np.mean(np.abs(v) <= 1e-9) * 100:.1f}%")
        print(" | ".join(msg))


if __name__ == "__main__":
    main()
