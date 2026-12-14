# -*- coding: utf-8 -*-
"""Fig.4 六方法共同解码预算比较：相对 BCREA (band) 的逐对差值（v3 正式批次）。

所有方法使用 D=9000N 的共同解码预算。本图按 STYLE.md"配对比较优先展示配对差"，
以 BCREA (band) 为零点，画每个对手在同一实例—种子对上的两项差值：
横轴 = 名义最优值之差，纵轴 = 五方案子集 RC5 之差（单位均为 expected destroyed targets）。
因此读者能直接看到 Table V 上标的依据：配对差的方向不必与边际中位数一致。
sampled worst-case 在主要设置的 RC5 更强；BCREA 的区别在于搜索中成对容差的名义让步上限。
数据契约（30 实例×6 方法×10 种子；主要设置 δ=0.3、Γ=2）：
- 名义最优：20261013_v3_analysis/v3_nominal.csv 的 best_nominal。
- RC5：v3_rc.csv 的 rc5 = 在名义容差带成员中贪心选择至多 5 个方案，在 66 个 Γ=2
  实现上的 min_s max_{x∈X5} f_s(x)（analyze_v3.py 的 M_RC=5）。
- pools 内 deg_wc 使用各方法自己的训练评分集，不能直接跨方法比较；本图因此只用
  公共 scans 的分析层，而不是候选池自评。
- 布局：1×3 三规模列，逐对小点 + 方法中位（IQR 杠）；nominal 池的 RC5 差值（中位
  −2.91/−4.43/−4.48）超出纵轴范围，沿下边框用三角标出其横轴位置并标注中位数。
  预算断言为 actual_decode_evals ≤ 9000N。
统计：逐对差值的中位数+IQR；配对检验在 Table S3。
运行：py -3.11 figures/fig4_comparison.py
"""
import style
style.apply()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from audit_panel_alignment import require_matplotlib_panel_alignment

io = style.load_io()
C = style.OI

OPPONENTS = ["nominal_kcea", "pessimistic_resolve", "nsga2",
             "sampled_worst_case", "bcrea_strict"]
REFERENCE = "bcrea_band"


def load_pairs():
    """逐对差值表：instance/seed/scale/opponent/d_nominal/d_rc5，附带预算核对。"""
    nom = io.load_analysis("v3_nominal")
    rc = io.load_analysis("v3_rc")
    df = nom.merge(rc[["instance", "method", "seed", "rc5"]],
                   on=["instance", "method", "seed"], how="inner", validate="one_to_one")
    assert len(df) == 1800, f"逐 run 行数 {len(df)} != 1800"
    df["method"] = df.method.map(io.PREFIX_METHOD)
    assert df.method.notna().all(), "分析层出现未知方法前缀"
    assert set(df.method) == set(io.METHODS), sorted(set(df.method))
    cap = 9000 * df.n_target
    assert (df.actual_decode_evals <= cap).all(), "实际解码量超过 9000·N 预算"
    short = float((cap - df.actual_decode_evals).max() / cap.max())
    assert short < 0.01, f"预算利用率缺口过大: {short:.3%}"

    w = df.pivot_table(index=["instance", "seed", "n_target"], columns="method",
                       values=["best_nominal", "rc5"])
    rows = []
    for opp in OPPONENTS:
        dx = w["best_nominal"][opp] - w["best_nominal"][REFERENCE]
        dy = w["rc5"][opp] - w["rc5"][REFERENCE]
        for (inst, seed, n), x, y in zip(w.index, dx.to_numpy(), dy.to_numpy()):
            rows.append({"instance": inst, "seed": seed, "n_target": n,
                         "opponent": opp, "d_nominal": float(x), "d_rc5": float(y)})
    out = pd.DataFrame(rows)
    assert len(out) == 300 * len(OPPONENTS)
    return out


def mstyle(method: str) -> dict:
    """band 实心、strict 空心菱形：同蓝色族的第二重区分（STYLE.md 第三节）。"""
    spec = style.METHOD[method]
    if method == "bcrea_strict":
        return {"marker": spec["marker"], "mfc": "white", "mec": spec["color"]}
    return {"marker": spec["marker"], "mfc": spec["color"], "mec": spec["color"]}


def scatter_panel(ax, sub, n_target: int):
    robust = sub[sub.opponent != "nominal_kcea"]
    x_all = sub.d_nominal.to_numpy(float)
    y_rob = robust.d_rc5.to_numpy(float)
    xpad = 0.08 * max(float(x_all.max() - x_all.min()), 0.4)
    ypad = 0.10 * float(y_rob.max() - y_rob.min())
    xlim = (float(x_all.min()) - xpad, float(x_all.max()) + xpad)
    ylim = (float(y_rob.min()) - ypad, float(y_rob.max()) + ypad)

    ax.axhline(0.0, color="#555555", lw=style.LW_REF, ls="--", zorder=1)
    ax.axvline(0.0, color="#555555", lw=style.LW_REF, ls="--", zorder=1)
    for opp in OPPONENTS:
        if opp == "nominal_kcea":
            continue
        s = sub[sub.opponent == opp]
        spec = style.METHOD[opp]
        ax.plot(s.d_nominal, s.d_rc5, ls="", marker=spec["marker"], ms=1.7,
                mfc=spec["color"], mec="none", alpha=0.22, zorder=2)
        xm, ym = float(s.d_nominal.median()), float(s.d_rc5.median())
        xq = np.quantile(s.d_nominal, [0.25, 0.75])
        yq = np.quantile(s.d_rc5, [0.25, 0.75])
        st = mstyle(opp)
        ax.errorbar([xm], [ym], xerr=[[xm - xq[0]], [xq[1] - xm]],
                    yerr=[[ym - yq[0]], [yq[1] - ym]], fmt=st["marker"], ms=5.4,
                    mfc=st["mfc"], mec=st["mec"], mew=1.1,
                    ecolor=spec["color"], elinewidth=1.2, capsize=2.0,
                    capthick=1.2, zorder=5)

    # nominal 池的 RC5 差值全部在画面之下：沿下边框标出横轴位置与中位数
    s = sub[sub.opponent == "nominal_kcea"]
    col = style.METHOD["nominal_kcea"]["color"]
    ax.plot(s.d_nominal, np.full(len(s), ylim[0]), ls="", marker="^", ms=2.4,
            mfc=col, mec="none", alpha=0.45, clip_on=False, zorder=3)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_title(f"{n_target} targets", fontsize=9, pad=4)
    ax.grid(True, axis="both")


def main():
    style.require_analysis()
    style.QA_DIR.mkdir(parents=True, exist_ok=True)
    df = load_pairs()

    fig = plt.figure(figsize=(style.DOUBLE_COL, 58 * style.MM))
    gs = fig.add_gridspec(1, 3, left=0.068, right=0.995, bottom=0.20, top=0.80, wspace=0.28)
    axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    for i, (ax, n) in enumerate(zip(axes, io.SCALES)):
        scatter_panel(ax, df[df.n_target == n], n)
        style.panel_tag(ax, f"({chr(ord('a') + i)})", dx=-0.02, dy=1.06)
    axes[0].set_ylabel("$\\mathrm{RC}_5$ difference vs BCREA (band)")

    fig.text(0.53, 0.045, "Nominal-best difference vs BCREA (band)",
             ha="center", va="center", fontsize=9)
    handles = [Line2D([], [], ls="", ms=5.0, label=style.METHOD[m]["label"],
                      marker=mstyle(m)["marker"], mfc=mstyle(m)["mfc"],
                      mec=mstyle(m)["mec"], mew=0.9)
               for m in OPPONENTS]
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=8,
               bbox_to_anchor=(0.53, 0.995), frameon=False, handletextpad=0.35,
               handlelength=1.2, columnspacing=0.9, borderaxespad=0.0)

    require_matplotlib_panel_alignment(
        fig, json_out=str(style.QA_DIR / "fig4_comparison.alignment.json"),
        overlay_svg=str(style.QA_DIR / "fig4_comparison.alignment.svg"),
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=False)
    style.save(fig, "fig4_comparison")

    for n in io.SCALES:
        sub = df[df.n_target == n]
        print(f"[fig4] N={n}: pairs per opponent={len(sub) // len(OPPONENTS)}")
        for m in OPPONENTS:
            s = sub[sub.opponent == m]
            print(f"       {m:22s} d_nominal med={s.d_nominal.median():6.2f}  "
                  f"d_rc5 med={s.d_rc5.median():6.2f}  "
                  f"RC5 W/L/T={int((s.d_rc5 < -1e-9).sum())}/"
                  f"{int((s.d_rc5 > 1e-9).sum())}/{int((s.d_rc5.abs() <= 1e-9).sum())}"
                  " (from BCREA's perspective)")


if __name__ == "__main__":
    main()
