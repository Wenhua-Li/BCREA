# -*- coding: utf-8 -*-
"""Fig.5 方案子集大小：100 目标下少量方案即可保持整池 RC。

数据契约（v3 正式批次 + 分析层）：scans 的 cells.d30_g2.objsS 现算
（io.greedy_rc_select 取 10 个成员，逐前缀算 min_s max_{x∈X_m} f_s(x)）；
三方法 nominal/band/strict × 三规模的数据仍全部加载并打印，图中只画 100 目标。
纵轴画"相对整池 RC 的缺口" RC(m) − rc_full_pool（≤0），y=0 即整池 RC；
最优单方案最坏目标值（best single-plan worst-case value）以点线给出（与整池 RC 的差，gap>0.05 时画）。
脚本内与 20261013_v3_analysis/v3_rc.csv 的 rc5 逐 run 核对（必须逐位一致）。
统计：中位数+IQR；m=1,3,5,10 画 IQR，图注沿用脚本打印的计数。
运行：py -3.11 figures/fig5_menu.py
"""
import style
style.apply()
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from audit_panel_alignment import require_matplotlib_panel_alignment

io = style.load_io()

MENU_METHODS = ("nominal_kcea", "bcrea_band", "bcrea_strict")
M_MAX = 10
BAR_M = (1, 3, 5, 10)          # 画 IQR 的 m 值


def load_rc_curves() -> tuple[pd.DataFrame, int, int]:
    """逐 run 的 RC(m), m=1..M_MAX 与三规模；顺带核对 v3_rc.csv 的 rc5。

    不剔除 run：容差带只有 k 个成员时该 run 只贡献 m≤k 的点（曲线按 m 取可得样本）；
    返回 (表, 容差带内成员 <5 的 run 数, 容差带内成员 <10 的 run 数)。"""
    rows = []
    n_lt5 = n_lt10 = 0
    for method in MENU_METHODS:
        for n in io.SCALES:
            for inst in io.instances(n):
                for seed in io.SEEDS:
                    arr = io.scan_arrays(io.load_scan(method, inst, seed), "d30_g2")
                    S, eq = arr["objsS"], arr["eq_idx"]
                    n_lt5 += int(len(eq) < 5)
                    n_lt10 += int(len(eq) < M_MAX)
                    chosen = io.greedy_rc_select(S[:, eq], M_MAX)
                    cur = np.full(S.shape[0], -np.inf)
                    pool = float(arr["cell"]["rc_full_pool"])
                    single = float(arr["cell"]["best_single_wc"])
                    for k, idx in enumerate(chosen, 1):
                        cur = np.maximum(cur, S[:, eq[idx]])
                        rows.append({"method": method, "n_target": n, "instance": inst,
                                     "seed": seed, "m": k, "rc": float(cur.min()),
                                     "rc_pool": pool, "best_single": single})
    df = pd.DataFrame(rows)

    ref = io.load_analysis("v3_rc")
    ref["method"] = ref.method.map(io.PREFIX_METHOD)
    ref = ref[ref.method.isin(MENU_METHODS)]
    got = df[df.m == 5].set_index(["method", "instance", "seed"]).rc
    want = ref.set_index(["method", "instance", "seed"]).rc5
    joined = got.to_frame("got").join(want.rename("want"), how="inner")
    assert len(joined) == len(ref) - n_lt5, \
        f"rc5 核对行数不符: {len(joined)} vs {len(ref)}-{n_lt5}"
    assert (joined.got - joined.want).abs().max() < 1e-9, "RC(5) 与 v3_rc.csv 不一致"
    return df, n_lt5, n_lt10


def panel_rc(ax, sub: pd.DataFrame, n_target: int):
    ax.axhline(0.0, color="#555555", lw=style.LW_REF, ls="--", zorder=1)
    for method in MENU_METHODS:
        s = sub[sub.method == method]
        spec = style.METHOD[method]
        sf = s.assign(sf=s.rc - s.rc_pool)          # 逐 run 配对：相对整池 RC 的缺口
        med = sf.groupby("m").sf.median()
        q25 = sf.groupby("m").sf.quantile(0.25)
        q75 = sf.groupby("m").sf.quantile(0.75)
        ax.plot(med.index, med.values, color=spec["color"], ls=spec["ls"], lw=style.LW_DATA,
                zorder=3)
        sel = [m for m in BAR_M if m in med.index]
        ax.errorbar(sel, med.loc[sel].values,
                    yerr=[med.loc[sel].values - q25.loc[sel].values,
                          q75.loc[sel].values - med.loc[sel].values],
                    fmt=spec["marker"], ls="none", color=spec["color"],
                    markerfacecolor="white", markeredgewidth=0.8,
                    ecolor=spec["color"], elinewidth=0.8, capsize=1.6,
                    capthick=0.8, zorder=4)
        gap = float((s.rc_pool - s.best_single).median())
        if gap > 0.05:                       # 最优单解明显低于整池 RC 时画点线（图注说明）
            ax.axhline(-gap, color=spec["color"], lw=style.LW_REF, ls=":", alpha=0.9,
                       zorder=1)
    ax.set_xlim(0.7, M_MAX + 0.3)
    ax.set_xticks([1, 2, 4, 6, 8, 10])
    ax.set_xlabel("subset size $m$")
    ax.set_ylabel("RC gap to full-pool RC (expected destroyed targets)")
    ax.set_ylim(-1.65, 0.25)
    ax.set_yticks([-1.5, -1.0, -0.5, 0.0])
    n_runs = sub.groupby(["method", "instance", "seed"]).ngroups
    ax.figure.suptitle(f"{n_target} targets; $n$={n_runs} runs", x=0.18, y=0.995,
                       ha="left", fontsize=8)
    handles = [plt.Line2D([], [], color=style.METHOD[m]["color"], ls=style.METHOD[m]["ls"],
                          marker=style.METHOD[m]["marker"], markerfacecolor="white",
                          markeredgewidth=0.8, lw=style.LW_DATA, label=style.METHOD[m]["label"])
               for m in MENU_METHODS]
    ax.figure.legend(handles=handles, loc="upper center", ncol=3, fontsize=8, frameon=False,
                     handlelength=1.8, handletextpad=0.45, labelspacing=0.3,
                     borderaxespad=0.0, columnspacing=1.2, bbox_to_anchor=(0.5, 0.94))


def main():
    style.require_batch()
    style.QA_DIR.mkdir(parents=True, exist_ok=True)
    rc, n_lt5, n_lt10 = load_rc_curves()

    fig, ax = plt.subplots(figsize=(style.SINGLE_COL, 56 * style.MM))
    fig.subplots_adjust(left=0.18, right=0.985, bottom=0.20, top=0.78)
    panel_rc(ax, rc[rc.n_target == 100], 100)

    require_matplotlib_panel_alignment(
        fig, json_out=str(style.QA_DIR / "fig5_menu.alignment.json"),
        overlay_svg=str(style.QA_DIR / "fig5_menu.alignment.svg"),
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=False)
    style.save(fig, "fig5_menu")

    for n in io.SCALES:
        sub = rc[rc.n_target == n]
        msg = [f"[fig5] N={n}:"]
        for m in MENU_METHODS:
            s = sub[sub.method == m]
            pool = float(s.rc_pool.median())
            rc1 = float(s[s.m == 1].rc.median())
            rc10 = float(s[s.m == 10].rc.median())
            single = float(s.best_single.median())
            msg.append(f"{m}: pool RC {pool:.2f}, RC1 {rc1:.2f}, RC10 {rc10:.2f}, "
                       f"best single {single:.2f}, n={s.groupby(['instance', 'seed']).ngroups}")
        print(" ".join(msg))
    for m in (1, 5, M_MAX):
        sub_m = rc[rc.m == m]
        print(f"[fig5] RC(m) m={m}: runs="
              + ", ".join(f"{k}={sub_m[sub_m.n_target == n].groupby(['method', 'instance', 'seed']).ngroups}"
                          for k, n in [("24", 24), ("48", 48), ("100", 100)]))
    print(f"[fig5] 容差带 <5 的 run: {n_lt5}；<10 的 run: {n_lt10}（不剔除，曲线按 m 取可得样本）")


if __name__ == "__main__":
    main()
