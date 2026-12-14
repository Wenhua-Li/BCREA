# -*- coding: utf-8 -*-
"""Fig. S6 最坏不确定实现的能力分量归因（v3 批次，δ=30%，Γ=2，离线重算）。

名义容差带成员的最坏实现并非均匀分布在 12 个能力分量上：24/48 目标中，
发射单元交战边界（E1–E6）占归因事件的 65–88%；100 目标中，BCREA 两变体的
归因分布于雷达探测范围与交战边界两侧（E 侧 40–46%）。这些份额描述最坏实现的
组成，不表示各分量对退化的因果效应，也不用于跨方法显著性检验。
数据契约：20261013_v3/scans/<method>_<instance>_s<seed>.json 的 cells.d30_g2
（objsS 66×候选池、masks 66×12、argmin 每方案最坏实现）+ nominal.eq_idx（容差带下标）。
对容差带内每个成员取其最坏实现，将该实现掩码中为 1 的分量各计一次；
份额 = 分量归因次数 / 全部归因次数，12 个分量合计 100%。Γ=2 时每次归因包含两个分量，
因此该口径下的均匀基准为 1/12 = 8.3%（图中竖虚线）。
运行：py -3.11 figures/figS6_attrib.py（约 30 s：900 份扫描 JSON）
"""
import numpy as np

import style
style.apply()
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from audit_panel_alignment import require_matplotlib_panel_alignment

io = style.load_io()

METHODS = ["nominal_kcea", "bcrea_band", "bcrea_strict"]
LABELS = [f"R{a + 1}" for a in range(6)] + [f"E{b + 1}" for b in range(6)]
CELL = "d30_g2"


def attribution() -> tuple[dict[int, dict[str, np.ndarray]], int]:
    """逐规模累计 12 个分量的命中次数（容差带内成员 × 最坏场景掩码）。"""
    hits: dict[int, dict[str, np.ndarray]] = {
        n: {m: np.zeros(12) for m in METHODS} for n in io.SCALES}
    n_files = 0
    for method in METHODS:
        for n in io.SCALES:
            for inst in io.instances(n):
                for seed in io.SEEDS:
                    scan = io.load_scan(method, inst, seed)
                    cell = scan["cells"][CELL]
                    masks = np.asarray(cell["masks"], dtype=int)
                    argmin = np.asarray(cell["argmin"], dtype=int)
                    eq = np.asarray(scan["nominal"]["eq_idx"], dtype=int)
                    worst = masks[argmin[eq]]                  # (|E|, 12)
                    hits[n][method] += worst.sum(axis=0)
                    n_files += 1
    return hits, n_files


def panel(ax, per_method: dict[str, np.ndarray], n_target: int):
    y = np.arange(len(LABELS))[::-1]
    h = 0.26
    offs = {"nominal_kcea": +h, "bcrea_band": 0.0, "bcrea_strict": -h}
    total_events = {}
    for method in METHODS:
        c = per_method[method]
        share = c / c.sum() * 100.0
        total_events[method] = c.sum() / 2
        m = style.METHOD[method]
        # strict 用同色浅填充（不用 hatch：hatch 在 PDF 里是描边图案，会被文字碰撞审计
        # 判成贯穿整页的 stroke path）；灰度下浅填充与 band 的实色仍可区分
        ax.barh(y + offs[method], share, height=h * 0.92, color=m["color"],
                edgecolor="none", alpha=0.42 if method == "bcrea_strict" else 1.0)
    ax.plot([100.0 / 12.0] * 2, [-0.5, 11.4], color="#777777", lw=style.LW_REF,
            ls=(0, (2.4, 1.6)), zorder=1)
    ax.set_yticks(y, LABELS)
    ax.set_xlim(0, 40)
    ax.set_ylim(-0.6, 12.3)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_xlabel("share of worst-case attributions (%)")
    ax.set_title(f"{n_target} targets", fontsize=9, pad=5)
    ax.grid(False, axis="y")
    ax.tick_params(axis="y", length=0)
    # R/K 分区：分隔线 + 右缘竖排说明（R 组在上：y=11..6；K 组在下：y=5..0）。
    # K 组说明拆两行竖排：单行 "engagement boundaries" 太长会伸进 R 组标签区（视觉验收抓过叠印）
    ax.axhline(5.5, color="#999999", lw=0.6, ls=":", zorder=1)
    ax.text(38.5, 2.75, "engagement\nboundaries", fontsize=8, color="#555555", rotation=90,
            rotation_mode="anchor", ha="center", va="center", linespacing=1.1)
    ax.text(38.5, 8.5, "radar ranges", fontsize=8, color="#555555", rotation=90,
            rotation_mode="anchor", ha="center", va="center")
    ax.text(39.5, 11.35, "counts " + "/".join(
        f"{total_events[m] / 1000:.1f}k" for m in METHODS), fontsize=8, color="#333333",
        ha="right", va="bottom")
    return total_events


def main():
    style.require_batch()
    style.QA_DIR.mkdir(parents=True, exist_ok=True)
    hits, n_files = attribution()
    print(f"[figS5] scanned {n_files} scan files (30 instances x 10 seeds x 3 methods)")

    fig, axs = plt.subplots(1, 3, figsize=(191 * style.MM, 66 * style.MM))
    for k, (ax, n) in enumerate(zip(axs, io.SCALES)):
        ev = panel(ax, hits[n], n)
        style.panel_tag(ax, f"({chr(ord('a') + k)})", dx=-0.02, dy=1.10)
        if k > 0:
            ax.set_yticklabels([])
        print(f"[figS6] {n:3d} tgt events " + ", ".join(f"{m}={ev[m]:.0f}" for m in METHODS))
        for m in METHODS:
            sh = hits[n][m] / hits[n][m].sum() * 100
            print("        " + f"{m:14s} " + " ".join(f"{v:5.1f}" for v in sh))
    handles = [Patch(facecolor=style.METHOD[m]["color"],
                     alpha=0.42 if m == "bcrea_strict" else 1.0,
                     label=style.METHOD[m]["label"]) for m in METHODS]
    handles.append(plt.Line2D([], [], color="#777777", lw=style.LW_REF, ls=(0, (2.4, 1.6)),
                              label="uniform baseline (1/12)"))
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, 0.0), handlelength=1.8, columnspacing=2.2)

    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.26, top=0.89, wspace=0.14)
    require_matplotlib_panel_alignment(
        fig, json_out=str(style.QA_DIR / "figS6_attrib.alignment.json"),
        overlay_svg=str(style.QA_DIR / "figS6_attrib.alignment.svg"),
        tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=False)
    style.save(fig, "figS6_attrib")

    for n in io.SCALES:
        row = []
        for method in METHODS:
            sh = hits[n][method] / hits[n][method].sum() * 100
            row.append(f"{style.METHOD[method]['label']}: E-share {sh[6:].sum():.1f}% "
                       f"max {LABELS[int(sh.argmax())]}={sh.max():.1f}%")
        print(f"[figS6] {n:3d} tgt | " + " | ".join(row))


if __name__ == "__main__":
    main()
