# -*- coding: utf-8 -*-
"""候选池补充核对：只读 20261013_v3 原始档案与既有分析层，不启动优化搜索。

产出（全部写入分析层，不覆盖原始档案）：
  v3_attrib_tiebreak.csv   最坏实现归因在三种并列破平口径下的份额
  v3_matched.csv           匹配候选集（部署 m=5 子集）上的退化与子集规模
  v3_instance_sign.csv     携带上标比较的实例层面符号检验
  v3_spread_fixed5.csv     固定五方案子采样相对极差（不改 rel_spread 口径）
  v3_heldout.csv           剔除 8 个评分实现后的 58 实现留出检查
  v3_greedy_at_mstar.csv   贪心在 m=m* 处是否保持池 RC

跑法（仓库根）：
  PYTHONPATH=. py -3.11 -X utf8 analysis/analyze_v3_checks.py --stage pool
  PYTHONPATH=. py -3.11 -X utf8 analysis/analyze_v3_checks.py --stage instance
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from analyze_v3 import (  # noqa: E402
    DEFAULT_OUT, METHODS, SCAN_DIR, SEEDS, TIE_ABS, build_instance_order,
    inst_meta, med, write_rows,
)
import core.robust_metrics as r6  # noqa: E402

OUT = Path(DEFAULT_OUT)
POOL_DIR = SCAN_DIR.parent / "pools"
DELTA, GAMMA = 0.3, 2
CELL = f"d{int(DELTA * 100)}_g{GAMMA}"
MENU_M = 5
K_FIX = 5
N_SUBSAMPLE = 200
SUBSAMPLE_SEED = 20261209
EPS = 0.01
# 分量顺序与 figS6_attrib.py 一致：前 6 为雷达探测范围 R1-R6，后 6 为交战边界 E1-E6
N_RADAR = 6
ATTRIB_METHODS = ("nominal", "bcrea_band", "bcrea_strict")
TIE_RULES = ("first", "last", "average")


def load(name: str) -> list[dict]:
    with open(OUT / (name + ".csv"), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def train_mask_set(cfg, masks: np.ndarray) -> set:
    """评分掩码可能存为掩码行或实现索引，两种都兼容。"""
    tm = cfg.get("train_masks")
    if tm is None:
        return set()
    arr = np.asarray(tm)
    if arr.ndim == 2 and arr.shape[1] == masks.shape[1]:
        return {tuple(int(v) for v in row) for row in arr}
    flat = [int(v) for v in arr.ravel()]
    if flat and max(flat) < masks.shape[0]:
        return {tuple(int(v) for v in masks[i]) for i in flat}
    return {tuple(int(v) for v in row) for row in arr.reshape(-1, masks.shape[1])}


def attribution_counts(sub: np.ndarray, masks: np.ndarray, rule: str) -> np.ndarray:
    """sub 形状 (n_realizations, n_band_plans)。返回 12 分量归因计数。"""
    worst = sub.min(axis=0)
    tied = np.isclose(sub, worst[None, :], rtol=0.0, atol=1e-12)
    counts = np.zeros(masks.shape[1], float)
    n_tied_plans = 0
    for j in range(sub.shape[1]):
        idx = np.flatnonzero(tied[:, j])
        if len(idx) > 1:
            n_tied_plans += 1
        if rule == "first":
            sel = idx[:1]
        elif rule == "last":
            sel = idx[-1:]
        else:
            sel = idx
        w = 1.0 / len(sel)
        for k in sel:
            counts += w * masks[k]
    return counts, n_tied_plans


def stage_pool() -> None:
    t0 = time.time()
    order = build_instance_order()
    mstar_rows = load("v3_mstar")
    mstar_lut = {(r["method"], r["instance"], int(r["seed"])): int(r["mstar_exact"])
                 for r in mstar_rows if r["gamma"] == str(GAMMA) and r["mstar_exact"]}

    attrib_rows, matched_rows, heldout_rows, spread_rows, greedy_rows = [], [], [], [], []
    rng = np.random.default_rng(SUBSAMPLE_SEED)
    n_done = 0
    for method in METHODS:
        for inst in order:
            n, fam, spread = inst_meta(inst)
            for s in SEEDS:
                sj = SCAN_DIR / f"{method}_{inst}_s{s:02d}.json"
                pj = POOL_DIR / f"{method}_{inst}_s{s:02d}.npz"
                if not sj.exists() or not pj.exists():
                    continue
                js = json.loads(sj.read_text(encoding="utf-8"))
                with np.load(pj, allow_pickle=False) as z:
                    decs = np.asarray(z["decs"])
                    cfg = json.loads(str(z["config"]))
                objs0 = np.asarray(js["nominal"]["objs0"], float)
                eq = np.asarray(js["nominal"]["eq_idx"], int)
                objsS = np.asarray(js["cells"][CELL]["objsS"], float)
                masks = np.asarray(js["cells"][CELL]["masks"], int)
                best = float(objs0.max())
                sub = objsS[:, eq]
                deg_band = objs0[eq] - sub.min(axis=0)
                base = dict(instance=inst, family=fam, spread=spread,
                            n_target=n, method=method, seed=s)

                # 归因三口径
                if method in ATTRIB_METHODS:
                    for rule in TIE_RULES:
                        counts, n_tied = attribution_counts(sub, masks, rule)
                        tot = counts.sum()
                        for c in range(masks.shape[1]):
                            label = f"R{c + 1}" if c < N_RADAR else f"E{c - N_RADAR + 1}"
                            attrib_rows.append(dict(
                                base, rule=rule, component=label,
                                share=counts[c] / tot if tot else float("nan"),
                                count=counts[c], total=tot,
                                n_tied_plans=n_tied, n_plans=len(eq)))

                # 匹配候选集：部署的贪心 m=5 子集
                menu = r6.extract_menu(js, decs, m=MENU_M, delta=DELTA, gamma=GAMMA)
                members = np.asarray(menu["members"], int)
                deg_sub = float(np.mean(objs0[members] - objsS[:, members].min(axis=0)))
                matched_rows.append(dict(
                    base, eq_size=len(eq), n_subset=len(members),
                    deg_in_subset=deg_sub,
                    deg_in_band_mean=float(deg_band.mean()),
                    rc_subset=r6.robust_coverage(objsS, members)))

                # 留出 58 实现。评分集对所有方法共用，nominal 等池的 config 不存
                # train_masks，回退到同实例同种子的 band 池记录。
                tset = train_mask_set(cfg, masks)
                if len(tset) != 8:
                    bp = POOL_DIR / f"bcrea_band_{inst}_s{s:02d}.npz"
                    if bp.exists():
                        with np.load(bp, allow_pickle=False) as z:
                            tset = train_mask_set(json.loads(str(z["config"])), masks)
                keep = [i for i in range(objsS.shape[0])
                        if tuple(int(v) for v in masks[i]) not in tset]
                if len(keep) == objsS.shape[0] - len(tset) and len(tset) == 8:
                    deg_full = float(deg_band.mean())
                    deg_held = float(np.mean(objs0[eq] - objsS[keep][:, eq].min(axis=0)))
                    heldout_rows.append(dict(
                        base, n_heldout=len(keep), deg_full=deg_full,
                        deg_heldout=deg_held, abs_change=abs(deg_full - deg_held)))

                # 固定五方案子采样相对极差（rel_spread 口径不变，另立新增量）
                if len(eq) >= K_FIX:
                    vals = []
                    for _ in range(N_SUBSAMPLE):
                        idx = rng.choice(len(eq), size=K_FIX, replace=False)
                        d = deg_band[idx]
                        vals.append((d.max() - d.min()) / best if best > 0 else float("nan"))
                    spread_rows.append(dict(
                        base, eq_size=len(eq),
                        rel_spread=float((deg_band.max() - deg_band.min()) / best) if best > 0 else float("nan"),
                        spread_deg_fixed5=med(vals), n_skipped=0))
                else:
                    spread_rows.append(dict(
                        base, eq_size=len(eq),
                        rel_spread=float((deg_band.max() - deg_band.min()) / best) if best > 0 and len(eq) else float("nan"),
                        spread_deg_fixed5=None, n_skipped=1))

                # 贪心在 m=m* 处是否保持 RC
                ms = mstar_lut.get((method, inst, s))
                if ms is not None and ms >= 2:
                    rc_full = r6.robust_coverage(sub, np.arange(len(eq)))
                    sel = r6.greedy_rc_select(sub, ms, tie_break_decs=decs[eq])
                    rc_sub = r6.robust_coverage(sub, np.asarray(sel, int))
                    sel_plain = r6.greedy_rc_select(sub, ms)
                    rc_plain = r6.robust_coverage(sub, np.asarray(sel_plain, int))
                    greedy_rows.append(dict(
                        base, mstar=ms, rc_full=rc_full,
                        rc_greedy_structural=rc_sub, rc_greedy_plain=rc_plain,
                        gap_structural=rc_full - rc_sub, gap_plain=rc_full - rc_plain,
                        holds_structural=int(rc_sub >= rc_full - EPS - 1e-9),
                        holds_plain=int(rc_plain >= rc_full - EPS - 1e-9)))
                n_done += 1
        print(f"  [pool] {method} 完（累计 {n_done}，{time.time() - t0:.1f}s）", flush=True)

    write_rows(OUT / "v3_attrib_tiebreak.csv",
               ["instance", "family", "spread", "n_target", "method", "seed", "rule",
                "component", "share", "count", "total", "n_tied_plans", "n_plans"], attrib_rows)
    write_rows(OUT / "v3_matched.csv",
               ["instance", "family", "spread", "n_target", "method", "seed", "eq_size",
                "n_subset", "deg_in_subset", "deg_in_band_mean", "rc_subset"], matched_rows)
    write_rows(OUT / "v3_heldout.csv",
               ["instance", "family", "spread", "n_target", "method", "seed",
                "n_heldout", "deg_full", "deg_heldout", "abs_change"], heldout_rows)
    write_rows(OUT / "v3_spread_fixed5.csv",
               ["instance", "family", "spread", "n_target", "method", "seed", "eq_size",
                "rel_spread", "spread_deg_fixed5", "n_skipped"], spread_rows)
    write_rows(OUT / "v3_greedy_at_mstar.csv",
               ["instance", "family", "spread", "n_target", "method", "seed", "mstar",
                "rc_full", "rc_greedy_structural", "rc_greedy_plain",
                "gap_structural", "gap_plain", "holds_structural", "holds_plain"], greedy_rows)

    # 汇总打印，便于与稿件数字对账
    print("\n== 归因 E 份额（三口径，按计数聚合，与 figS6 同口径）==", flush=True)
    for method in ATTRIB_METHODS:
        for n in (24, 48, 100):
            line = []
            for rule in TIE_RULES:
                sel = [r for r in attrib_rows
                       if r["method"] == method and r["n_target"] == n and r["rule"] == rule]
                e = sum(float(r["count"]) for r in sel if r["component"].startswith("E"))
                tot = sum(float(r["total"]) for r in sel if r["component"] == "R1")
                line.append(f"{rule} {e / tot * 100:.2f}%" if tot else f"{rule} na")
            print(f"  {method} {n} tgt: " + " | ".join(line), flush=True)
    print("\n== 留出中位（band / nominal）==", flush=True)
    for method in ("bcrea_band", "nominal"):
        for n in (24, 48, 100):
            f = med([float(r["deg_full"]) for r in heldout_rows
                     if r["method"] == method and r["n_target"] == n])
            h = med([float(r["deg_heldout"]) for r in heldout_rows
                     if r["method"] == method and r["n_target"] == n])
            print(f"  {method} {n} tgt: full {f:.6f} / heldout {h:.6f}", flush=True)
    print(f"\n== 贪心在 m=m* 处 ==\n  池数 {len(greedy_rows)}，"
          f"结构破平失败 {sum(1 - r['holds_structural'] for r in greedy_rows)}，"
          f"纯贪心失败 {sum(1 - r['holds_plain'] for r in greedy_rows)}", flush=True)
    print(f"\npool 段完成，用时 {time.time() - t0:.1f}s", flush=True)


def stage_instance() -> None:
    """实例层面符号检验。先在实例内对种子取中位差，再在实例层面做符号检验。"""
    rc, deg, nom = load("v3_rc"), load("v3_degradation"), load("v3_nominal")
    sources = {"rc5": (rc, "rc5", True),
               "deg_in_band_mean": (deg, "deg_in_band_mean", False),
               "best_nominal": (nom, "best_nominal", True)}
    rows = []
    for metric, (src, key, higher) in sources.items():
        lut = {}
        for r in src:
            lut[(r["method"], r["instance"], int(r["seed"]))] = float(r[key])
        insts = sorted({r["instance"] for r in src}, key=lambda i: (inst_meta(i)[0], i))
        for variant in ("bcrea_band", "bcrea_strict"):
            for opponent in ("nominal", "pessimistic", "sampled_wc", "nsga2"):
                for scale in (24, 48, 100):
                    per_inst = []
                    for inst in insts:
                        if inst_meta(inst)[0] != scale:
                            continue
                        d = []
                        for s in SEEDS:
                            a = lut.get((variant, inst, s))
                            b = lut.get((opponent, inst, s))
                            if a is not None and b is not None:
                                d.append(a - b if higher else b - a)
                        if d:
                            per_inst.append(med(d))
                    pos = sum(1 for v in per_inst if v > TIE_ABS)
                    neg = sum(1 for v in per_inst if v < -TIE_ABS)
                    zero = len(per_inst) - pos - neg
                    p = float(binomtest(pos, pos + neg, 0.5).pvalue) if pos + neg else float("nan")
                    rows.append(dict(
                        scale=scale, metric=metric, variant=variant, opponent=opponent,
                        n_instances=len(per_inst), n_pos=pos, n_neg=neg, n_zero=zero,
                        p_sign=p, median_of_instance_medians=med(per_inst)))
    write_rows(OUT / "v3_instance_sign.csv",
               ["scale", "metric", "variant", "opponent", "n_instances",
                "n_pos", "n_neg", "n_zero", "p_sign", "median_of_instance_medians"], rows)
    print("\n== band 对 sampled_wc 的 RC5 逐实例方向 ==", flush=True)
    for r in rows:
        if r["metric"] == "rc5" and r["variant"] == "bcrea_band" and r["opponent"] == "sampled_wc":
            print(f"  {r['scale']} tgt: 实例 {r['n_instances']}，正 {r['n_pos']} 负 {r['n_neg']} "
                  f"零 {r['n_zero']}，p_sign={r['p_sign']:.4g}，"
                  f"实例中位的中位 {r['median_of_instance_medians']:.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("pool", "instance"), required=True)
    args = ap.parse_args()
    (stage_pool if args.stage == "pool" else stage_instance)()


if __name__ == "__main__":
    main()