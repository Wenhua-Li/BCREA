# -*- coding: utf-8 -*-
"""只读 20261013_v3，使用 MILP 重算精确最小子集大小 m*，不启动优化搜索。

对全部 1800 个候选池 × δ=0.3 × Γ∈{1,2,3,12}（scans 的 d30_g1/g2/g3/g12 四格）：
  - exact_mstar：在名义容差带候选集上，用 scipy.optimize.milp / HiGHS 求保持
    RC >= rc_full-eps 所需的最少方案数；rc_full 为该容差带候选集的切换后的最坏目标值
  - greedy_stop：同一阈值下贪心抽取达到覆盖要求所需的方案数
  - 同时记录 rc_full、eps 和容差带规模
精确性仅对给定候选集、枚举扰动实现和 eps=0.01 成立；m* 不表示全局最优方案子集。
贪心停止数仅作启发式对照。

输出（data/results/20261013_v3_analysis/）：
  v3_mstar.csv        1800×4 = 7200 行，逐候选池逐 Γ
  v3_mstar_dist.csv   规模×方法×Γ 的 m* / 贪心停止数分布
  v3_mstar_summary.txt 人读摘要（中位数表与 m*=1 的比例）
  v3_mstar_brute_check.csv  小候选池的子集穷举核对
  v3_eps_sensitivity.csv    Γ=2 时四档绝对 ε 下的 m* 分布（规模×方法×ε）
  v3_milp_gap_check.csv     180 个候选池上默认设置与 gap=0 的一致性抽查

跑法（仓库根）：
  py -3.11 -X utf8 analysis/analyze_v3_mstar.py
  py -3.11 -X utf8 analysis/analyze_v3_mstar.py --limit 2      # 冒烟
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))   # 项目根（core 包）

from core.robust_metrics import robust_coverage  # noqa: E402
from analyze_v3 import (  # noqa: E402
    DEFAULT_OUT, METHODS, SCAN_DIR, SEEDS, SHORT, build_instance_order, inst_meta,
)

GAMMAS = [1, 2, 3, 12]
DELTA = 0.3
EPS = 0.01
GAMMA_MAIN = 2                    # 主要设置的 Γ，ε 敏感性与 gap 抽查都在这一格
EPS_GRID = (0.0, 0.01, 0.05, 0.10)
GAP_CHECK_SEED = 20261030         # 每个（规模×方法×实例）抽一个种子做 gap=0 复核
BRUTE_N = 5
BRUTE_CAP = 4
HIST_M = 12     # m* 直方图列 1..12
HIST_G = 20     # 贪心直方图列 1..20，>20 汇总


def fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return "1" if v else "0"
    if isinstance(v, (float, np.floating)):
        v = float(v)
        if np.isnan(v):
            return "nan"
        if np.isinf(v):
            return "inf" if v > 0 else "-inf"
        return format(v, ".15g")
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return str(v)


def write_rows(path: Path, fields: list[str], rows: list[dict]) -> int:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(fields)
        for r in rows:
            w.writerow([fmt(r.get(k)) for k in fields])
    return len(rows)


def med(x) -> float:
    a = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    return float(np.median(a)) if len(a) else float("nan")


def q25(x) -> float:
    a = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    return float(np.percentile(a, 25)) if len(a) else float("nan")


def q75(x) -> float:
    a = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    return float(np.percentile(a, 75)) if len(a) else float("nan")


def greedy_stop(S: np.ndarray, thr: float) -> int:
    """贪心顺序（与 core.robust_metrics.greedy_rc_select 逐步一致）达到 thr 所需个数；提前停。"""
    n = S.shape[1]
    chosen = np.zeros(n, dtype=bool)
    cur_max = np.full(S.shape[0], -np.inf)
    for k in range(1, n + 1):
        rc = np.maximum(cur_max[:, None], S).min(axis=0)
        rc[chosen] = -np.inf
        i = int(rc.argmax())
        chosen[i] = True
        cur_max = np.maximum(cur_max, S[:, i])
        if float(cur_max.min()) >= thr:
            return k
    return n


def exact_mstar(S: np.ndarray, eps: float = EPS) -> tuple[int | None, int, float, bool]:
    """S 形状为 (n_realizations, n_plans)，返回 (exact, greedy_stop, rc_full, milp_ok)。

    rc_full 与 exact 均限定为输入的容差带候选集和 eps；MILP 求精确最小子集大小，
    greedy_stop 仅用于启发式对照。
    """
    rc_full = robust_coverage(S, np.arange(S.shape[1]))
    t = rc_full - eps
    A = (S >= t).astype(float)
    res = milp(np.ones(S.shape[1]), integrality=np.ones(S.shape[1]),
               bounds=Bounds(0, 1), constraints=LinearConstraint(A, 1, np.inf))
    ok = bool(res.success)
    exact = int(round(float(res.fun))) if ok else None
    g = greedy_stop(S, t)
    return exact, g, rc_full, ok


def milp_strict(S: np.ndarray, eps: float = EPS) -> int | None:
    """gap=0 的集合覆盖 MILP，与 exact_mstar 同构，用于核对默认求解设置。"""
    rc_full = robust_coverage(S, np.arange(S.shape[1]))
    A = (S >= rc_full - eps).astype(float)
    res = milp(np.ones(S.shape[1]), integrality=np.ones(S.shape[1]),
               bounds=Bounds(0, 1), constraints=LinearConstraint(A, 1, np.inf),
               options={"mip_rel_gap": 0.0})
    return int(round(float(res.fun))) if res.success else None


def exact_mstar_subset(S: np.ndarray, eps: float = EPS) -> tuple[int | None, np.ndarray, float, bool]:
    """与 exact_mstar 同口径，但 additionally 返回 MILP 的最优子集下标。

    贪心在 m=m* 处没有覆盖保证（RC 非次模），部署子集应取本函数的最优解。
    返回 (exact, members_local, rc_full, milp_ok)。
    """
    rc_full = robust_coverage(S, np.arange(S.shape[1]))
    A = (S >= rc_full - eps).astype(float)
    res = milp(np.ones(S.shape[1]), integrality=np.ones(S.shape[1]),
               bounds=Bounds(0, 1), constraints=LinearConstraint(A, 1, np.inf))
    ok = bool(res.success)
    if not ok:
        return None, np.zeros(0, int), rc_full, False
    y = np.rint(res.x).astype(int)
    members = np.flatnonzero(y)
    return int(round(float(res.fun))), members, rc_full, True


def brute_mstar(S: np.ndarray, eps: float = EPS, cap: int = BRUTE_CAP) -> tuple[int | None, int]:
    """穷举 ≤cap 的子集求精确 m*；返回 (m* 或 None 表示 >cap, 检查的子集数)。"""
    n_scen, n_pool = S.shape
    rc_full = float(S.max(axis=1).min())
    thr = rc_full - eps
    n_checked = 0
    for m in range(1, min(cap, n_pool) + 1):
        for idx in combinations(range(n_pool), m):
            n_checked += 1
            if S[:, list(idx)].max(axis=1).min() >= thr:
                return m, n_checked
    return None, n_checked


def main() -> None:
    ap = argparse.ArgumentParser(description="v3 精确最小子集大小 m* 重算")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--limit", type=int, default=0, help="冒烟：只取实例顺序前 N 个")
    ap.add_argument("--brute-seed", type=int, default=20261019)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    inst_order = build_instance_order()
    if args.limit:
        inst_order = inst_order[: args.limit]
    units = [(m, i, s) for m in METHODS for i in inst_order for s in SEEDS]
    print(f"单元 {len(units)} × Γ {len(GAMMAS)} = {len(units) * len(GAMMAS)} 次 MILP；输出 {out}",
          flush=True)

    rows: list[dict] = []
    cache: dict[tuple[str, str, int], dict] = {}
    rng = random.Random(args.brute_seed)
    brute_candidates: list[tuple[str, str, int]] = []
    # gap=0 抽查单元：每个（规模×方法×实例）抽一个种子，抽样顺序与种子写死
    gap_rng = random.Random(GAP_CHECK_SEED)
    gap_set: set[tuple[str, str, int]] = set()
    for n in (24, 48, 100):
        for m in METHODS:
            for i in inst_order:
                if inst_meta(i)[0] == n:
                    gap_set.add((m, i, gap_rng.choice(SEEDS)))
    eps_acc: dict[tuple, dict] = {}
    gap_rows: list[dict] = []
    t0 = time.time()
    for mi, method in enumerate(METHODS):
        for inst in inst_order:
            n, fam, spread = inst_meta(inst)
            for s in SEEDS:
                fp = SCAN_DIR / f"{method}_{inst}_s{s:02d}.json"
                js = json.loads(fp.read_text(encoding="utf-8"))
                eq = np.asarray(js["nominal"]["eq_idx"], int)
                if method == "nominal" and n == 24:
                    brute_candidates.append((method, inst, s))
                for g in GAMMAS:
                    cell = js["cells"][f"d30_g{g}"]
                    S = np.asarray(cell["objsS"], float)[:, eq]
                    ex, gr, rc, ok = exact_mstar(S)
                    rows.append({
                        "instance": inst, "family": fam, "spread": spread, "n_target": n,
                        "method": method, "seed": s, "gamma": g,
                        "eq_size": int(len(eq)), "pool_size": int(len(js["nominal"]["objs0"])),
                        "mstar_exact": ex, "milp_ok": ok,
                        "mstar_greedy": gr, "rc_full": rc, "eps": EPS,
                        "ratio_exact_over_greedy": (ex / gr) if (ex is not None and gr) else None,
                    })
                    cache[(method, inst, s, g)] = {"S": S, "ex": ex, "greedy": gr, "rc": rc}
                    if g == GAMMA_MAIN:
                        # ε 敏感性：主要设置下四档绝对 ε 各求一次精确 m*
                        for e in EPS_GRID:
                            ex_e = exact_mstar(S, e)[0]
                            a = eps_acc.setdefault((n, method, e), {"mstars": []})
                            if ex_e is not None:
                                a["mstars"].append(ex_e)
                        if (method, inst, s) in gap_set:
                            strict = milp_strict(S, EPS)
                            gap_rows.append({
                                "method": method, "instance": inst, "seed": s, "n_target": n,
                                "eq_size": int(len(eq)),
                                "mstar_default": ex, "mstar_gap0": strict,
                                "agree": int(strict == ex),
                            })
        print(f"  [{mi + 1}/{len(METHODS)}] {method} 完（{time.time() - t0:.1f}s）", flush=True)

    n1 = write_rows(out / "v3_mstar.csv",
                    ["instance", "family", "spread", "n_target", "method", "seed", "gamma",
                     "eq_size", "pool_size", "mstar_exact", "milp_ok", "mstar_greedy",
                     "rc_full", "eps", "ratio_exact_over_greedy"], rows)
    print(f"v3_mstar.csv 写 {n1} 行", flush=True)

    # ---------- 分布
    dist_rows = []
    for n in (24, 48, 100):
        for method in METHODS:
            for g in GAMMAS:
                rr = [r for r in rows if r["n_target"] == n and r["method"] == method
                      and r["gamma"] == g]
                ex = [r["mstar_exact"] for r in rr if r["mstar_exact"] is not None]
                gr = [r["mstar_greedy"] for r in rr]
                if not rr:
                    continue
                row = {
                    "n_target": n, "method": method, "gamma": g, "n_units": len(rr),
                    "mstar_median": med(ex), "mstar_mean": float(np.mean(ex)) if ex else float("nan"),
                    "mstar_min": min(ex) if ex else None, "mstar_max": max(ex) if ex else None,
                    "share_mstar_1": float(np.mean([v == 1 for v in ex])) if ex else float("nan"),
                    "share_mstar_le2": float(np.mean([v <= 2 for v in ex])) if ex else float("nan"),
                    "share_mstar_le3": float(np.mean([v <= 3 for v in ex])) if ex else float("nan"),
                    "greedy_median": med(gr), "greedy_mean": float(np.mean(gr)) if gr else float("nan"),
                    "greedy_max": max(gr) if gr else None,
                    "ratio_median": med([r["ratio_exact_over_greedy"] for r in rr]),
                    "eq_size_median": med([r["eq_size"] for r in rr]),
                }
                # 直方图：m* 精确值 1..HIST_M*，贪心 1..HIST_G 且 >HIST_G 单列汇总
                for k in range(1, HIST_M + 1):
                    row[f"n_mstar_{k}"] = int(sum(v == k for v in ex))
                row["n_mstar_gt"] = int(sum(v > HIST_M for v in ex))
                for k in range(1, HIST_G + 1):
                    row[f"n_greedy_{k}"] = int(sum(v == k for v in gr))
                row["n_greedy_gt"] = int(sum(v > HIST_G for v in gr))
                dist_rows.append(row)
    hist_fields = [f"n_mstar_{k}" for k in range(1, HIST_M + 1)] + ["n_mstar_gt"]
    hist_fields += [f"n_greedy_{k}" for k in range(1, HIST_G + 1)] + ["n_greedy_gt"]
    fields_dist = ["n_target", "method", "gamma", "n_units", "mstar_median", "mstar_mean",
                   "mstar_min", "mstar_max", "share_mstar_1", "share_mstar_le2",
                   "share_mstar_le3", "greedy_median", "greedy_mean", "greedy_max",
                   "ratio_median", "eq_size_median"] + hist_fields
    n2 = write_rows(out / "v3_mstar_dist.csv", fields_dist, dist_rows)
    print(f"v3_mstar_dist.csv 写 {n2} 行（直方图列到 {hist_fields[-1]}）", flush=True)

    # ---------- ε 敏感性（Γ=2，四档绝对 ε）
    eps_rows = []
    for (n, method, e), a in sorted(eps_acc.items()):
        ms = a["mstars"]
        eps_rows.append({
            "n_target": n, "method": method, "gamma": GAMMA_MAIN, "eps": e,
            "n_units": len(ms),
            "mstar_median": med(ms),
            "share_mstar_1": round(float(np.mean([v == 1 for v in ms])), 4) if ms else "",
            "mstar_max": max(ms) if ms else "",
        })
    n4 = write_rows(out / "v3_eps_sensitivity.csv",
                    ["n_target", "method", "gamma", "eps", "n_units", "mstar_median",
                     "share_mstar_1", "mstar_max"], eps_rows)
    print(f"v3_eps_sensitivity.csv 写 {n4} 行", flush=True)

    # ---------- MILP 默认设置与 gap=0 的一致性抽查
    n5 = write_rows(out / "v3_milp_gap_check.csv",
                    ["method", "instance", "seed", "n_target", "eq_size",
                     "mstar_default", "mstar_gap0", "agree"], gap_rows)
    print(f"v3_milp_gap_check.csv 写 {n5} 行；默认与 gap=0 一致 "
          f"{sum(r['agree'] for r in gap_rows)}/{len(gap_rows)}", flush=True)

    # ---------- 暴力核对（随机 5 个 24 目标池 + 5 个 m*>1 的非平凡池，δ=0.3, Γ=2）
    rng.shuffle(brute_candidates)
    picked = []
    for key in brute_candidates:
        rec = cache[(key[0], key[1], key[2], 2)]
        if rec["ex"] is not None and rec["ex"] <= BRUTE_CAP:
            picked.append(key)
        if len(picked) == BRUTE_N:
            break
    nontrivial = [k for k, rec in cache.items()
                  if k[3] == 2 and rec["ex"] is not None and 2 <= rec["ex"] <= BRUTE_CAP
                  and rec["S"].shape[1] <= 60]
    rng.shuffle(nontrivial)
    picked2 = [(k[0], k[1], k[2]) for k in nontrivial[:BRUTE_N]]
    brute_rows = []
    for selection, keys in (("random_24", picked), ("mstar_ge2", picked2)):
        for method, inst, s in keys:
            rec = cache[(method, inst, s, 2)]
            bm, n_checked = brute_mstar(rec["S"])
            brute_rows.append({
                "selection": selection,
                "instance": inst, "method": method, "seed": s, "gamma": 2,
                "eq_size": int(rec["S"].shape[1]),
                "mstar_milp": rec["ex"], "mstar_brute": bm, "brute_cap": BRUTE_CAP,
                "brute_fully_determined": bm is not None,
                "agree": (bm is not None and bm == rec["ex"]), "n_subsets_checked": n_checked,
            })
            print(f"  [brute:{selection}] {method} {inst} s{s:02d}: MILP={rec['ex']} "
                  f"暴力={bm} 子集={n_checked} 一致={bm == rec['ex']}", flush=True)
    n3 = write_rows(out / "v3_mstar_brute_check.csv",
                    ["selection", "instance", "method", "seed", "gamma", "eq_size",
                     "mstar_milp", "mstar_brute", "brute_cap", "brute_fully_determined",
                     "agree", "n_subsets_checked"], brute_rows)
    print(f"v3_mstar_brute_check.csv 写 {n3} 行", flush=True)

    # ---------- 人读摘要
    lines = ["v3 精确最小子集大小 m*（δ=0.3，eps=0.01，名义容差容差带内；MILP/HiGHS）", "",
             f"数据：{SCAN_DIR.parent.relative_to(HERE.parent)}（只读）；{len(rows)} 次 MILP；用时 {time.time() - t_start:.1f}s", ""]
    lines.append("每格：m* 中位 [Q25,Q75] / 贪心中位 / m*=1 比例（n=10 种子×该规模实例数）")
    lines.append("规模  方法          Γ=1              Γ=2              Γ=3              Γ=12")
    for n in (24, 48, 100):
        for method in METHODS:
            cells = []
            ok_all = True
            for g in GAMMAS:
                r = next((x for x in dist_rows if x["n_target"] == n and x["method"] == method
                          and x["gamma"] == g), None)
                if r is None:
                    ok_all = False
                    break
                rr = [x["mstar_exact"] for x in rows if x["n_target"] == n
                      and x["method"] == method and x["gamma"] == g]
                cells.append(f"{r['mstar_median']:.0f} [{q25(rr):.0f},{q75(rr):.0f}]/"
                             f"{r['greedy_median']:.0f}/{r['share_mstar_1']:.2f}")
            if ok_all:
                lines.append(f"{n:>4}  {SHORT[method]:12s} " + " ".join(f"{c:16s}" for c in cells))
    lines.append("")
    lines.append("读法：Γ 越小（扰动越集中）m* 越可能 >1；Γ=12 是单场景全缩水，m*=1 必然。")
    lines.append("贪心停止数远大于 m* 的格 = 贪心方案子集严重高估所需方案数。")
    lines.append("")
    bad = [r for r in rows if not r["milp_ok"]]
    lines.append(f"MILP 失败单元：{len(bad)} / {len(rows)}")
    lines.append(f"暴力核对：{sum(r['agree'] for r in brute_rows)}/{len(brute_rows)} 一致"
                 f"（上限 {BRUTE_CAP}，全部完全确定="
                 f"{all(r['brute_fully_determined'] for r in brute_rows)}；"
                 f"随机 24 目标池 5 个 + m*≥2 非平凡池 5 个）")
    (out / "v3_mstar_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:6]), flush=True)
    print(f"全部完成，用时 {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
