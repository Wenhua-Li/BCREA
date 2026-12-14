# -*- coding: utf-8 -*-
"""退化识别误差 replay：只读 20261013_v3 原始档案与既有分析层，不启动优化搜索。

对既有切换记录做 Monte Carlo replay，衡量"观测到的不确定实现认错"时在线选用方案的
期望值损失。两个误差模型都只扰动观测实现 û，真实实现 u 不变：
  uniform：以概率 p 把 û 换成其余 65 个实现的均匀抽样（完全错认）；
  shared ：以概率 p 把 û 换成与 u 恰共享一个退化分量的实现（认出一半）。
在线选用价值 = S[u, argmax_m S[û, m]]（按观测查表、按真实结算）。

输出（data/results/20261013_v3_analysis/）：
  v3_ident_replay.csv   bcrea_band m=5 方案子集，6 个代表实例 × 5 种子，
                        p∈{0,…,1}，每个实例—种子对 400 次抽样；
                        另附 perfect（正确识别）与 rc_floor（子集 RC）两条参照行。

随机口径写死在本文件里，改动会使 replay 数字不可复现：
  IDENT_RNG = 20261030，逐单元种子 = IDENT_RNG + 种子×100 + 目标数。

跑法（仓库根）：
  PYTHONPATH=. py -3.11 -X utf8 analysis/analyze_v3_ident.py
"""
from __future__ import annotations

import csv
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))   # 项目根（core 包）

from analyze_v3 import (  # noqa: E402
    DEFAULT_OUT, SCAN_DIR, inst_meta, med, write_rows,
)
import core.robust_metrics as r6  # noqa: E402

OUT = Path(DEFAULT_OUT)
POOL_DIR = SCAN_DIR.parent / "pools"
DELTA, GAMMA = 0.3, 2
MENU_M = 5
P_GRID = (0.0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)
N_DRAWS = 400
IDENT_RNG = 20261030


def load(name: str) -> list[dict]:
    with open(OUT / (name + ".csv"), newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _mode_pairs() -> list[tuple[int, int]]:
    return list(combinations(range(12), 2))  # 与 scans 的实现枚举同序（对齐已验证）


def main() -> None:
    t0 = time.time()
    rm = load("v3_reopt_menu")
    units = sorted({(r["instance"], int(r["seed"])) for r in rm})
    pairs = _mode_pairs()
    n_modes = len(pairs)
    # 每个实现的"恰共享一个退化分量"误差集。按集合交集判定，不按字典序槽位匹配，
    # 否则会遗漏共享分量出现在另一槽位的邻居（正确邻居数恒为 2*(12-2)=20）。
    shared_sets = []
    for (a, b) in pairs:
        target = {a, b}
        sh = [k for k, (x, y) in enumerate(pairs) if len({x, y} & target) == 1]
        assert len(sh) == 2 * (12 - 2), (a, b, len(sh))
        shared_sets.append(np.asarray(sh, int))
    rows = []
    per_unit = {}
    per_unit_worst = {}
    per_unit_below = {}
    for inst, s in units:
        n, fam, spread = inst_meta(inst)
        sj = SCAN_DIR / f"bcrea_band_{inst}_s{s:02d}.json"
        pj = POOL_DIR / f"bcrea_band_{inst}_s{s:02d}.npz"
        js = json.loads(sj.read_text(encoding="utf-8"))
        with np.load(pj, allow_pickle=False) as z:
            decs = np.asarray(z["decs"])
        menu = r6.extract_menu(js, decs, m=MENU_M, delta=DELTA, gamma=GAMMA)
        members = np.asarray(menu["members"], int)
        S = np.asarray(js["cells"][f"d{int(DELTA * 100)}_g{GAMMA}"]["objsS"], float)[:, members]
        best_member_per_mode = S.argmax(axis=1)          # 查表规则：观测实现下选的成员
        perfect = S.max(axis=1)                          # 完美识别的逐实现价值
        rc_floor = float(perfect.min())                  # 子集 RC，最坏口径的参照
        rng = np.random.default_rng(IDENT_RNG + s * 100 + n)
        for model in ("uniform", "shared"):
            for p in P_GRID:
                vals = np.empty(N_DRAWS)
                vals_worst = np.empty(N_DRAWS)
                vals_below = np.empty(N_DRAWS)
                for d in range(N_DRAWS):
                    obs = np.arange(n_modes)
                    if p > 0:
                        err = rng.random(n_modes) < p
                        for u in np.nonzero(err)[0]:
                            if model == "uniform":
                                cand = rng.integers(0, n_modes - 1)
                                obs[u] = cand if cand < u else cand + 1
                            else:
                                sh = shared_sets[u]
                                obs[u] = sh[rng.integers(0, len(sh))]
                    sel = S[np.arange(n_modes), best_member_per_mode[obs]]
                    vals[d] = float(np.mean(sel))
                    vals_worst[d] = float(np.min(sel))
                    vals_below[d] = float(np.count_nonzero(sel < rc_floor - 1e-9))
                per_unit.setdefault((n, model, p), []).append(float(vals.mean()))
                per_unit_worst.setdefault((n, model, p), []).append(float(vals_worst.mean()))
                per_unit_below.setdefault((n, model, p), []).append(float(vals_below.mean()))
        per_unit.setdefault((n, "perfect", 0.0), []).append(float(perfect.mean()))
        per_unit.setdefault((n, "rc_floor", 0.0), []).append(rc_floor)
    for (n, model, p), v in sorted(per_unit.items()):
        vw = per_unit_worst.get((n, model, p))
        vb = per_unit_below.get((n, model, p))
        rows.append({
            "n_target": n, "model": model, "p": p, "n_units": len(v),
            "mean_fielded_median": round(med(v), 4),
            "mean_fielded_q25": round(float(np.percentile(v, 25)), 4),
            "mean_fielded_q75": round(float(np.percentile(v, 75)), 4),
            "worst_fielded_median": round(med(vw), 4) if vw else None,
            "n_below_rc_median": round(med(vb), 4) if vb else None,
        })
    write_rows(OUT / "v3_ident_replay.csv",
               ["n_target", "model", "p", "n_units", "mean_fielded_median",
                "mean_fielded_q25", "mean_fielded_q75",
                "worst_fielded_median", "n_below_rc_median"], rows)
    print(f"写 v3_ident_replay.csv（{len(rows)} 行）", flush=True)
    for n in (24, 48, 100):
        perf = med(per_unit[(n, "perfect", 0.0)])
        floor = med(per_unit[(n, "rc_floor", 0.0)])
        for model in ("uniform", "shared"):
            cells = []
            for p in (0.1, 0.4, 1.0):
                v = med(per_unit[(n, model, p)])
                cells.append(f"p={p}: {v:.2f} ({(v - floor) / (perf - floor) * 100 if perf > floor else float('nan'):.0f}%)")
            print(f"  识别 {n} tgt {model}: 完美 {perf:.2f} / RC 下限 {floor:.2f} | " + " ".join(cells), flush=True)
    print(f"完成，用时 {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()