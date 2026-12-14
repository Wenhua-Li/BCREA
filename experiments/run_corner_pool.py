"""指定不确定实现上的重新优化（corner re-optimization）。

将 --components 指定的能力分量子集按 delta 压缩，其余分量保持名义，并在该实现问题上
运行 KCEA。分析脚本将多个独立实现的结果组成 per-realization re-optimization reference，
作为方案子集的离线重解参照。该参照的预算等于各实现搜索预算之和，与单候选池方案子集分开报告。

与 pessimistic re-solve 的区别：pessimistic 使用全部能力分量同时退化的唯一实现，
本入口支持任意指定的分量子集。

任务行样例（仓库根，演示旧 --fes 接口）：
  PYTHONPATH=. $PYTHON experiments/run_corner_pool.py --scenario data/scenarios/tevc/Info_enemy_1.mat \
      --components 0 --seed 1 --delta 0.3 --fes 1000x --out <dir>/corner_c0_i1_s01.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import core.robust_metrics as r6
from core.kcea import resolve_fes, run_kcea
from core.model import DefenseParams, SWTAProblem
from core.scenarios import load_enemy


def main() -> None:
    ap = argparse.ArgumentParser(description="指定退化实现上的名义多解池生成（corner re-optimization）")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--components", required=True,
                    help="退化分量索引（0..n_r-1 为雷达探测范围，n_r..n_comp-1 为交战边界），逗号分隔")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--delta", type=float, default=0.30)
    ap.add_argument("--fes", default="1000x")
    ap.add_argument("--backend", choices=["cpu", "gpu", "auto"], default="cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    backend = r6.resolve_backend(args.backend)

    comps = [int(c) for c in args.components.split(",")]
    enemy = load_enemy(args.scenario)
    base = DefenseParams()
    n_r = base.n_radar
    n_comp = r6.n_components(base)
    assert all(0 <= c < n_comp for c in comps), f"分量索引越界：{comps}（n_comp={n_comp}）"
    scale = np.ones(n_comp)
    scale[comps] = 1.0 - args.delta
    corner = SWTAProblem(enemy, r6.perturbed_params(base, scale[:n_r], scale[n_r:]))

    n_t = corner.n_target
    max_fes = resolve_fes(args.fes, n_t)
    # 实现缩水后可能有目标完全无法交战（v3 新实例实测最多 6 个），按发射失败处理继续搜索
    res = run_kcea(corner, seed=args.seed, max_fes=max_fes, infeasible_ok=True, backend=backend)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        decs=res.pop.decs, objs=res.pop.objs, trace=res.trace,
        config=json.dumps({**res.config, "method": "true_reoptimization",
                           "baseline": "corner_re-solve",
                           "components": comps, "delta": args.delta,
                           "gamma": len(comps),
                           "elapsed_s": round(res.elapsed, 1),
                           "scenario": str(args.scenario), "n_target": n_t,
                           "note": "objs 是指定退化实现上的目标值；名义与公共网格评估由 run_pool_scan.py 重算"}),
    )
    print(f"实现池完成：N={n_t} comps={comps} 池={len(res.pop)} 实现最优={res.pop.objs.max():.4f} -> {out}",
          flush=True)


if __name__ == "__main__":
    main()
