"""全退化实现重解基线（pessimistic re-solve）。

将 12 个能力分量同时按 delta 压缩（Gamma=C），在全退化问题上运行名义 KCEA 并保存
候选池。随后由 run_pool_scan.py 在名义问题和公共评估网格上重估该池，用于比较
全退化训练与预算约束的退化训练下的名义目标、最坏退化和切换后的最坏目标值。

任务行样例（仓库根，演示旧 --fes 接口）：
  PYTHONPATH=. $PYTHON experiments/run_pessimistic_pool.py --scenario data/scenarios/tevc/Info_enemy_1.mat \
      --seed 1 --delta 0.3 --fes 1000x --out <结果目录>/pess_i1_s01.npz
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
    ap = argparse.ArgumentParser(description="全退化实现上的名义多解池生成（pessimistic re-solve）")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--delta", type=float, default=0.30)
    ap.add_argument("--fes", default="1000x")
    ap.add_argument("--backend", choices=["cpu", "gpu", "auto"], default="cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    backend = r6.resolve_backend(args.backend)

    enemy = load_enemy(args.scenario)
    base = DefenseParams()
    n_r = base.n_radar
    n_comp = r6.n_components(base)
    rad = np.full(n_r, 1.0 - args.delta)
    mis = np.full(n_comp - n_r, 1.0 - args.delta)
    pess = SWTAProblem(enemy, r6.perturbed_params(base, rad, mis))

    n_t = pess.n_target
    max_fes = resolve_fes(args.fes, n_t)
    # 悲观全缩后可能有目标完全无法交战（v3 新实例实测 0~14 个），按发射失败处理继续搜索
    res = run_kcea(pess, seed=args.seed, max_fes=max_fes, infeasible_ok=True, backend=backend)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        decs=res.pop.decs, objs=res.pop.objs, trace=res.trace,
        config=json.dumps({**res.config, "method": "pessimistic_resolve",
                           "baseline": "pessimistic_rerun",
                           "delta": args.delta, "gamma": n_comp,
                           "components": list(range(n_comp)),
                           "elapsed_s": round(res.elapsed, 1),
                           "scenario": str(args.scenario),
                           "n_target": n_t,
                           "note": "objs 是全退化实现上的目标值；名义与公共网格评估由 run_pool_scan.py 重算"}),
    )
    print(f"悲观池完成：N={n_t} 池={len(res.pop)} 悲观最优={res.pop.objs.max():.4f} -> {out}", flush=True)


if __name__ == "__main__":
    main()
