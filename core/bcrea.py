"""BCREA（Band-confined Coverage-driven Robustness-aware Evolutionary Algorithm）候选池搜索。

算法分为候选池搜索、切换后的最坏目标值抽取和独立 MILP 精确求解三个环节。本文件实现第一个环节：
在名义容差容差带内比较评分场景上的最坏退化，执行容差带内鲁棒搜索环境选择。
core.robust_metrics 负责后续的覆盖抽取与度量计算；精确最小子集大小由分析脚本中的
集合覆盖 MILP 单独计算。变异算子、构造式解码器、锦标赛选择和名义目标评估使用
core.kcea 的组件。

父子环境选择规则（名义目标最大化）：
      子代名义 > 父代名义 + ε      → 接受子代
      |子代名义 − 父代名义| ≤ ε    → 接受最坏退化更小的候选；strict 还要求名义不降
      父代名义 > 子代名义 + ε      → 保留父代
    ε = eps_band_rel × 当前最优名义（默认 0.5%）。
评分退化定义为 deg = obj0 − min_s obj_s。每代只重估子代的 K 个评分场景，父代保留
缓存，因此每个子代个体的解码成本为 K+1。

预算分为两种：正式任务使用 decode_budget 限制实际解码总数；旧 CLI 路径使用 --fes
限制 nominal FEs，并另行记录实际解码计数。输出 NPZ 与 core.kcea 兼容
（decs/objs/trace/config + deg_wc），可交给 experiments/run_pool_scan.py 扫描。

任务行样例（仓库根，演示旧 --fes 接口）：
  PYTHONPATH=. py -3.11 core/bcrea.py --scenario data/scenarios/tevc/Info_enemy_1.mat \
      --seed 1 --fes 1000x --delta 0.3 --gamma 2 --n-scen 8 --out <结果目录>/bcrea_i1_s01.npz
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

import core.robust_metrics as r6
from core.kcea import Population, init_population, tournament_select, variation
from core.model import DefenseParams, SWTAProblem
from core.scenarios import load_enemy


@dataclass
class BCREAConfig:
    delta: float = 0.30          # 评分场景的能力压缩幅度
    gamma: int = 2               # 每个评分场景中同时退化的能力分量数
    n_scen: int = 8              # 评分场景数 K；每个子代个体需 K+1 次解码
    scen_seed: int = 9001        # 评分场景采样种子；相同配置共享同一评分集
    eps_band_rel: float = 0.005  # 名义容差带相对宽度
    stratified: bool = True      # 分层评分；K*gamma>=12 时覆盖全部能力分量
    no_downgrade: bool = False   # True=strict：容差带内仅在子代名义不降时接受鲁棒改进
    invert_fitness: bool = False
    n_channel: int | None = None  # 覆盖每雷达通道数；非饱和实例族用，默认 None=前作 10


def build_scen_problems(enemy, base: DefenseParams, cfg: BCREAConfig) -> list[SWTAProblem]:
    """K 个评分用扰动问题（分层或随机采样自 Γ 预算空间；enum_cap=0 强制采样 k 个）。"""
    if cfg.stratified:
        masks = r6.stratified_masks(cfg.n_scen, cfg.gamma, cfg.scen_seed, r6.n_components(base))
    else:
        masks = r6.sample_masks(cfg.gamma, cfg.n_scen, cfg.scen_seed, r6.n_components(base), enum_cap=0)
    probs = []
    for mask in masks:
        rad, mis = r6.scales_from_mask(mask, cfg.delta, base.n_radar)
        probs.append(SWTAProblem(enemy, r6.perturbed_params(base, rad, mis)))
    return probs


def worst_deg(objs0: np.ndarray, decs: np.ndarray, scen_probs: list[SWTAProblem],
              backend: str = "cpu", batch_size: int = 256) -> np.ndarray:
    """最坏退化 deg = obj0 − min_s obj_s（每个个体在 K 个评分场景上的最坏情形）。"""
    wc = np.full(len(decs), np.inf)
    for prob in scen_probs:
        wc = np.minimum(wc, r6.eval_pool(prob, decs, backend=backend, batch_size=batch_size))
    return objs0 - wc


def selection_label(cfg: BCREAConfig) -> str:
    """输出方法标签：strict 为 bcrea_strict，band 为 bcrea_band。"""
    return "bcrea_strict" if cfg.no_downgrade else "bcrea_band"


def scen_masks(cfg: BCREAConfig, n_comp: int) -> np.ndarray:
    """训练评分场景掩码（build_scen_problems 的同一来源；存档进 npz，保证可复现）。"""
    if cfg.stratified:
        return r6.stratified_masks(cfg.n_scen, cfg.gamma, cfg.scen_seed, n_comp)
    return r6.sample_masks(cfg.gamma, cfg.n_scen, cfg.scen_seed, n_comp, enum_cap=0)


def run_bcrea(problem: SWTAProblem, scen_probs: list[SWTAProblem], seed: int,
              max_fes: int, pop_size: int | None = None, cfg: BCREAConfig = BCREAConfig(),
              decode_budget: int | None = None, verbose: bool = False,
              backend: str = "cpu", batch_size: int = 256):
    """BCREA 段一（容差带内鲁棒搜索搜索）主循环。返回 (pop, deg, trace_nom, trace_deg, elapsed, cfgdict)。

    预算口径（v3 统一）：
      - 给了 decode_budget：终止条件按真实解码量 n_evals 卡——下一代解码（含评分场景重估）
        会超支就停；初始化已计入预算；父代缓存不重估（维持原逻辑）。
      - 没给：保持旧的 --fes 行为（按名义 FE 计数），decode_budget 记 max_fes*(1+K)
        （旧任务的可预期真实解码上限），actual_decode_evals 记真实 n_evals。
    """
    rng = np.random.default_rng(seed)
    pop_size = pop_size or min(2 * problem.n_target, 500)
    t0 = time.perf_counter()

    pop = init_population(problem, pop_size, rng, backend=backend)
    deg = worst_deg(pop.objs, pop.decs, scen_probs, backend=backend, batch_size=batch_size)
    n_evals = len(pop) * (1 + len(scen_probs))   # 初始种群及评分场景的实际解码计数
    fe = pop_size
    trace_nom = [float(pop.objs.max())]
    trace_deg = [float(deg.mean())]

    while True:
        # 终止条件：预算模式看真实解码量，旧模式看名义 FE
        if decode_budget is not None:
            if n_evals + len(pop) * (1 + len(scen_probs)) > decode_budget:
                break
        elif fe >= max_fes:
            break
        fit = -pop.objs if cfg.invert_fitness else pop.objs
        mating = tournament_select(fit, 2, len(pop), rng)
        off = variation(pop.select(mating), problem, rng, cfg.invert_fitness, backend=backend)
        fe += len(pop)
        deg_off = worst_deg(off.objs, off.decs, scen_probs, backend=backend, batch_size=batch_size)
        n_evals += len(off) * (1 + len(scen_probs))

        best = max(pop.objs.max(), off.objs.max())
        eps = cfg.eps_band_rel * best
        replace = np.zeros(len(pop), dtype=bool)
        for i in range(len(pop)):
            if off.objs[i] > pop.objs[i] + eps:
                replace[i] = True                      # 名义明显更好
            elif abs(off.objs[i] - pop.objs[i]) <= eps:
                # 容差带内接受退化更小者；strict 额外要求子代名义目标不降
                if deg_off[i] < deg[i] - 1e-9 and (not cfg.no_downgrade or off.objs[i] >= pop.objs[i]):
                    replace[i] = True

        new = pop.select(np.arange(len(pop)))          # 先整体拷贝父代
        idx = np.nonzero(replace)[0]
        if len(idx):
            new.decs[idx] = off.decs[idx]
            new.objs[idx] = off.objs[idx]
            new.kill_prob[idx] = off.kill_prob[idx]
            new.fail[idx] = off.fail[idx]
            for w in idx:
                new.kdg[w] = off.kdg[w]
                new.tasks[w] = off.tasks[w]
        new_deg = deg.copy()
        new_deg[idx] = deg_off[idx]
        pop, deg = new, new_deg

        trace_nom.append(float(pop.objs.max()))
        trace_deg.append(float(deg.mean()))
        if verbose and len(trace_nom) % 50 == 0:
            print(f"  FE={fe:>7} 名义最优={trace_nom[-1]:.4f} 平均最坏退化={trace_deg[-1]:.4f}", flush=True)

    budget = int(decode_budget) if decode_budget is not None else int(max_fes) * (1 + cfg.n_scen)
    return pop, deg, np.array(trace_nom), np.array(trace_deg), time.perf_counter() - t0, \
        dict(delta=cfg.delta, gamma=cfg.gamma, n_scen=cfg.n_scen, scen_seed=cfg.scen_seed,
             eps_band_rel=cfg.eps_band_rel, invert_fitness=cfg.invert_fitness,
             no_downgrade=cfg.no_downgrade, stratified=cfg.stratified,
             n_channel=cfg.n_channel,
             method=selection_label(cfg), selection=selection_label(cfg),
             total_evals=int(n_evals), actual_decode_evals=int(n_evals),
             nominal_fes=int(fe), decode_budget=budget,
             decode_budget_remaining=budget - int(n_evals),
             train_masks=scen_masks(cfg, r6.n_components(problem.params)).astype(int).tolist(),
             backend=backend, batch_size=int(batch_size), gpu_info=r6.gpu_info())


def main() -> None:
    ap = argparse.ArgumentParser(description="BCREA：容差带内鲁棒搜索环境选择（段一搜索）")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fes", default="1000x", help="nominal FE 上限：100x（开发）/ 1000x（旧协议）/ 具体整数")
    ap.add_argument("--decode-budget", type=int, default=None,
                    help="实际解码总预算；设置后据此终止，--fes 仅作 nominal FE 参考")
    ap.add_argument("--protocol", default=None,
                    help="实验协议标签（如 v3_equal_decode），给了就写进 config")
    ap.add_argument("--pop", type=int, default=None)
    ap.add_argument("--delta", type=float, default=0.30)
    ap.add_argument("--gamma", type=int, default=2)
    ap.add_argument("--n-scen", type=int, default=8)
    ap.add_argument("--scen-seed", type=int, default=9001)
    ap.add_argument("--eps-band", type=float, default=0.005)
    ap.add_argument("--n-channel", type=int, default=None,
                    help="覆盖每雷达通道数（默认 10）；非饱和实例族用，须与 scan 一致")
    ap.add_argument("--no-stratified", action="store_true", help="评分场景改为随机采样；默认使用分层评分")
    ap.add_argument("--no-downgrade", action="store_true",
                    help="strict：容差带内仅在子代名义不降时接受鲁棒改进；最终名义差另行测量")
    ap.add_argument("--backend", choices=["cpu", "gpu", "auto"], default="cpu")
    ap.add_argument("--gpu-batch", type=int, default=256)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    backend = r6.resolve_backend(args.backend)
    cfg = BCREAConfig(delta=args.delta, gamma=args.gamma, n_scen=args.n_scen,
                      scen_seed=args.scen_seed, eps_band_rel=args.eps_band,
                      stratified=not args.no_stratified,
                      no_downgrade=args.no_downgrade,
                      n_channel=args.n_channel)
    enemy = load_enemy(args.scenario)
    base = DefenseParams()
    if cfg.n_channel is not None:
        base = replace(base, radar_n_channel=np.full(6, float(cfg.n_channel)))
    nominal = SWTAProblem(enemy, base)
    n_t = nominal.n_target
    max_fes = {"100x": 100 * n_t, "1000x": 1000 * n_t}.get(args.fes) or int(args.fes)

    t0 = time.perf_counter()
    scen_probs = build_scen_problems(enemy, base, cfg)
    print(f"评分场景：{len(scen_probs)} 个（δ={cfg.delta}, Γ={cfg.gamma}, seed={cfg.scen_seed}），"
          f"构建 {time.perf_counter()-t0:.1f}s", flush=True)

    pop, deg, trace_nom, trace_deg, elapsed, cfgd = run_bcrea(
        nominal, scen_probs, seed=args.seed, max_fes=max_fes, pop_size=args.pop,
        cfg=cfg, decode_budget=args.decode_budget, verbose=True,
        backend=backend, batch_size=args.gpu_batch)

    eq = r6.equiv_set(pop.objs, cfg.eps_band_rel)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg_out = {**cfgd, "seed": args.seed, "max_fes": max_fes,
               "pop_size": len(pop),
               "scenario": str(args.scenario), "n_target": n_t}
    if args.protocol:   # 协议标签（如 v3_equal_decode）只在命令行显式提供时入档
        cfg_out["protocol"] = args.protocol
    np.savez_compressed(
        out, decs=pop.decs, objs=pop.objs, deg_wc=deg,
        trace=trace_nom, trace_deg=trace_deg,
        config=json.dumps(cfg_out),
    )
    print(f"完成：N={n_t} 候选池={len(pop)} 名义最优={pop.objs.max():.4f} 容差带={len(eq)} "
          f"容差带平均退化={deg[eq].mean():.4f}（全池 {deg.mean():.4f}） "
          f"真实解码={cfgd['actual_decode_evals']}/{cfgd['decode_budget']} 用时={elapsed:.1f}s -> {out}",
          flush=True)


if __name__ == "__main__":
    main()
