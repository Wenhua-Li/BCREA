"""鲁棒度量工具：预算约束的不确定集合、扰动重评估和集合级鲁棒性度量。

不确定集合由 6 个雷达探测范围和 6 个发射单元交战边界组成，共 12 个能力分量。
每个扰动实现恰好选择 Gamma 个分量，将其范围乘以 (1-delta)，其余分量保持名义。
Gamma>=分量数时对应唯一的全退化实现。直接独立压缩命中概率会使单调目标的最坏情况
塌缩到同一实现，因此本实现扰动会改变可行性与交战时序的能力参数。

在名义容差带 E 上（obj0 >= best*(1-band_rel)）计算：
  - 单方案最坏退化 Delta(x) = obj0(x) - min_s obj_s(x)；
  - spread_wc：容差容差带内各方案最坏扰动目标值的极差；
  - spread_deg：容差容差带内各方案最坏退化的极差；
  - rel_spread = spread_deg / best（冻结实现口径）；
  - 集合切换后的最坏目标值 RC(X) = min_s max_{x in X} obj_s(x)。

方案子集抽取通过逐步增加 RC 构造候选子集；精确最小子集大小由独立的集合覆盖 MILP 计算。
同一（实例文件, delta, Gamma, scen_seed）生成确定且可复现的扰动实现，供不同候选池
在公共评估网格上比较。
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from core.decoder import evaluate
from core.decoder_gpu import decode_objs, gpu_info, resolve_backend  # noqa: F401（CLI/测试从这里取）

from core.model import DefenseParams, SWTAProblem
from core.scenarios import EnemyInfo


def nominal_unit_ranges(params: DefenseParams) -> np.ndarray:
    """按"部"的名义探测威力 (nR,3)：把按类型的表展开到每部（对齐 MATLAB Radar.R(j,:) 口径）。"""
    return np.asarray(params.radar_R)[np.asarray(params.radar_type) - 1]


def n_components(params: DefenseParams) -> int:
    """不确定分量个数 = 雷达部数 + 发射实例—种子对数（默认部署 6+6=12）。"""
    return params.n_radar + params.n_missile


def stratified_masks(k: int, gamma: int, seed: int, n_comp: int) -> np.ndarray:
    """分层评分掩码（k 个）：将排列后的能力分量按 gamma 分组，优先覆盖不同分量，
    剩余名额随机补足。K*gamma>=n_comp 时覆盖全部分量；k 较小时采用覆盖优先的前 k 组。"""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_comp)
    masks = []
    for i in range(0, n_comp, gamma):
        chunk = perm[i:i + gamma]
        if len(masks) >= k:
            break
        m = np.zeros(n_comp, dtype=np.int8)
        m[chunk] = 1
        masks.append(m)
    while len(masks) < k:
        m = np.zeros(n_comp, dtype=np.int8)
        m[rng.choice(n_comp, size=gamma, replace=False)] = 1
        masks.append(m)
    return np.array(masks[:k])


def cell_seed(scen_seed: int, delta: float, gamma: int) -> int:
    """(δ,Γ) 单元的场景采样种子：同一单元跨解池种子共享同一批扰动场景。"""
    return scen_seed + 100000 * int(round(delta * 100)) + 17 * int(gamma)


def sample_masks(gamma: int, n_scen: int, seed: int, n_comp: int, enum_cap: int = 250) -> np.ndarray:
    """预算约束的扰动掩码 (m, n_comp) 0/1：每行恰好 gamma 个分量缩水。

    gamma>=n_comp：全缩（"同一实现"对照），唯一场景，只返回 1 行。
    C(n_comp,gamma) <= enum_cap：**确定性穷举**全部组合（最坏情形精确、跨任务天然一致，
      12 分量时 Γ=1/2/3 分别 12/66/220 个，成本与采样相当）；否则随机采样 n_scen 个。
    enum_cap=0 强制采样（冒烟提速用）。"""
    if gamma >= n_comp:
        return np.ones((1, n_comp), dtype=np.int8)
    from itertools import combinations
    from math import comb

    total = comb(n_comp, gamma)
    if total <= enum_cap:
        masks = np.zeros((total, n_comp), dtype=np.int8)
        for r, idx in enumerate(combinations(range(n_comp), gamma)):
            masks[r, list(idx)] = 1
        return masks
    rng = np.random.default_rng(seed)
    masks = np.zeros((n_scen, n_comp), dtype=np.int8)
    for s in range(n_scen):
        masks[s, rng.choice(n_comp, size=gamma, replace=False)] = 1
    return masks


def scales_from_mask(mask: np.ndarray, delta: float, n_radar: int) -> tuple[np.ndarray, np.ndarray]:
    """掩码行 → (雷达缩放 (nR,), 发射单元缩放 (nW,))，缩水分量 ×(1-δ)。"""
    mask = np.asarray(mask, dtype=float)
    return 1.0 - delta * mask[:n_radar], 1.0 - delta * mask[n_radar:]


def perturbed_params(base: DefenseParams, rad_scale: np.ndarray, mis_scale: np.ndarray) -> DefenseParams:
    """按缩放因子生成扰动参数：只走扰动钩子字段（radar_R_unit/rkill_scale_unit），不动公共字段。"""
    return replace(
        base,
        radar_R_unit=nominal_unit_ranges(base) * np.asarray(rad_scale, dtype=float)[:, None],
        rkill_scale_unit=np.asarray(mis_scale, dtype=float),
    )


def eval_pool(problem: SWTAProblem, decs_pool: np.ndarray, backend: str = "cpu", batch_size: int = 256) -> np.ndarray:
    """批量评估解池；默认 CPU 以保持历史调用和结果口径不变。

    gpu 走 core.decoder_gpu 的单融合 kernel（与逐个体 evaluate 逐位一致，
    见 tests/test_gpu_backend.py）；batch_size 只作为分块上限，不改变结果。
    """
    selected = resolve_backend(backend)
    if selected == "gpu":
        return decode_objs(problem, np.asarray(decs_pool), batch_size=batch_size)
    return np.array([evaluate(problem, decs_pool[i], infeasible_ok=True).obj for i in range(len(decs_pool))])


def equiv_set(objs0: np.ndarray, band_rel: float = 0.005) -> np.ndarray:
    """名义容差带成员下标：obj0 >= best*(1-band_rel)；成员少于 2 个时退回严格最优集。"""
    best = float(objs0.max())
    mask = objs0 >= best * (1.0 - band_rel)
    if mask.sum() < 2:
        mask = objs0 >= best - 1e-9
    return np.nonzero(mask)[0]


def n_struct_distinct(decs_pool: np.ndarray, idx: np.ndarray) -> int:
    """idx 指定子集里结构互异的解数（decs 全拉平比较）。"""
    flat = decs_pool[idx].reshape(len(idx), -1)
    return int(np.unique(flat, axis=0).shape[0])


def cell_metrics(objs0: np.ndarray, objsS: np.ndarray, eq_idx: np.ndarray) -> dict:
    """一个评估网格单元的鲁棒性度量。objsS 形状为 (n_realizations, n_pool)。

    spread_wc 是容差容差带内各方案最坏扰动目标值的极差；spread_deg 是容差容差带内
    最坏退化的极差；rel_spread 使用冻结实现的 spread_deg / best。
    """
    objs_wc = objsS.min(axis=0)
    argmin = objsS.argmin(axis=0)
    deg = objs0 - objs_wc
    e = eq_idx
    spread_obj0 = float(objs0[e].max() - objs0[e].min())
    spread_wc = float(objs_wc[e].max() - objs_wc[e].min())
    spread_deg = float(deg[e].max() - deg[e].min())
    best = float(objs0.max())
    return {
        "objs_wc": objs_wc,
        "argmin": argmin,
        "deg": deg,
        "spread_wc": spread_wc,
        "spread_deg": spread_deg,
        "amp": spread_wc / spread_obj0 if spread_obj0 > 1e-12 else float("inf"),
        "rel_spread": spread_deg / best if best > 0 else float("nan"),
        "reorders": int(len(np.unique(np.round(objs_wc[e], 6))) > 1),
        "n_distinct_worst": int(len(np.unique(argmin[e]))),
    }


def robust_coverage(objsS: np.ndarray, members: np.ndarray) -> float:
    """解集切换后的最坏目标值 RC(X) = min_s max_{x∈X} obj_s(x)。objsS: (n_scen, n_pool)。"""
    return float(objsS[:, np.asarray(members)].max(axis=1).min())


def greedy_rc_select(objsS: np.ndarray, m: int, tie_break_decs: np.ndarray | None = None) -> list[int]:
    """贪心选择至多 m 个方案：每步加入使当前集合 RC 最大的候选。

    tie_break_decs（可选，(n_pool, ...) 决策矩阵）：RC 增益差 <1e-9 时视为并列，
    在并列候选中选择与已选集合最小 Hamming 距离最大者；尚无已选方案时取第一个
    达到最高 RC 的候选。结构距离只用于破平，不参与 RC 本身。
    默认 None = 纯贪心，按 argmax 的第一个最大值破平，保持历史行为。
    """
    n = objsS.shape[1]
    chosen: list[int] = []
    cur_max = np.full(objsS.shape[0], -np.inf)
    flat = tie_break_decs.reshape(n, -1) if tie_break_decs is not None else None
    for _ in range(min(m, n)):
        new_max = np.maximum(cur_max[None, :], objsS.T)  # (n_pool, n_scen)
        rc = new_max.min(axis=1)
        rc[chosen] = -np.inf
        if flat is None:
            i = int(rc.argmax())
        else:
            best_val = rc.max()
            tied = np.nonzero(rc >= best_val - 1e-9)[0]
            if len(tied) > 1 and chosen:
                dmin = np.array([(flat[t] != flat[chosen]).sum(axis=1).min() for t in tied])
                i = int(tied[dmin.argmax()])
            else:
                i = int(tied[0])
        chosen.append(i)
        cur_max = np.maximum(cur_max, objsS[:, i])
    return chosen


def extract_menu(scan: dict, decs_pool: np.ndarray, m: int = 5,
                 delta: float = 0.3, gamma: int = 2, tie_break: bool = True) -> dict:
    """从扫描 JSON 与候选池 decs 中按切换后的最坏目标值抽取固定方案子集。

    用法示例：
        js = json.load(open("扫描.json")); decs = np.load("池.npz")["decs"]
        menu = extract_menu(js, decs, m=5)        # menu["members"] 是池内全局下标
    步骤：取指定 (delta,gamma) 单元的 objsS，在名义容差带成员上运行 greedy_rc_select；
    tie_break=True 时用 decs 的 Hamming 距离破平。函数返回成员下标和该方案子集的 RC。
    精确最小子集大小由独立的 MILP 精确求解计算，不由本函数的贪心结果替代。
    """
    cell = scan["cells"][f"d{round(delta * 100):02d}_g{gamma}"]
    objsS = np.asarray(cell["objsS"], dtype=float)
    eq = np.asarray(scan["nominal"]["eq_idx"], dtype=int)
    tb = np.asarray(decs_pool)[eq] if tie_break else None
    sel_local = greedy_rc_select(objsS[:, eq], m, tie_break_decs=tb)
    members = eq[np.asarray(sel_local, dtype=int)]
    return {
        "members": members.tolist(),       # 池内全局下标（可直接索引 decs/objs0）
        "m": int(m), "delta": float(delta), "gamma": int(gamma),
        "tie_break": bool(tie_break),
        "rc": robust_coverage(objsS, members),
    }


def scan_cell(
    enemy: EnemyInfo,
    base_params: DefenseParams,
    decs_pool: np.ndarray,
    delta: float,
    gamma: int,
    n_scen: int,
    scen_seed: int,
    enum_cap: int = 250,
    backend: str = "cpu",
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, float]:
    """跑一个 (δ,Γ) 单元：生成场景（可穷举）→ 逐场景建扰动问题并评估解池。
    返回 (masks, objsS (n_scen,n_pool), 耗时秒)。"""
    import time

    n_radar = base_params.n_radar
    n_comp = n_components(base_params)
    masks = sample_masks(gamma, n_scen, cell_seed(scen_seed, delta, gamma), n_comp, enum_cap)
    t0 = time.perf_counter()
    rows = []
    for mask in masks:
        rad, mis = scales_from_mask(mask, delta, n_radar)
        prob = SWTAProblem(enemy, perturbed_params(base_params, rad, mis))
        rows.append(eval_pool(prob, decs_pool, backend=backend, batch_size=batch_size))
    return masks, np.array(rows), time.perf_counter() - t0
