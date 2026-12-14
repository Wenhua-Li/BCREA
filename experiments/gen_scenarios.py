"""SWTA 实例生成器：按目标规模和几何族构造独立实例。

几何参数参考前作实例（Info_enemy_1/11/100）：
  x ∈ [-32.4, 32]、y ∈ [12.4, 40]、angle ∈ [0.65, 2.51] rad、三类型近似均匀。
旧套件用 tight/loose 控制目标聚集程度及相应的通道和发射单元配额余量：
  tight：x 收窄到 [-12, 12]，目标更集中；
  loose：x 使用完整范围 [-32.4, 32]，目标更分散。
core 构建后检查实例可行性：abandon 全 False、每目标至少两个可选发射单元—雷达组合，
并记录资源上限接近情况；开发预算下的名义搜索仅用于生成元数据，不进入正式统计。

产物：
  默认（--suite v1）：data/scenarios/generated_v1/g{N}{t|l}.mat（旧套件，前作同格式 Info_enemy 结构）
    + manifest.json（种子、几何参数和可行性统计；保留历史实例生成行为）。
  --suite v3：data/scenarios/generated/，24/48/100 × concentrated/dispersed × 3 独立实例共 18 个
    （gen24_conc_01 式代码标识，种子 8001 起顺序分配，manifest 记录重试轮数等）。
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.io import savemat

from core.model import DefenseParams, SWTAProblem
from core.scenarios import EnemyInfo

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "scenarios" / "generated_v1"
OUT_DIR_V3 = Path(__file__).resolve().parents[1] / "data" / "scenarios" / "generated"

# (实例名, N, 密度档, 种子)
INSTANCES = [
    ("g48t", 48, "tight", 7001),
    ("g48l", 48, "loose", 7002),
    ("g100t", 100, "tight", 7003),
    ("g100l", 100, "loose", 7004),
]
X_BAND = {"tight": (-12.0, 12.0), "loose": (-32.4, 32.0)}

# v3 套件：三规模 × 两种散布 × 3 个独立实例；密度档对应 tight/loose 的 x 带
V3_N = (24, 48, 100)
V3_MODES = (("conc", "tight"), ("disp", "loose"))   # (v3 名字段, X_BAND 档)
V3_REPS = 3
V3_SEED0 = 8001

# 非饱和套件：几何与 v3 同规则，但运行时把每雷达通道数收紧到 N_CHANNEL_NONSAT，
# 使通道约束绑定、名义目标达不到资源上限，用于检验现象在饱和区之外是否成立。
# .mat 仍只存几何；通道覆盖由运行命令的 --n-channel 施加，manifest 记录该值。
NONSAT_N = (24, 48, 100)
NONSAT_MODES = (("conc", "tight"), ("disp", "loose"))
NONSAT_REPS = 1
NONSAT_SEED0 = 8101
N_CHANNEL_NONSAT = 4
OUT_DIR_NONSAT = Path(__file__).resolve().parents[1] / "data" / "scenarios" / "generated_nonsat"


def _draw_repair(n: int, mode: str, seed: int, max_rounds: int = 5):
    """逐目标拒绝采样：先整批采 n 个目标，无法交战的目标（组合数<2）只重采该行，最多 max_rounds 轮。
    返回 (enemy, 实际重试轮数, 修复后仍不合格的目标下标)。抽随机数的顺序与 2026-10-03 首版一致。"""
    rng = np.random.default_rng(seed)
    x_lo, x_hi = X_BAND[mode]

    def draw(m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.column_stack([rng.uniform(x_lo, x_hi, m), rng.uniform(12.4, 40.0, m)]),
            rng.uniform(0.65, 2.51, m),
            rng.integers(1, 4, m),
        )

    start, angle, type_ = draw(n)
    rounds = 0
    for r in range(max_rounds):
        enemy = EnemyInfo(start=start, angle=angle, type_=type_, source=Path(f"gen:{mode}:{seed}"))
        prob = SWTAProblem(enemy, DefenseParams())
        bad = np.nonzero(np.array([t.combination.shape[0] for t in prob.targets]) < 2)[0]
        if len(bad) == 0:
            return enemy, rounds, bad
        s2, a2, t2 = draw(len(bad))
        start[bad], angle[bad], type_[bad] = s2, a2, t2
        rounds = r + 1
    enemy = EnemyInfo(start=start, angle=angle, type_=type_, source=Path(f"gen:{mode}:{seed}"))
    prob = SWTAProblem(enemy, DefenseParams())
    bad = np.nonzero(np.array([t.combination.shape[0] for t in prob.targets]) < 2)[0]
    return enemy, rounds, bad


def sample_instance(n: int, mode: str, seed: int) -> EnemyInfo:
    """v1 套件的旧接口（行为不变）：拒绝采样修复后返回，仍不合格由 validate 把关。"""
    enemy, _, _ = _draw_repair(n, mode, seed)
    return enemy


def validate(enemy: EnemyInfo) -> dict:
    prob = SWTAProblem(enemy, DefenseParams())
    n_comb = np.array([t.combination.shape[0] for t in prob.targets])
    return {
        "n_target": int(prob.n_target),
        "n_abandon": int(prob.abandon.sum()),
        "comb_min": int(n_comb.min()),
        "comb_mean": float(n_comb.mean()),
        "nS": int(prob.nS),
    }


def _save(enemy: EnemyInfo, mat: Path) -> None:
    mat.parent.mkdir(parents=True, exist_ok=True)
    savemat(
        mat,
        {"Info_enemy": {
            "enemy_start": enemy.start,
            "enemy_angle": enemy.angle,
            "enemy_type": enemy.type_,
        }},
    )


def run_v1(out_dir: Path) -> None:
    """默认套件：历史上那 4 个实例，行为与首版一致（不覆盖就校验，manifest 原样）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, n, mode, seed in INSTANCES:
        enemy = sample_instance(n, mode, seed)
        stats = validate(enemy)
        if stats["n_abandon"] > 0 or stats["comb_min"] < 2:
            raise SystemExit(f"{name} 校验不过：{stats}（换种子重生成）")
        mat = out_dir / f"{name}.mat"
        _save(enemy, mat)
        manifest[name] = {"n": n, "mode": mode, "seed": seed, **stats}
        print(f"{name}: N={n} {mode} seed={seed} abandon={stats['n_abandon']} "
              f"comb∈[{stats['comb_min']},{stats['comb_mean']:.1f}] -> {mat.name}")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("manifest 已存档")


def run_v3(out_dir: Path) -> None:
    """v3 套件：18 个独立实例（种子 8001 起顺序分配），失败即报错，不按效果挑种子。
    拒绝采样上限 50 轮（v1 是 5 轮；只是同一规则的确定性重试，不换种子、不挑效果）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    seed = V3_SEED0
    for n in V3_N:
        for mode_tag, band in V3_MODES:
            for rep in range(1, V3_REPS + 1):
                name = f"gen{n}_{mode_tag}_{rep:02d}"
                enemy, rounds, bad = _draw_repair(n, band, seed, max_rounds=50)
                if len(bad) > 0:
                    raise SystemExit(f"{name} 重试 {rounds} 轮后仍有无法交战的目标 {bad.tolist()}，"
                                     f"按规矩报错（不换种子挑效果）")
                stats = validate(enemy)
                if stats["n_abandon"] > 0 or stats["comb_min"] < 2:
                    raise SystemExit(f"{name} 校验不过：{stats}")
                mat = out_dir / f"{name}.mat"
                _save(enemy, mat)
                manifest[name] = {
                    "n": n, "mode": mode_tag, "seed": seed,
                    "x_range": [round(float(enemy.start[:, 0].min()), 3),
                                round(float(enemy.start[:, 0].max()), 3)],
                    "y_range": [round(float(enemy.start[:, 1].min()), 3),
                                round(float(enemy.start[:, 1].max()), 3)],
                    "type_counts": {str(t): int((enemy.type_ == t).sum()) for t in (1, 2, 3)},
                    "retry_rounds": int(rounds),
                    **stats,
                }
                print(f"{name}: N={n} {mode_tag} seed={seed} 重试={rounds} "
                      f"abandon={stats['n_abandon']} comb∈[{stats['comb_min']},{stats['comb_mean']:.1f}] "
                      f"-> {mat.name}", flush=True)
                seed += 1
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"manifest 已存档（{len(manifest)} 个实例）")


def run_nonsat(out_dir: Path) -> None:
    """非饱和套件：6 个实例（3 规模 × 2 几何 × 1），种子 8101 起。几何拒绝采样同 v3。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {}
    seed = NONSAT_SEED0
    for n in NONSAT_N:
        for mode_tag, band in NONSAT_MODES:
            for rep in range(1, NONSAT_REPS + 1):
                name = f"ns{n}_{mode_tag}_{rep:02d}"
                enemy, rounds, bad = _draw_repair(n, band, seed, max_rounds=50)
                if len(bad) > 0:
                    raise SystemExit(f"{name} 重试 {rounds} 轮后仍有无法交战的目标 {bad.tolist()}")
                stats = validate(enemy)
                if stats["n_abandon"] > 0 or stats["comb_min"] < 2:
                    raise SystemExit(f"{name} 校验不过：{stats}")
                mat = out_dir / f"{name}.mat"
                _save(enemy, mat)
                manifest[name] = {
                    "n": n, "mode": mode_tag, "seed": seed,
                    "n_channel": N_CHANNEL_NONSAT,
                    "retry_rounds": int(rounds), **stats,
                }
                print(f"{name}: N={n} {mode_tag} seed={seed} n_channel={N_CHANNEL_NONSAT} "
                      f"abandon={stats['n_abandon']} comb_min={stats['comb_min']} -> {mat.name}",
                      flush=True)
                seed += 1
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"manifest 已存档（{len(manifest)} 个非饱和实例）")


def main() -> None:
    ap = argparse.ArgumentParser(description="场景生成器（默认 v1 四实例；--suite v3 生成 18 实例；--suite nonsat 生成 6 非饱和实例）")
    ap.add_argument("--suite", default="v1", choices=["v1", "v3", "nonsat"])
    ap.add_argument("--out-dir", default=None, help="输出目录（默认 v1→generated_v1，v3→generated，nonsat→generated_nonsat）")
    args = ap.parse_args()
    if args.suite == "v3":
        run_v3(Path(args.out_dir) if args.out_dir else OUT_DIR_V3)
    elif args.suite == "nonsat":
        run_nonsat(Path(args.out_dir) if args.out_dir else OUT_DIR_NONSAT)
    else:
        run_v1(Path(args.out_dir) if args.out_dir else OUT_DIR)


if __name__ == "__main__":
    main()
