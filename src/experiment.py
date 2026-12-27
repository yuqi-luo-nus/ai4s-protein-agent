"""虚拟闭环实验：四种策略在同一初始观测集上跑多轮定向进化。

每轮：策略从候选池选一批（96 个）→ Oracle 揭晓真实 fitness
（模拟湿实验）→ 揭晓结果加入观测集 → 下一轮重训/重选。
策略的选批逻辑不接触 Oracle；只有本模块的实验框架持有 Oracle。
"""
import numpy as np
import pandas as pd

from agent import DirectedEvolutionAgent
from config import BATCH_SIZE, N_ROUNDS, RANDOM_SEEDS, SEED
from features import encode, mutation_notation
from models import FitnessEnsemble, from_log10


def batch_diversity(variants) -> float:
    """批内平均两两 Hamming 距离（0-4）。"""
    codes = encode(variants)
    # 用逐位点氨基酸频率计算期望 Hamming 距离，避免 O(n^2)
    total = 0.0
    n = len(codes)
    for pos in range(4):
        _, counts = np.unique(codes[:, pos], return_counts=True)
        freq = counts / n
        total += 1.0 - float((freq ** 2).sum())
    return total


def _round_metrics(round_no, selected, true_fitness, oracle_top_mean,
                   cumulative_best):
    return {
        "round": round_no,
        "batch_mean_true_fitness": float(np.mean(true_fitness)),
        "batch_max_true_fitness": float(np.max(true_fitness)),
        "frac_gt_1": float((true_fitness > 1).mean()),
        "frac_gt_0.5": float((true_fitness > 0.5).mean()),
        "diversity_mean_hamming": float(batch_diversity(selected)),
        "oracle_top_batch_mean": float(oracle_top_mean),
        "regret_vs_oracle": float(oracle_top_mean - np.mean(true_fitness)),
        "cumulative_best_true_fitness": float(cumulative_best),
    }


def run_model_strategy(strategy, observed_df, candidate_variants, oracle,
                       n_rounds=N_ROUNDS, batch_size=BATCH_SIZE):
    """greedy / agent / agent_no_knowledge 三种模型驱动策略。"""
    observed = observed_df.copy()
    remaining = list(candidate_variants)
    rounds = []
    all_records = []
    cumulative_best = float(observed["fitness"].max())
    agent = DirectedEvolutionAgent(seed=SEED)

    for round_no in range(1, n_rounds + 1):
        if strategy == "greedy":
            ensemble = FitnessEnsemble(seed=SEED).fit(
                observed["variant"].tolist(), observed["fitness"].values
            )
            pred_mean, pred_std = ensemble.predict(remaining)
            top_idx = np.argsort(-pred_mean)[:batch_size]
            selected = [remaining[i] for i in top_idx]
            records = [
                {
                    "rank": int(rank),
                    "variant": remaining[i],
                    "mutations": mutation_notation(remaining[i]),
                    "predicted_fitness": float(from_log10(pred_mean[i])),
                    "uncertainty_std_log10": float(pred_std[i]),
                }
                for rank, i in enumerate(top_idx, start=1)
            ]
        elif strategy in ("agent", "agent_no_knowledge"):
            selected, records = agent.select_batch(
                observed,
                remaining,
                batch_size,
                use_knowledge=(strategy == "agent"),
            )
        else:
            raise ValueError(f"未知策略: {strategy}")

        oracle_top = oracle.oracle_top_mean(remaining, batch_size)
        true_fitness = oracle.reveal(selected)
        cumulative_best = max(cumulative_best, float(true_fitness.max()))
        metrics = _round_metrics(
            round_no, selected, true_fitness, oracle_top, cumulative_best
        )
        rounds.append(metrics)
        for record, true_val in zip(records, true_fitness):
            all_records.append(
                {
                    "strategy": strategy,
                    "round": round_no,
                    **record,
                    "true_fitness_virtual_assay": float(true_val),
                }
            )
        # 揭晓结果进入观测集，候选池移除已选变体
        revealed = pd.DataFrame(
            {
                "variant": selected,
                "n_mut": [sum(a != w for a, w in zip(v, "VDGV")) for v in selected],
                "fitness": true_fitness,
                "sequence": [None] * len(selected),
            }
        )
        observed = pd.concat([observed, revealed], ignore_index=True)
        selected_set = set(selected)
        remaining = [v for v in remaining if v not in selected_set]

    summary = {
        "strategy": strategy,
        "rounds": rounds,
        "overall_mean_true_fitness": float(
            np.mean([r["true_fitness_virtual_assay"] for r in all_records])
        ),
        "overall_max_true_fitness": float(
            np.max([r["true_fitness_virtual_assay"] for r in all_records])
        ),
        "overall_frac_gt_1": float(
            np.mean([r["true_fitness_virtual_assay"] > 1 for r in all_records])
        ),
        "final_cumulative_best": float(cumulative_best),
    }
    return summary, all_records, observed, remaining, agent


def run_random_strategy(observed_df, candidate_variants, oracle,
                        n_rounds=N_ROUNDS, batch_size=BATCH_SIZE):
    """random 策略：多种子重复，报告均值±标准差。"""
    per_seed_rounds = []
    for seed in RANDOM_SEEDS:
        rng = np.random.default_rng(seed)
        remaining = list(candidate_variants)
        cumulative_best = float(observed_df["fitness"].max())
        seed_rounds = []
        for round_no in range(1, n_rounds + 1):
            idx = rng.choice(len(remaining), size=batch_size, replace=False)
            selected = [remaining[i] for i in idx]
            oracle_top = oracle.oracle_top_mean(remaining, batch_size)
            true_fitness = oracle.reveal(selected)
            cumulative_best = max(cumulative_best, float(true_fitness.max()))
            seed_rounds.append(
                _round_metrics(round_no, selected, true_fitness, oracle_top,
                               cumulative_best)
            )
            selected_set = set(selected)
            remaining = [v for v in remaining if v not in selected_set]
        per_seed_rounds.append(seed_rounds)

    rounds = []
    for r in range(n_rounds):
        agg = {"round": r + 1}
        for key in per_seed_rounds[0][r]:
            if key == "round":
                continue
            values = [per_seed_rounds[s][r][key] for s in range(len(RANDOM_SEEDS))]
            agg[key] = float(np.mean(values))
            agg[key + "_std_across_seeds"] = float(np.std(values))
        rounds.append(agg)
    summary = {
        "strategy": "random",
        "n_seeds": len(RANDOM_SEEDS),
        "rounds": rounds,
        "overall_mean_true_fitness": float(
            np.mean([r["batch_mean_true_fitness"] for r in rounds])
        ),
        "overall_max_true_fitness": float(
            np.mean([r["batch_max_true_fitness"] for r in rounds])
        ),
        "overall_frac_gt_1": float(np.mean([r["frac_gt_1"] for r in rounds])),
        "final_cumulative_best": float(rounds[-1]["cumulative_best_true_fitness"]),
    }
    return summary
