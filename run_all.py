#!/usr/bin/env python3
"""一条命令复现全部实验：数据核查→模型基准→四策略闭环→Top-20→图表→报告。

用法：python run_all.py
可选 LLM 假设生成：设置环境变量 OPENAI_API_KEY（及 OPENAI_BASE_URL /
OPENAI_MODEL）后运行；无 key 时使用确定性规则回退并在日志中标注。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from agent import LOG_FILE  # noqa: E402
from config import FIGURES_DIR, LOGS_DIR, RESULTS_DIR  # noqa: E402
from data import ensure_data, load_dataset  # noqa: E402
from experiment import run_model_strategy, run_random_strategy  # noqa: E402
from models import benchmark_models, from_log10  # noqa: E402
import plots  # noqa: E402


def save_json(obj, name):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    if LOG_FILE.exists():
        LOG_FILE.unlink()  # 每轮复现从干净日志开始

    print("[1/6] 数据下载与核查 ...")
    provenance = ensure_data()
    observed, candidates, oracle, summary = load_dataset()
    summary["provenance"] = provenance
    summary["source"] = (
        "Wu et al., eLife 2016 (GB1 four-site combinatorial fitness landscape); "
        "FLIP benchmark export (Dallago et al., 2021)"
    )
    save_json(summary, "data_summary.json")
    print(f"  总变体 {summary['n_total']}，初始观测 {summary['n_observed_initial']}，"
          f"候选池 {summary['n_candidates']}，SHA256 匹配={provenance['sha256_matches_recorded']}")

    print("[2/6] fitness 模型离线基准 ...")
    model_metrics, detail = benchmark_models(observed, candidates, oracle)
    save_json(model_metrics, "model_metrics.json")
    for name, m in model_metrics.items():
        if "spearman" in m:
            print(f"  {name}: Spearman={m['spearman']:.3f} "
                  f"Top96平均真实fitness={m['top96_mean_true_fitness']:.3f}")

    print("[3/6] 四策略虚拟闭环（3 轮 x 96）...")
    summaries = []
    summaries.append(run_random_strategy(observed, candidates, oracle))
    all_records = []
    agent_final = None
    for strategy in ["greedy", "agent", "agent_no_knowledge"]:
        summary_s, records, obs_final, remaining, agent = run_model_strategy(
            strategy, observed, candidates, oracle
        )
        summaries.append(summary_s)
        all_records.extend(records)
        if strategy == "agent":
            agent_final = (obs_final, remaining, agent)
        print(f"  {strategy}: 总平均真实fitness={summary_s['overall_mean_true_fitness']:.3f} "
              f">1命中率={summary_s['overall_frac_gt_1']:.1%} "
              f"最佳={summary_s['final_cumulative_best']:.3f}")
    print(f"  random(20种子均值): 总平均真实fitness="
          f"{summaries[0]['overall_mean_true_fitness']:.3f} "
          f">1命中率={summaries[0]['overall_frac_gt_1']:.1%}")
    save_json(summaries, "strategy_comparison.json")
    pd.DataFrame(
        [
            {
                "strategy": s["strategy"],
                "overall_mean_true_fitness": s["overall_mean_true_fitness"],
                "overall_max_true_fitness": s["overall_max_true_fitness"],
                "overall_frac_gt_1": s["overall_frac_gt_1"],
                "final_cumulative_best": s["final_cumulative_best"],
            }
            for s in summaries
        ]
    ).to_csv(RESULTS_DIR / "strategy_comparison.csv", index=False)
    batches = pd.DataFrame(all_records)
    preferred_cols = [
        "strategy", "round", "rank", "variant", "mutations",
        "predicted_fitness", "uncertainty_std_log10", "knowledge_penalty",
        "hypothesis_match", "acquisition_score", "reason",
        "true_fitness_virtual_assay",
    ]
    batches = batches[[c for c in preferred_cols if c in batches.columns]]
    batches.to_csv(RESULTS_DIR / "selected_batches.csv", index=False)

    print("[4/6] 最终 Top-20 推荐（Agent 闭环后下一轮建议）...")
    obs_final, remaining, agent = agent_final
    top_variants, top_records = agent.select_batch(obs_final, remaining, 20)
    true_vals = oracle.reveal(top_variants)  # 仅作虚拟验证标注，不参与选批
    top_rows = []
    for record, true_val in zip(top_records, true_vals):
        top_rows.append(
            {
                "rank": record["rank"],
                "variant_4sites": record["variant"],
                "mutations": record["mutations"],
                "predicted_fitness": round(record["predicted_fitness"], 4),
                "uncertainty_std_log10": round(record["uncertainty_std_log10"], 4),
                "knowledge_penalty": round(record["knowledge_penalty"], 4),
                "hypothesis_match": record["hypothesis_match"],
                "acquisition_score": round(record["acquisition_score"], 4),
                "recommendation_reason": record["reason"],
                "true_fitness_virtual_verification": round(float(true_val), 4),
            }
        )
    pd.DataFrame(top_rows).to_csv(
        RESULTS_DIR / "top20_recommendations.csv", index=False
    )
    save_json(
        {"analysis": agent.last_analysis, "hypothesis": agent.last_hypothesis},
        "agent_hypothesis.json",
    )
    print(f"  Top-1: {top_rows[0]['mutations']} "
          f"预测={top_rows[0]['predicted_fitness']} "
          f"虚拟验证真实值={top_rows[0]['true_fitness_virtual_verification']}")

    print("[5/6] 失败案例分析 ...")
    failures = failure_analysis(all_records, candidates, detail)
    save_json(failures, "failure_cases.json")

    print("[6/6] 绘图与报告 ...")
    cand_true = oracle.benchmark_labels(candidates)
    figure_paths = [
        plots.plot_fitness_distribution(observed, cand_true),
        plots.plot_site_enrichment(agent.last_analysis),
        plots.plot_pred_vs_true(
            detail["y_true"], detail["pred_log10"],
            model_metrics["ensemble_pairwise_hgb"]["spearman"],
        ),
        plots.plot_strategy_comparison(summaries),
        plots.plot_round_progress(summaries),
    ]
    from pdf_report import generate_pdf
    from report import generate_report

    report_path = generate_report(
        summary, model_metrics, summaries, top_rows, failures, agent
    )
    pdf_path = generate_pdf()
    print("完成。结果文件：")
    for p in sorted(RESULTS_DIR.iterdir()):
        print(f"  results/{p.name}")
    for p in figure_paths:
        print(f"  figures/{Path(p).name}")
    print(f"  {Path(report_path).name}")
    if pdf_path:
        print(f"  {Path(pdf_path).name}")
    print(f"  logs/{LOG_FILE.name}")


def failure_analysis(all_records, candidates, detail):
    """两类失败：高预测低真实（假阳性）与真实顶尖但模型排名靠后（漏检）。"""
    df = pd.DataFrame(all_records)
    df["overprediction"] = df["predicted_fitness"] - df["true_fitness_virtual_assay"]
    false_positives = (
        df[df["true_fitness_virtual_assay"] < 0.5]
        .nlargest(10, "overprediction")
        [
            ["strategy", "round", "variant", "mutations", "predicted_fitness",
             "true_fitness_virtual_assay"]
        ]
        .to_dict("records")
    )
    y_true = detail["y_true"]
    pred_rank = np.empty(len(y_true), dtype=int)
    pred_rank[np.argsort(-detail["pred_log10"])] = np.arange(1, len(y_true) + 1)
    true_top_idx = np.argsort(-y_true)[:20]
    missed = [
        {
            "variant": candidates[i],
            "true_fitness": float(y_true[i]),
            "predicted_fitness": float(from_log10(detail["pred_log10"][i])),
            "predicted_rank_in_candidate_pool": int(pred_rank[i]),
        }
        for i in true_top_idx
    ]
    return {
        "false_positives_high_pred_low_true": false_positives,
        "true_top20_and_their_predicted_ranks": missed,
    }


if __name__ == "__main__":
    main()
