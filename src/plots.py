"""结果绘图（图内标签用英文，避免中文字体缺失；中文图注见报告）。"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import FIGURES_DIR, SITES
from models import from_log10

plt.rcParams.update({"figure.dpi": 150, "font.size": 10})


def _save(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return str(path)


def plot_fitness_distribution(observed_df, candidate_true_fitness):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    bins = np.linspace(-3, 1, 41)
    axes[0].hist(np.log10(observed_df["fitness"] + 1e-3), bins=bins,
                 color="#4C72B0", label="initial observed (<=2 mut)")
    axes[0].hist(np.log10(candidate_true_fitness + 1e-3), bins=bins,
                 color="#DD8452", alpha=0.75, label="candidate pool (3-4 mut)")
    axes[0].axvline(0, color="k", linestyle="--", linewidth=1)
    axes[0].set_xlabel("log10(fitness + 1e-3)  (dashed: WT)")
    axes[0].set_ylabel("count")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Fitness distribution")
    by_mut = observed_df.groupby("n_mut")["fitness"].agg(["mean", "median"])
    axes[1].bar([str(int(i)) for i in by_mut.index], by_mut["mean"],
                color="#4C72B0", label="mean")
    axes[1].bar([str(int(i)) for i in by_mut.index], by_mut["median"],
                color="#DD8452", label="median")
    axes[1].set_xlabel("number of mutations (initial observed)")
    axes[1].set_ylabel("fitness")
    axes[1].legend(fontsize=8)
    axes[1].set_title("Fitness by mutation order")
    return _save(fig, "fig1_fitness_distribution.png")


def plot_site_enrichment(analysis):
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), sharey=True)
    for ax, site in zip(axes, SITES):
        rows = analysis["site_enrichment_top5"][str(site)]
        aas = [r["aa"] for r in rows]
        freqs = [r["freq_in_high"] for r in rows]
        ax.bar(aas, freqs, color="#55A868")
        ax.set_title(f"site {site}")
        ax.set_xlabel("amino acid")
    axes[0].set_ylabel("freq. among fitness>1 variants")
    fig.suptitle("Site amino-acid enrichment in high-fitness observed variants")
    return _save(fig, "fig3_site_enrichment.png")


def plot_pred_vs_true(y_true, pred_log10, spearman_value):
    pred = from_log10(pred_log10)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].scatter(np.log10(y_true + 1e-3), pred_log10, s=2, alpha=0.15,
                    color="#4C72B0")
    lims = [-3.1, 1.1]
    axes[0].plot(lims, lims, "k--", linewidth=1)
    axes[0].set_xlim(lims)
    axes[0].set_ylim(lims)
    axes[0].set_xlabel("true log10 fitness (candidate pool)")
    axes[0].set_ylabel("predicted log10 fitness")
    axes[0].set_title(f"Ensemble prediction (Spearman={spearman_value:.3f})")
    # 高 fitness 尾部：真实 Top 1% 的预测分布
    threshold = np.percentile(y_true, 99)
    tail = y_true >= threshold
    axes[1].hist(pred_log10[~tail], bins=40, color="#C0C0C0",
                 label="true bottom 99%", density=True)
    axes[1].hist(pred_log10[tail], bins=40, color="#C44E52", alpha=0.8,
                 label="true top 1%", density=True)
    axes[1].set_xlabel("predicted log10 fitness")
    axes[1].set_ylabel("density")
    axes[1].legend(fontsize=8)
    axes[1].set_title("High-fitness tail separation")
    return _save(fig, "fig2_pred_vs_true.png")


def plot_strategy_comparison(summaries):
    labels = {
        "random": "random",
        "greedy": "greedy (model only)",
        "agent": "agent (full)",
        "agent_no_knowledge": "agent w/o knowledge",
    }
    names = [s["strategy"] for s in summaries]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(len(names))
    axes[0].bar(x, [s["overall_mean_true_fitness"] for s in summaries],
                color="#4C72B0")
    axes[0].set_xticks(x, [labels[n] for n in names], rotation=18, ha="right")
    axes[0].set_ylabel("mean true fitness of selected")
    axes[0].set_title("Overall selected-batch quality (3 rounds x 96)")
    axes[1].bar(x, [s["overall_frac_gt_1"] for s in summaries], color="#55A868")
    axes[1].set_xticks(x, [labels[n] for n in names], rotation=18, ha="right")
    axes[1].set_ylabel("fraction with fitness > 1 (better than WT)")
    axes[1].set_title("Hit rate vs wild type")
    return _save(fig, "fig4_strategy_comparison.png")


def plot_round_progress(summaries):
    labels = {
        "random": "random",
        "greedy": "greedy (model only)",
        "agent": "agent (full)",
        "agent_no_knowledge": "agent w/o knowledge",
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for summary in summaries:
        rounds = [r["round"] for r in summary["rounds"]]
        axes[0].plot(rounds,
                     [r["batch_mean_true_fitness"] for r in summary["rounds"]],
                     marker="o", label=labels[summary["strategy"]])
        axes[1].plot(
            rounds,
            [r["cumulative_best_true_fitness"] for r in summary["rounds"]],
            marker="o", label=labels[summary["strategy"]],
        )
    axes[0].set_xlabel("round")
    axes[0].set_ylabel("batch mean true fitness")
    axes[0].set_title("Per-round batch quality")
    axes[1].set_xlabel("round")
    axes[1].set_ylabel("cumulative best true fitness")
    axes[1].set_title("Best variant found so far")
    for ax in axes:
        ax.set_xticks([1, 2, 3])
        ax.legend(fontsize=8)
    return _save(fig, "fig5_round_progress.png")
