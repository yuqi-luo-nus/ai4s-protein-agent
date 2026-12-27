"""fitness 预测模型：加性 Ridge / 两两相互作用 Ridge / 梯度提升树 / 集成。

目标变换：fitness 极度右偏（中位数约 0.003、最大值约 8.8、大量为 0），
直接回归会被极少数高值主导。故建模目标为 log10(fitness + 1e-3)，
预测时逆变换回 fitness 尺度；指标同时报告原始尺度与 log 尺度。
集成不确定性来自 bootstrap 重采样下各成员预测的标准差。
"""
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from config import (
    ADDITIVE_RIDGE_ALPHA,
    EPS,
    N_BOOTSTRAP_HGB,
    N_BOOTSTRAP_PAIRWISE,
    PAIRWISE_RIDGE_ALPHA,
    PRED_LOG10_CLIP,
    SEED,
)
from features import build_features, encode


def to_log10(fitness):
    return np.log10(np.asarray(fitness, dtype=float) + EPS)


def from_log10(log10_fitness):
    clipped = np.clip(log10_fitness, *PRED_LOG10_CLIP)
    return np.clip(10 ** clipped - EPS, 0, None)


def _fit_additive(codes, y):
    model = Ridge(alpha=ADDITIVE_RIDGE_ALPHA)
    model.fit(build_features(codes, pairwise=False), y)
    return model


def _fit_pairwise(codes, y):
    model = Ridge(alpha=PAIRWISE_RIDGE_ALPHA)
    model.fit(build_features(codes, pairwise=True), y)
    return model


def _fit_hgb(codes, y, seed):
    # 四个位点直接作为类别特征，树模型可学习位点间相互作用
    model = HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.06,
        min_samples_leaf=10,
        categorical_features=[0, 1, 2, 3],
        random_state=seed,
    )
    model.fit(codes, y)
    return model


def _predict(model, codes, pairwise):
    if isinstance(model, HistGradientBoostingRegressor):
        return np.clip(model.predict(codes), *PRED_LOG10_CLIP)
    X = build_features(codes, pairwise=pairwise)
    return np.clip(model.predict(X), *PRED_LOG10_CLIP)


class FitnessEnsemble:
    """pairwise Ridge + HGB 的 bootstrap 集成，给出均值与不确定性。"""

    def __init__(self, seed=SEED):
        self.seed = seed
        self.members = []  # (model, pairwise_flag)

    def fit(self, variants, fitness):
        codes = encode(variants)
        y = to_log10(fitness)
        rng = np.random.default_rng(self.seed)
        n = len(codes)
        self.members = []
        for _ in range(N_BOOTSTRAP_PAIRWISE):
            idx = rng.integers(0, n, n)
            self.members.append((_fit_pairwise(codes[idx], y[idx]), True))
        for b in range(N_BOOTSTRAP_HGB):
            idx = rng.integers(0, n, n)
            self.members.append((_fit_hgb(codes[idx], y[idx], self.seed + b), False))
        # 全数据成员，保证均值不被 bootstrap 偏差带偏
        self.members.append((_fit_pairwise(codes, y), True))
        self.members.append((_fit_hgb(codes, y, self.seed), False))
        return self

    def predict(self, variants):
        """返回 (预测 log10 fitness 均值, 标准差)。

        均值按模型族等权（pairwise Ridge 族与梯度提升树族各 50%），
        避免成员多的族主导；标准差取全部成员预测的离散程度。
        """
        codes = encode(variants)
        pair_preds = np.array(
            [_predict(m, codes, True) for m, pairwise in self.members if pairwise]
        )
        hgb_preds = np.array(
            [_predict(m, codes, False) for m, pairwise in self.members if not pairwise]
        )
        mean = 0.5 * pair_preds.mean(axis=0) + 0.5 * hgb_preds.mean(axis=0)
        std = np.concatenate([pair_preds, hgb_preds]).std(axis=0)
        return mean, std


def evaluate_predictions(y_true_fitness, pred_log10, top_k=96):
    """离线评估指标：相关性、误差与 Top-k 命中（高 fitness 尾部）。"""
    y_true = np.asarray(y_true_fitness, dtype=float)
    pred_fitness = from_log10(pred_log10)
    order = np.argsort(-pred_log10)
    top = order[:top_k]
    # 真实 Top-k 集合，用于命中率
    true_top = set(np.argsort(-y_true)[:top_k].tolist())
    return {
        "spearman": float(spearmanr(y_true, pred_fitness).statistic),
        "pearson": float(pearsonr(y_true, pred_fitness).statistic),
        "mse_fitness": float(np.mean((y_true - pred_fitness) ** 2)),
        "mse_log10": float(np.mean((to_log10(y_true) - pred_log10) ** 2)),
        f"top{top_k}_mean_true_fitness": float(y_true[top].mean()),
        f"top{top_k}_max_true_fitness": float(y_true[top].max()),
        f"top{top_k}_frac_gt_1": float((y_true[top] > 1).mean()),
        f"top{top_k}_frac_gt_0.5": float((y_true[top] > 0.5).mean()),
        f"top{top_k}_hit_rate_vs_true_top{top_k}": float(
            len(set(top.tolist()) & true_top) / top_k
        ),
    }


def benchmark_models(observed_df, candidate_variants, oracle):
    """在初始观测集上训练各模型，冻结后用 Oracle 标签做离线基准评估。

    注意：本函数只做评估，评估结果不回流到任何选批逻辑。
    """
    codes_obs = encode(observed_df["variant"])
    y_obs = to_log10(observed_df["fitness"].values)
    codes_cand = encode(candidate_variants)
    y_cand_true = oracle.benchmark_labels(candidate_variants)

    results = {}
    predictions = {}

    additive = _fit_additive(codes_obs, y_obs)
    predictions["additive_ridge"] = _predict(additive, codes_cand, False)

    pairwise = _fit_pairwise(codes_obs, y_obs)
    predictions["pairwise_ridge"] = _predict(pairwise, codes_cand, True)

    hgb = _fit_hgb(codes_obs, y_obs, SEED)
    predictions["hist_gradient_boosting"] = _predict(hgb, codes_cand, False)

    ensemble = FitnessEnsemble().fit(
        observed_df["variant"].tolist(), observed_df["fitness"].values
    )
    ens_mean, ens_std = ensemble.predict(candidate_variants)
    predictions["ensemble_pairwise_hgb"] = ens_mean

    for name, pred in predictions.items():
        results[name] = evaluate_predictions(y_cand_true, pred)
    results["ensemble_uncertainty"] = {
        "mean_std_log10": float(ens_std.mean()),
        "median_std_log10": float(np.median(ens_std)),
        "p90_std_log10": float(np.percentile(ens_std, 90)),
    }
    # 供绘图与失败案例分析
    detail = {
        "y_true": y_cand_true,
        "pred_log10": predictions["ensemble_pairwise_hgb"],
        "pred_std": ens_std,
    }
    return results, detail
