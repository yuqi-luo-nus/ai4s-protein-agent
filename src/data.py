"""数据下载、核查与防泄漏划分。

防泄漏设计（代码结构层面）：
- ``load_dataset`` 只把初始观测集（野生型+单突变+双突变，含标签）和
  候选池变体列表（不含标签）交给建模/Agent 代码；
- 候选池真实标签封存在 ``Oracle`` 对象内部，只有实验框架
  （experiment.py）在虚拟实验揭晓被选批次、以及离线基准评估时调用；
- Agent 与选批逻辑的函数签名里没有 Oracle，因此无法访问候选标签。
"""
import hashlib
import urllib.request

import numpy as np
import pandas as pd

from config import DATA_SHA256_EXPECTED, DATA_URL, DATA_ZIP, SITES, WT_VARIANT
from features import validate_variant


def ensure_data() -> dict:
    """确保数据文件存在（缺失时从 FLIP 仓库下载），返回校验信息。"""
    DATA_ZIP.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_ZIP.exists():
        urllib.request.urlretrieve(DATA_URL, DATA_ZIP)
    sha = hashlib.sha256(DATA_ZIP.read_bytes()).hexdigest()
    return {
        "url": DATA_URL,
        "file": str(DATA_ZIP.name),
        "size_bytes": DATA_ZIP.stat().st_size,
        "sha256": sha,
        "sha256_matches_recorded": sha == DATA_SHA256_EXPECTED,
    }


class Oracle:
    """虚拟实验的「真实世界」：保存候选池标签，按批次揭晓。

    只有 experiment.py 的实验框架可以持有本对象。
    """

    def __init__(self, labels: dict):
        self._labels = dict(labels)

    def reveal(self, variants) -> np.ndarray:
        """揭晓一批被选变体的真实 fitness（模拟一轮湿实验读数）。"""
        return np.array([self._labels[v] for v in variants], dtype=float)

    def benchmark_labels(self, variants) -> np.ndarray:
        """离线基准评估专用：模型冻结后一次性评估，不参与任何选批。"""
        return self.reveal(variants)

    def oracle_top_mean(self, variants, k: int) -> float:
        """给定变体集合中真实 Top-k 的平均 fitness（oracle 上界）。"""
        vals = np.sort(self.reveal(variants))[::-1][:k]
        return float(vals.mean())


def load_dataset():
    """返回 (observed_df, candidate_variants, oracle, summary)。

    observed_df: 初始观测集，列 variant / n_mut / fitness / sequence。
    candidate_variants: 三/四突变候选列表（无标签）。
    """
    raw = pd.read_csv(
        DATA_ZIP,
        compression="zip",
        usecols=["Variants", "HD", "Fitness", "sequence"],
    )
    df = raw.rename(
        columns={"Variants": "variant", "HD": "n_mut", "Fitness": "fitness"}
    )
    assert df["variant"].map(validate_variant).all(), "存在非法变体表示"
    assert df["variant"].is_unique, "变体不唯一"
    # 核查（部分记录）：仅对前 5000 条核对变体四字符与全长序列在
    # 39/40/41/54 位的一致性；全量仅查格式、唯一性与突变数一致性
    idx = [s - 1 for s in SITES]
    sample = df.head(5000)
    for variant, seq in zip(sample["variant"], sample["sequence"]):
        assert "".join(seq[i] for i in idx) == variant
    wt_rows = df[df["variant"] == WT_VARIANT]
    assert len(wt_rows) == 1 and abs(wt_rows.iloc[0]["fitness"] - 1.0) < 1e-9
    # HD 列与相对野生型的突变数一致
    computed_hd = df["variant"].map(
        lambda v: sum(a != w for a, w in zip(v, WT_VARIANT))
    )
    assert (computed_hd == df["n_mut"]).all()

    observed = df[df["n_mut"] <= 2].reset_index(drop=True)
    candidates = df[df["n_mut"] >= 3].reset_index(drop=True)
    oracle = Oracle(dict(zip(candidates["variant"], candidates["fitness"])))

    summary = {
        "n_total": int(len(df)),
        "n_observed_initial": int(len(observed)),
        "n_candidates": int(len(candidates)),
        "counts_by_n_mut": {
            int(k): int(v) for k, v in df["n_mut"].value_counts().sort_index().items()
        },
        "fitness_min": float(df["fitness"].min()),
        "fitness_median": float(df["fitness"].median()),
        "fitness_mean": float(df["fitness"].mean()),
        "fitness_max": float(df["fitness"].max()),
        "frac_fitness_gt_0.5": float((df["fitness"] > 0.5).mean()),
        "frac_fitness_gt_1": float((df["fitness"] > 1).mean()),
        "n_fitness_zero": int((df["fitness"] == 0).sum()),
        "wt_variant": WT_VARIANT,
        "wt_fitness": float(wt_rows.iloc[0]["fitness"]),
        "wt_sequence": wt_rows.iloc[0]["sequence"],
        "sequence_length": int(df["sequence"].str.len().iloc[0]),
        "sites": SITES,
    }
    return observed, candidates["variant"].tolist(), oracle, summary
