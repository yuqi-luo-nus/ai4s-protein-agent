"""变体编码与特征构造。

每个变体用四个位点（V39/D40/G41/V54）上的氨基酸表示，如 ``FWAA``。
特征为位点 one-hot（4*20=80 维），可选加入六组位点两两组合 one-hot
（6*400=2400 维）以刻画上位性（epistasis）。
"""
import numpy as np
from scipy import sparse

from config import AMINO_ACIDS, SITES, WT_VARIANT

AA_INDEX = {a: i for i, a in enumerate(AMINO_ACIDS)}
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def validate_variant(variant: str) -> bool:
    """序列合法性校验：长度为 4 且均为标准氨基酸。"""
    return (
        isinstance(variant, str)
        and len(variant) == 4
        and all(c in AA_INDEX for c in variant)
    )


def encode(variants) -> np.ndarray:
    """把变体字符串数组编码为 (n, 4) 的氨基酸下标矩阵。"""
    variants = list(variants)
    bad = [v for v in variants if not validate_variant(v)]
    if bad:
        raise ValueError(f"非法变体: {bad[:5]}")
    return np.array([[AA_INDEX[c] for c in v] for v in variants], dtype=np.int16)


def build_features(codes: np.ndarray, pairwise: bool = False) -> sparse.csr_matrix:
    """构造 one-hot 特征（稀疏矩阵）。pairwise=True 时加入两两组合特征。"""
    n = len(codes)
    rows = np.repeat(np.arange(n), 4)
    cols = (np.arange(4) * 20 + codes).ravel()
    n_feat = 80
    if pairwise:
        pair_cols = np.column_stack(
            [80 + k * 400 + codes[:, i] * 20 + codes[:, j]
             for k, (i, j) in enumerate(PAIRS)]
        )
        rows = np.concatenate([rows, np.repeat(np.arange(n), 6)])
        cols = np.concatenate([cols, pair_cols.ravel()])
        n_feat = 80 + 6 * 400
    data = np.ones(len(rows), dtype=np.float32)
    return sparse.csr_matrix((data, (rows, cols)), shape=(n, n_feat))


def mutation_notation(variant: str) -> str:
    """把四位点变体写成突变记号，如 FWAA -> V39F/D40W/G41A/V54A。"""
    parts = [
        f"{wt}{site}{aa}"
        for wt, site, aa in zip(WT_VARIANT, SITES, variant)
        if aa != wt
    ]
    return "/".join(parts) if parts else "WT"


def n_mutations(variant: str) -> int:
    return sum(a != w for a, w in zip(variant, WT_VARIANT))
