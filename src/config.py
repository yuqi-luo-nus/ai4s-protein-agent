"""全局配置：路径、位点、随机种子与实验超参。

超参为预先设定的固定值；现有材料未保留系统的超参数搜索或交叉
验证记录（见 report.md 第 2、8 节）。候选池标签只由 Oracle 在虚拟
实验揭晓被选批次时、以及离线基准评估时使用，代码中不存在使用
候选池标签调参的流程。
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
LOGS_DIR = ROOT / "logs"
EXAMPLES_DIR = ROOT / "examples"

DATA_URL = (
    "https://raw.githubusercontent.com/J-SNACKKB/FLIP/"
    "9f58a97455d4133669c04b0a723f9d6e49e29eb2/splits/gb1/"
    "four_mutations_full_data.csv.zip"
)
DATA_ZIP = DATA_DIR / "four_mutations_full_data.csv.zip"
# 2026-12-25 实际下载文件的 SHA-256，run_all 会重新计算并写入结果文件核对
DATA_SHA256_EXPECTED = "85692d808dcd3ae54fa2ac31f4e590858d4582369b6c7b05df299b9b6c383bff"

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
SITES = [39, 40, 41, 54]          # GB1 四个组合突变位点（1-indexed）
WT_VARIANT = "VDGV"               # 四个位点上的野生型氨基酸
EPS = 1e-3                        # log10(fitness + EPS) 的平滑常数
PRED_LOG10_CLIP = (-3.0, 1.0)     # 预测 log10 fitness 的截断范围（WT=0，观测最大值约 0.73）

SEED = 42
BATCH_SIZE = 96                   # 模拟一块 96 孔实验板
N_ROUNDS = 3
RANDOM_SEEDS = list(range(20))    # random 策略多种子

# 模型超参（预设固定值；无系统的调参/交叉验证记录留存，见 report.md 第 8 节）
ADDITIVE_RIDGE_ALPHA = 0.1
PAIRWISE_RIDGE_ALPHA = 1.0
N_BOOTSTRAP_PAIRWISE = 10
N_BOOTSTRAP_HGB = 4

# Agent 采集函数：score = 预测均值 + BETA*不确定性 - 知识惩罚 + 假设匹配奖励
BETA_UNCERTAINTY = 0.5
HYPOTHESIS_BONUS = 0.10
DIVERSITY_LAMBDA = 0.15           # 与已选批次最大相似度（相同位点比例）的惩罚系数
SELECTION_POOL = 5000             # 多样性贪心选择时考虑的候选数
