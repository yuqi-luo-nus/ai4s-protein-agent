"""定向进化知识库：氨基酸理化性质、保守分组与突变合理性规则。

知识以「惩罚项（log10 fitness 单位）+ 可读标记」的形式进入 Agent 的
采集函数，而不是只写在报告里。惩罚强度刻意设得温和：知识用于规避
明显不合理的突变、并提供推荐理由，不应压过数据驱动的模型预测。
有/无知识的消融实验见 experiment.py。
"""
import numpy as np

from config import AMINO_ACIDS, SITES, WT_VARIANT

# 疏水性（Kyte-Doolittle）、电荷（pH 7 近似）、体积（Å^3，Zamyatnin）、极性（1=极性）
AA_PROPERTIES = {
    #      疏水性  电荷  体积   极性
    "A": ( 1.8,  0,  88.6, 0),
    "R": (-4.5, +1, 173.4, 1),
    "N": (-3.5,  0, 114.1, 1),
    "D": (-3.5, -1, 111.1, 1),
    "C": ( 2.5,  0, 108.5, 1),
    "Q": (-3.5,  0, 143.8, 1),
    "E": (-3.5, -1, 138.4, 1),
    "G": (-0.4,  0,  60.1, 0),
    "H": (-3.2, +1, 153.2, 1),   # His 部分带正电，这里近似为 +1
    "I": ( 4.5,  0, 166.7, 0),
    "L": ( 3.8,  0, 166.7, 0),
    "K": (-3.9, +1, 168.6, 1),
    "M": ( 1.9,  0, 162.9, 0),
    "F": ( 2.8,  0, 189.9, 0),
    "P": (-1.6,  0, 112.7, 0),
    "S": (-0.8,  0,  89.0, 1),
    "T": (-0.7,  0, 116.1, 1),
    "W": (-0.9,  0, 227.8, 0),
    "Y": (-1.3,  0, 193.6, 1),
    "V": ( 4.2,  0, 140.0, 0),
}

# 保守替换分组（理化性质相近的氨基酸；组内替换视为保守）
CONSERVATIVE_GROUPS = [
    set("AVLIM"),   # 脂肪族疏水
    set("FYW"),     # 芳香族
    set("ST"),      # 羟基
    set("NQ"),      # 酰胺
    set("DE"),      # 酸性
    set("KRH"),     # 碱性
    set("GP"),      # 构象特殊
    set("C"),       # 巯基
]
_GROUP_OF = {}
for _g in CONSERVATIVE_GROUPS:
    for _a in _g:
        _GROUP_OF[_a] = _g


def is_conservative(wt_aa: str, new_aa: str) -> bool:
    return new_aa in _GROUP_OF.get(wt_aa, set())


def property_distance(wt_aa: str, new_aa: str) -> float:
    """归一化理化性质距离：疏水性差/9 + 体积差/170 + 极性是否改变。"""
    h1, _, v1, p1 = AA_PROPERTIES[wt_aa]
    h2, _, v2, p2 = AA_PROPERTIES[new_aa]
    return abs(h1 - h2) / 9.0 + abs(v1 - v2) / 170.0 + (0.5 if p1 != p2 else 0.0)


# 规则惩罚（log10 fitness 单位）
PENALTY_CYS = 0.05          # 引入未配对 Cys：可能形成错误二硫键/聚集
PENALTY_PRO = 0.08          # 引入 Pro：强构象约束，易破坏二级结构
PENALTY_GLY = 0.04          # 在非 Gly 位点引入 Gly：柔性大增
PENALTY_CHARGE_FLIP = 0.05  # 电荷符号翻转
PENALTY_RADICAL = 0.06      # 非保守替换时按理化距离缩放的最大惩罚


def knowledge_assessment(variant: str):
    """返回 (总惩罚, 标记列表)。标记用于推荐理由与 Critic 审查。"""
    penalty = 0.0
    flags = []
    for wt_aa, site, aa in zip(WT_VARIANT, SITES, variant):
        if aa == wt_aa:
            continue
        if aa == "C":
            penalty += PENALTY_CYS
            flags.append(f"{site}位引入Cys（未配对巯基风险）")
        if aa == "P":
            penalty += PENALTY_PRO
            flags.append(f"{site}位引入Pro（构象约束）")
        if aa == "G" and wt_aa != "G":
            penalty += PENALTY_GLY
            flags.append(f"{site}位引入Gly（柔性增加）")
        charge_wt = AA_PROPERTIES[wt_aa][1]
        charge_new = AA_PROPERTIES[aa][1]
        if charge_wt != 0 and charge_new != 0 and charge_wt * charge_new < 0:
            penalty += PENALTY_CHARGE_FLIP
            flags.append(f"{site}位电荷翻转")
        if not is_conservative(wt_aa, aa):
            dist = property_distance(wt_aa, aa)
            penalty += PENALTY_RADICAL * min(dist, 1.5)
            if dist > 0.6:
                flags.append(f"{site}位为非保守替换（{wt_aa}->{aa}）")
        else:
            flags.append(f"{site}位为保守替换（{wt_aa}->{aa}）")
    return penalty, flags


def knowledge_penalties(variants) -> np.ndarray:
    return np.array([knowledge_assessment(v)[0] for v in variants])
