"""科学智能体：五个模块 + 采集函数选批。

Data Analyst        分析已观测数据（高 fitness 变体的位点氨基酸富集）
Hypothesis Generator 基于分析摘要提出结构化假设（JSON）
Mutation Designer   按假设为候选打「假设匹配度」，生成候选子集
Fitness Evaluator   调用 fitness 集成模型给候选打分并给出不确定性
Scientific Critic   用知识库规则审查候选（惩罚 + 可读标记）

LLM 接口为可选 OpenAI-compatible 调用（环境变量 OPENAI_API_KEY /
OPENAI_BASE_URL / OPENAI_MODEL）。无 key 或调用失败时使用确定性
规则回退生成假设，并在日志中明确标注 mode。无论哪种模式，LLM/规则
只产出假设与理由；所有候选序列都经代码合法性校验，选批由采集函数
完成，Agent 不接触候选池真实标签。
"""
import json
import os
import urllib.request
from collections import Counter
from datetime import datetime, timezone

import numpy as np

from config import (
    BETA_UNCERTAINTY,
    DIVERSITY_LAMBDA,
    HYPOTHESIS_BONUS,
    LOGS_DIR,
    SELECTION_POOL,
    SITES,
    WT_VARIANT,
)
from features import encode, mutation_notation, validate_variant
from knowledge import knowledge_assessment, knowledge_penalties
from models import FitnessEnsemble, from_log10

LOG_FILE = LOGS_DIR / "agent_log.jsonl"


def _log(module: str, mode: str, payload: dict):
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "module": module,
        "mode": mode,
        **payload,
    }
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- Data Analyst
class DataAnalyst:
    """从已观测数据中总结：哪些位点的哪些氨基酸在高 fitness 变体中富集。"""

    def analyze(self, observed_df) -> dict:
        df = observed_df
        high = df[df["fitness"] > 1.0]
        if len(high) < 20:  # 高 fitness 样本太少时放宽阈值
            high = df[df["fitness"] > 0.5]
        site_enrichment = {}
        for pos, site in enumerate(SITES):
            counts_high = Counter(v[pos] for v in high["variant"])
            counts_all = Counter(v[pos] for v in df["variant"])
            rows = []
            for aa, c_high in counts_high.items():
                freq_high = c_high / max(len(high), 1)
                freq_all = counts_all[aa] / len(df)
                rows.append(
                    {
                        "aa": aa,
                        "freq_in_high": round(freq_high, 4),
                        "freq_overall": round(freq_all, 4),
                        "enrichment": round(freq_high / freq_all, 3) if freq_all else None,
                        "n_high": int(c_high),
                    }
                )
            rows.sort(key=lambda r: -r["freq_in_high"])
            site_enrichment[str(site)] = rows[:5]
        top = df.nlargest(10, "fitness")
        summary = {
            "n_observed": int(len(df)),
            "n_high_fitness_gt_1": int((df["fitness"] > 1).sum()),
            "best_observed_fitness": float(df["fitness"].max()),
            "top_variants": [
                {"variant": v, "fitness": round(float(f), 4)}
                for v, f in zip(top["variant"], top["fitness"])
            ],
            "site_enrichment_top5": site_enrichment,
        }
        _log("DataAnalyst", "deterministic", {"summary": summary})
        return summary


# ---------------------------------------------------------- Hypothesis Generator
class HypothesisGenerator:
    """提出结构化假设：每个位点的偏好氨基酸集合 + 文字假设 + 约束。"""

    def generate(self, analysis: dict) -> dict:
        llm_result = self._try_llm(analysis)
        if llm_result is not None:
            _log("HypothesisGenerator", "llm", {"hypothesis": llm_result})
            return llm_result
        hypothesis = self._deterministic(analysis)
        _log(
            "HypothesisGenerator",
            "deterministic_fallback",
            {"hypothesis": hypothesis},
        )
        return hypothesis

    def _deterministic(self, analysis: dict) -> dict:
        preferred = {}
        statements = []
        for site in SITES:
            rows = analysis["site_enrichment_top5"][str(site)]
            # 偏好按富集倍数排序（而非原始频率，避免初始观测集里
            # 野生型残基占比过高造成的偏差），且要求高 fitness 计数 >=10
            enriched = [r for r in rows if r["n_high"] >= 10]
            enriched.sort(key=lambda r: -(r["enrichment"] or 0))
            pref = [r["aa"] for r in enriched[:3]]
            for r in rows:  # 不足 3 个时按频率补齐
                if len(pref) >= 3:
                    break
                if r["aa"] not in pref:
                    pref.append(r["aa"])
            preferred[str(site)] = pref
            top_row = enriched[0] if enriched else rows[0]
            statements.append(
                f"{site}位点偏好 {''.join(pref)}：其中 {top_row['aa']} 在已观测"
                f"高fitness变体中频率 {top_row['freq_in_high']:.1%}、"
                f"富集倍数 {top_row['enrichment']}。"
            )
        statements.append(
            "高fitness更可能来自多个位点偏好氨基酸的组合（上位性），"
            "而非单个位点的最优替换，因此候选应优先组合各位点偏好氨基酸，"
            "同时保留不确定性较高的候选以探索未观测组合。"
        )
        return {
            "preferred_amino_acids": preferred,
            "hypotheses": statements,
            "constraints": [
                "候选限于四个位点（39/40/41/54）的三/四突变组合",
                "避免明显不合理突变（未配对Cys、引入Pro、电荷翻转）除非模型预测显著更高",
                "批次内保持多样性，避免全部押注同一氨基酸组合",
            ],
            "source": "deterministic_fallback",
        }

    def _try_llm(self, analysis: dict):
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            return None
        base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
        prompt = (
            "你是蛋白质定向进化科学家。以下是 GB1 四位点（39/40/41/54，"
            f"野生型 {WT_VARIANT}）已观测突变数据的分析摘要（JSON）：\n"
            + json.dumps(analysis, ensure_ascii=False)
            + "\n请提出下一轮突变假设，只输出 JSON，格式："
            '{"preferred_amino_acids": {"39": ["F"], "40": [], "41": [], "54": []},'
            ' "hypotheses": ["..."], "constraints": ["..."]}。'
            "每个位点给出 2-4 个偏好氨基酸（单字母），假设需引用摘要中的数字。"
        )
        _log("HypothesisGenerator", "llm_prompt", {"model": model, "prompt": prompt})
        try:
            req = urllib.request.Request(
                base_url.rstrip("/") + "/chat/completions",
                data=json.dumps(
                    {
                        "model": model,
                        "temperature": 0,
                        "messages": [{"role": "user", "content": prompt}],
                    }
                ).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                content = json.loads(resp.read())["choices"][0]["message"]["content"]
            _log("HypothesisGenerator", "llm_response", {"content": content})
            start, end = content.index("{"), content.rindex("}") + 1
            parsed = json.loads(content[start:end])
            preferred = parsed["preferred_amino_acids"]
            for site in SITES:
                aas = preferred[str(site)]
                assert 1 <= len(aas) <= 6
                assert all(len(a) == 1 and a in "ACDEFGHIKLMNPQRSTVWY" for a in aas)
            parsed["source"] = f"llm:{model}"
            return parsed
        except Exception as exc:  # 调用/解析失败一律回退并记录
            _log("HypothesisGenerator", "llm_failed_fallback", {"error": str(exc)})
            return None


# ------------------------------------------------------------- Mutation Designer
class MutationDesigner:
    """按假设为候选计算匹配度（命中偏好位点的比例），并生成候选子集。"""

    def hypothesis_match(self, variants, hypothesis: dict) -> np.ndarray:
        preferred = hypothesis["preferred_amino_acids"]
        match = np.zeros(len(variants))
        for pos, site in enumerate(SITES):
            pref = set(preferred[str(site)])
            match += np.array([v[pos] in pref for v in variants], dtype=float)
        return match / len(SITES)

    def design_pool(self, variants, hypothesis: dict, min_match=0.5):
        """候选子集：至少命中一半位点偏好的变体（全部经合法性校验）。"""
        match = self.hypothesis_match(variants, hypothesis)
        pool = [v for v, m in zip(variants, match) if m >= min_match]
        assert all(validate_variant(v) for v in pool)
        _log(
            "MutationDesigner",
            "deterministic",
            {"pool_size": len(pool), "min_match": min_match},
        )
        return pool, match


# ------------------------------------------------------------- Fitness Evaluator
class FitnessEvaluator:
    """调用 fitness 集成模型评分（工具函数封装）。"""

    def __init__(self, ensemble: FitnessEnsemble):
        self.ensemble = ensemble

    def score(self, variants):
        return self.ensemble.predict(variants)


# -------------------------------------------------------------- Scientific Critic
class ScientificCritic:
    """知识库审查：给出惩罚与可读标记，拦截非法序列。"""

    def review(self, variants):
        invalid = [v for v in variants if not validate_variant(v)]
        if invalid:
            raise ValueError(f"Critic 拦截非法变体: {invalid[:5]}")
        return knowledge_penalties(variants)

    def explain(self, variant: str):
        return knowledge_assessment(variant)


# ------------------------------------------------------------------- Agent 本体
class DirectedEvolutionAgent:
    def __init__(self, seed=42):
        self.seed = seed
        self.analyst = DataAnalyst()
        self.hypothesis_generator = HypothesisGenerator()
        self.designer = MutationDesigner()
        self.critic = ScientificCritic()
        self.last_hypothesis = None
        self.last_analysis = None

    def select_batch(self, observed_df, candidate_variants, batch_size,
                     use_knowledge=True):
        """一轮选批：分析→假设→设计→评分→审查→采集函数+多样性贪心。

        返回 (selected_variants, records)，records 含每条推荐的
        预测值、不确定性、知识惩罚、假设匹配度与推荐理由。
        """
        analysis = self.analyst.analyze(observed_df)
        hypothesis = self.hypothesis_generator.generate(analysis)
        self.last_analysis, self.last_hypothesis = analysis, hypothesis
        _, match = self.designer.design_pool(candidate_variants, hypothesis)

        ensemble = FitnessEnsemble(seed=self.seed).fit(
            observed_df["variant"].tolist(), observed_df["fitness"].values
        )
        evaluator = FitnessEvaluator(ensemble)
        pred_mean, pred_std = evaluator.score(candidate_variants)
        penalties = self.critic.review(candidate_variants)

        acquisition = (
            pred_mean
            + BETA_UNCERTAINTY * pred_std
            + HYPOTHESIS_BONUS * match
            - (penalties if use_knowledge else 0.0)
        )
        selected_idx = self._diversity_greedy(
            candidate_variants, acquisition, batch_size
        )

        records = []
        for rank, idx in enumerate(selected_idx, start=1):
            variant = candidate_variants[idx]
            penalty, flags = self.critic.explain(variant)
            records.append(
                {
                    "rank": rank,
                    "variant": variant,
                    "mutations": mutation_notation(variant),
                    "predicted_fitness": float(from_log10(pred_mean[idx])),
                    "predicted_log10_fitness": float(pred_mean[idx]),
                    "uncertainty_std_log10": float(pred_std[idx]),
                    "knowledge_penalty": float(penalty),
                    "hypothesis_match": float(match[idx]),
                    "acquisition_score": float(acquisition[idx]),
                    "reason": self._reason(
                        variant, pred_mean[idx], pred_std[idx], match[idx],
                        hypothesis, flags, penalty,
                    ),
                }
            )
        records.sort(key=lambda r: -r["acquisition_score"])
        for rank, record in enumerate(records, start=1):
            record["rank"] = rank
        _log(
            "Agent",
            "select_batch",
            {
                "use_knowledge": use_knowledge,
                "batch_size": batch_size,
                "selected": [r["variant"] for r in records],
            },
        )
        return [r["variant"] for r in records], records

    @staticmethod
    def _diversity_greedy(variants, acquisition, batch_size):
        """在采集分数 Top 池内贪心选批，惩罚与已选变体的相似度。"""
        pool_idx = np.argsort(-acquisition)[:SELECTION_POOL]
        pool_codes = encode([variants[i] for i in pool_idx])
        pool_score = acquisition[pool_idx].copy()
        max_sim = np.zeros(len(pool_idx))
        chosen_local = []
        available = np.ones(len(pool_idx), dtype=bool)
        for _ in range(batch_size):
            adjusted = pool_score - DIVERSITY_LAMBDA * max_sim
            adjusted[~available] = -np.inf
            pick = int(np.argmax(adjusted))
            chosen_local.append(pick)
            available[pick] = False
            sim = (pool_codes == pool_codes[pick]).mean(axis=1)
            max_sim = np.maximum(max_sim, sim)
        return [int(pool_idx[i]) for i in chosen_local]

    @staticmethod
    def _reason(variant, pred_log10, pred_std, match, hypothesis, flags, penalty):
        preferred = hypothesis["preferred_amino_acids"]
        matched_sites = [
            str(site)
            for pos, site in enumerate(SITES)
            if variant[pos] in set(preferred[str(site)])
        ]
        risk_flags = [f for f in flags if "保守" not in f]
        parts = [
            f"模型预测fitness={float(from_log10(pred_log10)):.2f}"
            f"（不确定性±{pred_std:.2f} log10）",
            f"命中假设偏好位点{','.join(matched_sites) if matched_sites else '无'}"
            f"（匹配度{match:.0%}）",
        ]
        if risk_flags:
            parts.append(f"知识惩罚{penalty:.3f}，审查提示：" + "；".join(risk_flags))
        else:
            parts.append(f"知识惩罚{penalty:.3f}，无明显风险标记")
        return "；".join(parts)
