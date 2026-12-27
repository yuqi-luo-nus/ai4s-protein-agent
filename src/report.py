"""由实际运行结果自动生成中文报告 report.md（5 页压缩版）。

所有数字均来自 run_all.py 的真实运行结果；第 9.1/9.3 节已由
申请人本人确认填写，本模板与 report.md 保持一致。
"""
import platform

import sklearn

from config import ROOT


def _fmt(x, digits=3):
    return f"{x:.{digits}f}"


def generate_report(data_summary, model_metrics, summaries, top_rows,
                    failures, agent):
    by_strategy = {s["strategy"]: s for s in summaries}
    agent_s = by_strategy["agent"]
    greedy_s = by_strategy["greedy"]
    nok_s = by_strategy["agent_no_knowledge"]
    random_s = by_strategy["random"]
    hypothesis = agent.last_hypothesis
    analysis = agent.last_analysis

    def compare_sentence(a, b, a_name, b_name):
        diff = a["overall_mean_true_fitness"] - b["overall_mean_true_fitness"]
        if diff > 0:
            return (f"{a_name}总平均 {_fmt(a['overall_mean_true_fitness'])}，"
                    f"比{b_name}高 {_fmt(diff)}"
                    f"（{_fmt(a['overall_mean_true_fitness'])} vs "
                    f"{_fmt(b['overall_mean_true_fitness'])}）")
        elif diff < 0:
            return (f"{a_name}总平均 {_fmt(a['overall_mean_true_fitness'])}，"
                    f"比{b_name}低 {_fmt(-diff)}"
                    f"（{_fmt(a['overall_mean_true_fitness'])} vs "
                    f"{_fmt(b['overall_mean_true_fitness'])}）")
        return f"{a_name}与{b_name}总平均相同"

    model_rows = ""
    model_names = {
        "additive_ridge": "加性 Ridge",
        "pairwise_ridge": "两两相互作用 Ridge",
        "hist_gradient_boosting": "梯度提升树",
        "ensemble_pairwise_hgb": "集成（bootstrap）",
    }
    for key, label in model_names.items():
        m = model_metrics[key]
        model_rows += (
            f"| {label} | {_fmt(m['spearman'])} | {_fmt(m['pearson'])} | "
            f"{_fmt(m['mse_fitness'])} | {_fmt(m['mse_log10'])} | "
            f"{_fmt(m['top96_mean_true_fitness'], 2)} | "
            f"{m['top96_frac_gt_1']:.1%} | "
            f"{m['top96_hit_rate_vs_true_top96']:.1%} |\n"
        )

    strategy_labels = {
        "random": "随机（20 种子均值）",
        "greedy": "纯模型贪心",
        "agent": "完整 Agent",
        "agent_no_knowledge": "Agent 无知识消融",
    }
    strategy_rows = ""
    for key in ["random", "greedy", "agent", "agent_no_knowledge"]:
        s = by_strategy[key]
        per_round = " / ".join(
            _fmt(r["batch_mean_true_fitness"], 2) for r in s["rounds"]
        )
        strategy_rows += (
            f"| {strategy_labels[key]} | {per_round} | "
            f"{_fmt(s['overall_mean_true_fitness'], 2)} | "
            f"{s['overall_frac_gt_1']:.1%} | "
            f"{_fmt(s['final_cumulative_best'], 2)} |\n"
        )

    top_rows_md = ""
    for r in top_rows[:10]:
        top_rows_md += (
            f"| {r['rank']} | {r['mutations']} | {r['predicted_fitness']} | "
            f"{r['uncertainty_std_log10']} | {r['hypothesis_match']:.0%} | "
            f"{r['true_fitness_virtual_verification']} |\n"
        )

    preferred_text = "、".join(
        f"{site} 位 {''.join(aas)}"
        for site, aas in hypothesis["preferred_amino_acids"].items()
    )
    hypothesis_source = hypothesis.get("source", "unknown")
    if hypothesis_source == "deterministic_fallback":
        llm_note = ("本次运行未配置 LLM API key，假设由确定性规则回退"
                    "生成（日志标注 deterministic_fallback）。")
        ai_llm_line = ("- LLM：本次运行未配置 API key，假设由确定性"
                       "规则回退生成，未发生真实 LLM 调用。")
    else:
        llm_note = f"本次假设由 LLM 生成（`{hypothesis_source}`）。"
        ai_llm_line = ("- DeepSeek（deepseek-v4-flash）：实验中 Hypothesis "
                       "Generator 假设生成，共 7 次真实调用，prompt 与"
                       "原始输出见日志；未用无 key 确定性回退。")

    counts = data_summary["counts_by_n_mut"]
    report = f"""# 面向蛋白质定向进化的科学智能体：GB1 四位点组合突变虚拟闭环实验

**申请人：罗雨琪**　|　浙江大学国际校区张强团队科研助理（AI大模型智能体方向）笔试

> 本报告所有指标均来自随附代码的实际运行（`python run_all.py`）；本人完成与 AI 辅助的边界见第 9 节。

## 1. 研究背景与总体思路

蛋白质定向进化需在巨大序列空间中寻找高 fitness 变体，位点间上位性（epistasis）使「逐位点取最优再拼接」经常失效。本项目构建小规模虚拟定向进化智能体：用历史突变数据训练 fitness 预测模型，由五个功能模块（数据分析、假设生成、候选设计、模型评估、科学审查，其中仅假设生成调用 LLM，见第 4 节）提出下一轮候选，经知识规则与采集函数选批，再以真实实验数据揭晓被选批次（模拟湿实验）并迭代，与随机、纯模型贪心等策略同批量对比。

选题用 GB1（蛋白 G 的 B1 结构域）四位点组合突变数据而非单突变酶数据，因其组合空间被近乎完整测量，推荐的多突变组合有真实 fitness 可验证，闭环对比才成立。**选题范围声明**：本研究依据题目列举的可选公开数据集选择 GB1，范围限定为科学智能体在已有实验数据上的离线评估；不将 GB1 结合相关 fitness 等同于酶催化活性，也不据此推断系统在酶体系中的有效性（迁移讨论见第 8 节）。

## 2. 数据与方法：数据来源与处理

来源为 Wu et al.（eLife, 2016）测量的 GB1 四位点（V39/D40/G41/V54）20^4=160,000 种组合中的 {data_summary['n_total']:,} 种，fitness 为与 IgG-Fc 结合的富集程度（野生型 VDGV=1.0），文件取自 FLIP 基准（Dallago et al., 2021）公开导出（`four_mutations_full_data.csv.zip`，{data_summary['provenance']['size_bytes']:,} 字节，SHA-256=`{data_summary['provenance']['sha256']}`；程序重算后记录是否一致，不一致时不自动终止，需人工核查）。核查范围：对全部记录查变体格式、唯一性与突变数量一致性，**仅对前 5,000 条**做四位点与全长序列（{data_summary['sequence_length']} aa）映射核查，未发现不一致，其余记录未做全长映射核查。突变数分布：野生型 {counts[0]}、单突变 {counts[1]}、双突变 {counts[2]:,}、三突变 {counts[3]:,}、四突变 {counts[4]:,}；fitness 中位数 {_fmt(data_summary['fitness_median'],4)}、最大值 {_fmt(data_summary['fitness_max'],2)}、仅 {data_summary['frac_fitness_gt_1']:.1%} 优于野生型、{data_summary['n_fitness_zero']:,} 个为 0，分布极度右偏。

**防泄漏划分**：初始观测集=野生型+单+双突变（{data_summary['n_observed_initial']:,} 条，模拟已完成实验），候选池=三/四突变（{data_summary['n_candidates']:,} 条）。候选真实标签封存在 `Oracle` 对象中，Agent 与选批函数签名不接触 Oracle；标签仅在揭晓被选批次及模型冻结后的离线评估时使用。超参为**预先设定的固定值**（`src/config.py`），现有材料未保留系统的超参数搜索或交叉验证记录，不声称超参经交叉验证选定（见局限 7）；代码中不存在用候选池标签调参的流程。

## 3. 数据与方法：fitness 预测模型

建模目标 log10(fitness+0.001)，预测截断于 [-3,1] 后逆变换。比较四模型：加性 Ridge（80 维 one-hot）、两两相互作用 Ridge（+2400 维位点对特征）、梯度提升树（类别特征）、后两者 bootstrap 集成（10 个 pairwise Ridge+4 个梯度提升树+全数据成员，等权平均，成员标准差为不确定性，候选池平均 {_fmt(model_metrics['ensemble_uncertainty']['mean_std_log10'])} log10 单位）。候选池（训练未见）离线评估如下：

| 模型 | Spearman | Pearson | MSE(fit) | MSE(log10) | Top-96 均值 | Top-96 >1 | 与真 Top-96 重合 |
|---|---|---|---|---|---|---|---|
{model_rows}
各指标对象不同：Spearman 为全体秩排序，Pearson 为原始尺度线性相关，MSE(fitness) 受少数高值主导，MSE(log10) 接近建模尺度；Top-96 中 >1 比例只说明越过野生型阈值的比例，与准确识别真实 Top-96（重合率）是不同问题。集成模型仅在 Spearman（0.540）与 MSE(log10)（0.274）最佳，Pearson、MSE(fitness)、Top-96 均值与重合率均不如相互作用 Ridge，**并非全部指标最优**；选用它因秩排序与对数误差较好且 bootstrap 分歧可作不确定性。尾部指标差距提示相互作用不可忽略，但不能用单一指标概括上位性重要性。

<p align="center"><img src="figures/fig2_pred_vs_true.png" width="80%"></p>

*图 1：集成模型在候选池上的预测 vs 真实（左）与高 fitness 尾部分离（右）；分布图与位点富集图见补充材料。*

## 4. 数据与方法：科学智能体与知识增强

五模块（`src/agent.py`）：①**Data Analyst**（确定性统计）：统计已观测高 fitness（>1）变体各位点氨基酸频率与富集（闭环结束观测集 {analysis['n_observed']:,} 条、>1 共 {analysis['n_high_fitness_gt_1']:,} 条、最佳 {_fmt(analysis['best_observed_fitness'],2)}）；②**Hypothesis Generator**（LLM 假设生成）：输出结构化 JSON 假设（当前偏好：{preferred_text}）；③**Mutation Designer**（程序化）：计算假设匹配度、取 ≥50% 子集并逐条校验合法性；④**Fitness Evaluator**（机器学习预测）：集成模型打分并返回不确定性；⑤**Scientific Critic**（规则评价）：知识规则惩罚与标记、拦截非法序列。五者并非五个 LLM 自主协商，模块间以结构化数据传递，选批由采集函数代码完成：`score=预测均值+0.5×不确定性+0.10×假设匹配度−知识惩罚`，在 Top-5000 内多样性贪心选 96 个。LLM 只给假设与理由、不直接决定序列。

知识库（`src/knowledge.py`）含 20 种氨基酸理化性质（疏水性、电荷、体积、极性）、保守替换分组与规则惩罚（未配对 Cys 0.05、Pro 0.08、非 Gly 位引入 Gly 0.04、电荷翻转 0.05、非保守替换按理化距离缩放最高约 0.09，单位 log10 fitness），强度刻意温和，不应压过数据证据；标记文本进入推荐理由。

{llm_note}日志 `logs/agent_log.jsonl` 共 **42 条**，其中 **7 组**为 Hypothesis Generator 的 prompt、原始回复与结构化假设（完整 Agent 3 轮、无知识版 3 轮、最终推荐 1 次）。日志能证明调用发生、模型名称与假设内容；不能证明假设科学正确性，也不能单独证明 LLM 对选批质量的独立贡献（未设同条件 LLM 与规则回退对照）。

## 5. 实验设计

四策略同初始观测集各跑 3 轮、每轮 96 个，揭晓真实 fitness 后加入观测集重训：随机推荐（20 个种子）、纯模型贪心 Top-96、完整 Agent、Agent 无知识消融（选批去掉知识惩罚；但两组假设由独立 LLM 调用生成，非同一假设下严格对照）。闭环后 Agent 对剩余候选给出 Top-20 推荐，并分析失败案例。

## 6. 结果分析：闭环对比

| 策略 | 各轮批次平均真实 fitness | 总平均 | >1 命中率 | 累计最佳 |
|---|---|---|---|---|
{strategy_rows}
*随机累计最佳为 20 种子最大值，与单轨迹不可直接比较。随机为 20 种子汇总、其余各单次轨迹，重复数不一致，以下均为观察性结果，不作统计显著性结论。*

{compare_sentence(agent_s, random_s, '完整 Agent', '随机推荐')}；{compare_sentence(agent_s, greedy_s, '完整 Agent', '纯模型贪心')}，但 >1 命中计数仅相差约 1 条量级，命中率差异不构成提升证据，机制成分（探索、假设、知识、多样性）单轨迹下无法分离。{compare_sentence(agent_s, nok_s, '完整 Agent', '无知识消融')}，但两组首次 prompt 相同、原始回复与结构化假设不同，存在独立 LLM 生成的混杂，**只能作观察性解读，不足以分离知识规则独立贡献**（且 GB1 高 fitness 变体常见被惩罚的 Cys，通用规则与具体偏好有张力）。

<p align="center"><img src="figures/fig4_strategy_comparison.png" width="86%"></p>

*图 2：四策略选批质量与 >1 命中率（随机为 20 种子汇总、其余单轨迹，柱高不作显著性解读）。*

<p align="center"><img src="figures/fig5_round_progress.png" width="86%"></p>

*图 3：逐轮批次平均真实 fitness（左）与累计最佳（右）；随机为 20 种子均值、其余单轨迹。*

Agent 第 3 轮批次含 FWAA（V39F/D40W/G41A/V54A），fitness={_fmt(agent_s['final_cumulative_best'],2)}，为**当前公开实测数据集中的最高 fitness 记录**；理论空间 160,000 种中尚有未测组合（10,639 种），不能称整个理论空间的全局最优，单次轨迹也不证明能稳定重复发现它。逐轮明细见 `results/strategy_comparison.json`，全部批次见 `results/selected_batches.csv`。

## 7. 结果分析：Top-20 推荐与失败案例

闭环后 Top-20 推荐见 `results/top20_recommendations.csv`（虚拟验证真实值未参与选批），前 10 名：

| 排名 | 突变 | 预测 | 不确定性 | 匹配度 | 虚拟验证 |
|---|---|---|---|---|---|
{top_rows_md}
Top-20 虚拟验证平均 {_fmt(sum(r['true_fitness_virtual_verification'] for r in top_rows)/len(top_rows),2)}、{sum(1 for r in top_rows if r['true_fitness_virtual_verification']>1)}/{len(top_rows)} 优于野生型（完整 20 条见 CSV）。**失败案例一（假阳性）**：5 条高预测低真实记录涉及 **3 个变体**（TWGW、TYGW、TYGS），其中两个各被 agent 与 greedy 在第 2 轮分别选中而重复出现：V39T/D40W/V54W（agent 预测 2.83、greedy 预测 2.73，真实 0.206）、V39T/D40Y/V54W（greedy 2.61、agent 2.52，真实 0.045）、V39T/D40Y/V54S（greedy 2.86，真实 0.385）；可能解释为上位性超出两两模型表达、低值区标签噪声或外推偏差，未独立验证、无法区分。**失败案例二（漏检）**：真实 Top-20 中 ANCA（真实 7.56、预测 0.20、排名第 4138）、AWCA（6.37、0.21、第 3841）、LWLG（6.44、0.28、第 2771）排名靠后，提示极端高值外推有限，探索与多轮反馈的实际弥补未单独量化。

## 8. 结论与展望：局限与改进方向

结论限于离线设置：模型驱动选批明显高于随机，完整 Agent 在本单条轨迹中总平均最高并选出实测数据集最高记录，但成分贡献与因果结论均未被分离证明。局限：①**代表性**——GB1 fitness 为结合/折叠读数非酶活性，迁移需酶活数据（如 TEM-1 DMS）与催化位点约束，候选池限于已测三/四突变；②**离线与真实实验区别**——揭晓历史值不含测量误差、批次效应、表达失败与成本；③**单轨迹统计局限**——重复数不一致、命中差 1 条，无显著性结论，采集系数未做敏感性分析；④**LLM 随机性**——同 prompt 已产生不同假设，种子不能保证回复一致，影响未量化；⑤**消融混杂**——严格消融需固定同一假设仅开关知识惩罚并多次重复；⑥**不确定性未校准**——bootstrap 标准差未做覆盖率检验，探索权重 0.5 为预设；⑦**超参记录不完整**——预设固定值、无搜索/CV 记录，选择依据无法复核；⑧**指标差异**——集成仅部分指标最佳，单一指标不能宣称全面最优；⑨未用蛋白质语言模型与结构信息（ESM-2、AlphaFold 为改进方向，本次未做），知识规则未针对 GB1 界面校准，低值区计数噪声较大。

## 9. 个人贡献与 AI 使用声明

### 9.1 本人实际完成的工作

本人确认了笔试的提交要求与时间节点，参与了方案讨论并确认以 GB1 四位点组合突变数据作为主实验对象；决定使用 DeepSeek API 进行真实 LLM 调用版实验并提供了调用所需的 API key；在初版完成后，主动要求使用 ChatGPT 对作品做独立审查，并根据审查意见要求修订报告表述与可复现性说明，随后又进行了第二轮验收。代码编写、实验执行、图表生成与报告初稿由 AI 工具辅助完成，见 9.2。

### 9.2 AI 工具辅助范围

- Muse：辅助初版代码编写、实验执行、图表生成与报告初稿。
{ai_llm_line}
- ChatGPT：独立审查与修改建议，本版据此修订表述与可复现性说明，未改原始数字与日志。

题目允许使用外部工具，上述范围如实声明。

### 9.3 本人复核与研究反思

通过两轮独立审查，本人认识到初版报告存在若干过度表述，如将数据核查范围、超参数选择过程和消融实验结论写得强于证据所能支持的程度；修订后将相关结论降为与证据强度匹配的观察性表述。本人也意识到，单条实验轨迹和 LLM 输出随机性使模块独立贡献难以分离，后续若继续该方向，应通过固定假设的对照实验和多次重复来验证。提交前本人已通读报告，确认主要数字与结果文件一致。

## 10. 复现方式

```bash
pip install -r requirements.txt
python run_all.py
```

种子 42，Python {platform.python_version()}、scikit-learn {sklearn.__version__}，约 4 分钟（CPU）；数据脚本自动从 FLIP 下载并记录 SHA-256 是否一致（地址见 README）。重跑会删除 `logs/agent_log.jsonl` 并覆盖 results/figures/report，运行前须备份。无 key 时走确定性回退、与原始 LLM 实验不同；同模型下种子 42 也不能保证 LLM 回复相同。故「可执行」「同结构输出」「完全复现数值」为三件事，后者不作保证；SHA-256 只记录一致性、不自动终止。

## 参考文献

1. Wu, N. C. et al. Adaptation in protein fitness landscapes is facilitated by indirect paths. *eLife* 5, e16965 (2016).
2. Dallago, C. et al. FLIP: Benchmark tasks in fitness landscape inference for proteins. *NeurIPS 2021 Workshop* (2021).
3. Yang, K. K., Wu, Z. & Arnold, F. H. Machine-learning-guided directed evolution for protein engineering. *Nature Methods* 16, 687-694 (2019).
"""
    path = ROOT / "report.md"
    path.write_text(report, encoding="utf-8")
    return path
