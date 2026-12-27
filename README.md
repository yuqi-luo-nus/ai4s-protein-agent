# 面向蛋白质定向进化的科学智能体（GB1 虚拟闭环实验）

浙江大学国际校区张强团队科研助理（AI大模型智能体方向）笔试项目。
用 GB1 四位点（V39/D40/G41/V54）组合突变 fitness 数据，构建
「数据分析 → 假设生成 → 候选设计 → 模型评估 → 知识审查 → 选批 →
虚拟实验揭晓 → 重训」的定向进化智能体闭环，并与随机、纯模型贪心
策略做同等批量对比。GB1 为结合蛋白，其 fitness 不等同于酶催化
活性；本项目为已有实验数据上的离线评估（见报告第 1、8 节）。

**文件导航**：主报告 `report.pdf` / `report.md`（5 页，正式提交版）；
`results/` 结果与 Top-20 推荐；
`figures/` 图；`logs/agent_log.jsonl` Agent 日志；`src/` 代码；
`run_all.py` 一键重跑（覆盖行为见下）。

## 快速开始

```bash
pip install -r requirements.txt
python run_all.py
```

流程：数据下载与核查 → fitness 模型基准 → 四策略 3 轮闭环
（每轮 96 个）→ Top-20 推荐 → 失败案例 → 5 张图 → 中文报告
（`report.md`，并尽量生成 `report.pdf`）。

> **警告（覆盖行为）**：`run_all.py` 启动时会删除已有
> `logs/agent_log.jsonl`（`LOG_FILE.unlink()`），并覆盖 `results/`、
> `figures/`、`report.md`、`report.pdf`。重新运行前请先备份原始
> 实验材料；随包附带的 results/figures/logs/report 为原始实验记录。

可选：生成 PDF 报告需额外依赖 `pip install markdown weasyprint`；
未安装时自动跳过，Markdown 报告不受影响。

## LLM 配置：默认示例与原始实验配置的区别

代码通过 OpenAI-compatible 接口调用 LLM（环境变量
`OPENAI_API_KEY` / `OPENAI_BASE_URL` / `OPENAI_MODEL`）。
**代码默认值与下例仅为配置示例，不是原始实验配置**：

```bash
export OPENAI_API_KEY=<your-api-key>
export OPENAI_BASE_URL=https://api.openai.com/v1   # 示例
export OPENAI_MODEL=gpt-4o-mini                    # 代码默认值（示例）
python run_all.py
```

**原始实验实际配置**：模型 `deepseek-v4-flash`（经
OpenAI-compatible 接口设置 `OPENAI_MODEL=deepseek-v4-flash` 及
对应服务商的 `OPENAI_BASE_URL`），共 7 次调用，prompt、原始回复与
结构化假设见 `logs/agent_log.jsonl`。密钥不随包提供，也不应写入
代码或提交材料。

无 key 或调用失败时，假设由确定性规则回退生成（基于富集统计），
并在日志中标注 `deterministic_fallback`；该路径与原始 LLM 实验
不同，结果不能视为原始实验的复现。

## 可复现性边界

以下三者不能等同：

1. **程序能够正常执行**：依赖与数据就绪时 `python run_all.py`
   可跑完整流程（CPU，约数分钟）。
2. **生成相同结构的输出**：results/figures/logs/report 的文件结构
   与字段一致。
3. **完全复现报告数值**：不作保证。无 API key 时走确定性回退，
   与原始 LLM 实验存在区别；即使配置同一模型，固定随机种子 42
   也不能保证外部 LLM 返回完全相同的回复（日志中相同 prompt 的
   两次调用已产生不同假设），后续选批与指标随之变化。

随机种子固定为 42（random 策略用 20 个种子）。

## 运行环境

`requirements.txt` 为最低依赖版本下限，不是实际实验的锁定版本。
项目虚拟环境中可核查的实际版本如下（其中 Python 与 scikit-learn
与报告第 10 节记录一致；原始运行未另行保存环境快照，故下表为
当前项目环境记录，不声称为原始运行的完整环境证明）：

| 组件 | 实际版本（项目 venv） | requirements.txt 下限 |
|---|---|---|
| Python | 3.12.3 | — |
| numpy | 1.26.4 | >=1.26 |
| pandas | 2.1.4 | >=2.0 |
| scipy | 1.11.4 | >=1.11 |
| scikit-learn | 1.6.1 | >=1.4 |
| matplotlib | 3.6.3 | >=3.8 |
| Markdown（PDF 可选） | 3.11.5 | — |
| WeasyPrint（PDF 可选） | 70.0 | — |

注意 matplotlib 实际版本（3.6.3）低于 requirements.txt 下限
（>=3.8），说明 requirements.txt 并非按实际环境锁定；按
requirements.txt 全新安装得到的环境与原始环境可能不同。

## 数据

- 来源：Wu et al., *eLife* 2016 测量的 GB1 四位点组合突变 fitness
  （160,000 种组合中实测 149,361 种，野生型 VDGV fitness=1）；
  文件为 FLIP 基准（Dallago et al., 2021）公开导出。
- 下载地址（脚本缺失时自动下载）：
  https://raw.githubusercontent.com/J-SNACKKB/FLIP/9f58a97455d4133669c04b0a723f9d6e49e29eb2/splits/gb1/four_mutations_full_data.csv.zip
- 校验：记录的 SHA-256 =
  `85692d808dcd3ae54fa2ac31f4e590858d4582369b6c7b05df299b9b6c383bff`。
  程序运行时重新计算 SHA-256，并将是否与记录值一致写入
  `results/data_summary.json` 的 `sha256_matches_recorded` 字段；
  **不一致时程序不自动终止**，需人工核查——这不是强制完整性验证。
- 数据核查范围：全部记录查变体格式、唯一性与突变数量一致性；
  四位点与全长序列的映射核查仅对前 5,000 条记录进行
  （`src/data.py` 中 `df.head(5000)`）。
- 划分（防泄漏）：初始观测集 = 野生型+单突变+双突变（2,168 条）；
  候选池 = 三/四突变（147,193 条），真实标签封存在 `Oracle` 中，
  Agent/选批逻辑不接触，仅虚拟实验揭晓批次与离线评估时使用。
- 超参为预设固定值（`src/config.py`），无系统的调参/交叉验证
  记录留存（见报告第 8 节）。

## 目录结构

```
run_all.py            重新运行全部实验（注意覆盖行为，见上）
requirements.txt      依赖下限（非实际锁定版本）
src/
  config.py           路径、位点、种子与超参
  data.py             数据下载/核查/防泄漏划分（Oracle 分离）
  features.py         变体编码、one-hot 与两两相互作用特征
  knowledge.py        氨基酸理化性质、保守分组、规则惩罚
  models.py           加性/相互作用 Ridge、梯度提升树、bootstrap 集成
  agent.py            五模块 Agent + 采集函数 + 多样性选批
  experiment.py       四策略虚拟闭环（random/greedy/agent/无知识消融）
  plots.py            结果绘图
  report.py           由实际结果生成 report.md
  pdf_report.py       report.md → report.pdf（可选依赖）
examples/
  hypothesis_example_ai.json   开发期 AI 生成的示例假设（格式展示）
results/              指标 JSON/CSV、Top-20 推荐、失败案例
figures/              5 张结果图
logs/agent_log.jsonl  Agent 全程日志（42 条，含 7 组 LLM 调用记录）
report.md / report.pdf  中文主报告（5 页）
```

## 主要结果文件

- `results/top20_recommendations.csv`：最终 Top-20 推荐（突变记号、
  预测 fitness、不确定性、知识惩罚、假设匹配度、推荐理由，
  及虚拟验证真实值列，该值未参与选批）
- `results/model_metrics.json`：各模型 Spearman/Pearson/MSE/Top-k
- `results/strategy_comparison.csv/.json`：四策略逐轮与总体对比
  （随机为 20 种子汇总，其余为单次轨迹）
- `results/selected_batches.csv`：各策略每轮所选批次及真实 fitness
- `results/failure_cases.json`：高预测低真实与漏检案例
