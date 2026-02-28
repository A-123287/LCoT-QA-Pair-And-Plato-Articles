# LCoT QA 和 Plato 文章生成

面向材料科学（Materials Science）的合成数据生成流水线：自动构建可验证的长链推理问答（LCoT QA），并基于检索到的高相关问答生成百科风格长文训练数据。

## 项目简介

本项目将大模型协同流程拆分为 3 个阶段：

1. **Socrates 阶段**：生成问题、独立求解并做答案一致性验证，产出高质量 QA。
2. **检索与筛选阶段**：基于领域关键词构建倒排索引，并进行 Top-K 过滤与去重。
3. **Plato 阶段**：基于每个关键词对应的高相关 QA 生成长篇科普文章与训练样本。

项目适合用于：

- 指令微调数据构建（问答 + 长文）
- 领域知识增强训练语料生产
- 材料科学方向的自动化内容生成与知识组织

## 功能特性

- 多模型 API 池轮询（支持并发与容错）
- 断点续跑（已有结果自动跳过）
- 三阶段串联流程（QA -> 索引 -> 文章）
- 检索结果 Top-K 排序与相似度去重
- 双输出形式：`JSONL` 训练数据 + `Markdown` 文章文件

## 数据与规模（当前仓库快照）

截至 **2026-02-28**：

- 领域数：`100`
- 基础关键词总数：`5000`
- `LCoT_QA_Pair.jsonl`：`16663` 条
- `Plato_Training_Data.jsonl`：`4911` 条

## 工作流

```text
fields and keywords.json
        |
        v
KeywordGenerator.py -> keywords_for_search.json
        |
        v
Socrates.py (gen -> solve -> validate) -> LCoT_QA_Pair.jsonl
        |
        v
BrainStormSearchEngine.py + ranker.py
        |
        v
knowledge_index_raw.json / knowledge_index_refined.json
        |
        v
Plato.py -> Plato_Articles/*.md + Plato_Training_Data.jsonl
```

## 项目结构

| 文件 | 作用 |
| --- | --- |
| `main.py` | 主入口，串联全部阶段 |
| `config.py` | 主题、领域词表、API 池配置 |
| `Socrates.py` | 题目生成、求解、答案一致性验证 |
| `KeywordGenerator.py` | 关键词扩展与搜索词映射生成 |
| `BrainStormSearchEngine.py` | 倒排索引构建 |
| `ranker.py` | Top-K 评分、去重与多样性筛选 |
| `Plato.py` | 长文生成（SciencePedia 风格） |
| `fields and keywords.json` | 领域与基础关键词定义 |

## 环境要求

- Python `3.10+`（建议）
- 可访问的 OpenAI 兼容 API
- Windows / Linux / macOS 均可

安装依赖（当前代码最小依赖）：

```bash
pip install openai tqdm json-repair
```

## 快速开始

### 1) 克隆并进入目录

```bash
git clone <repo-url>
cd LCoT-QA-and-Plato-Generator
```

### 2) 配置 API 与主题

编辑 `config.py`：

- 设置 `SUBJECT`（默认材料科学）
- 填写 API 池配置（`DS_API_CONFIG` / `VOLC_API_CONFIG` / `XUNFEI_DS_API_CONFIG`）
- 每个配置项需包含：
  - `key`
  - `base`
  - `model`

> 提示：仓库中的 key 已脱敏，需替换为你自己的有效凭证。

### 3) 运行主流程

```bash
python main.py
```

默认执行顺序：

1. `generate_search_keywords_map(...)`
2. `run_socrates_phase()`
3. `run_indexing_phase(...)`
4. `run_plato_phase(...)`

## 产物说明

| 文件/目录 | 说明 |
| --- | --- |
| `keywords_for_search.json` | 领域关键词扩展映射（可缓存复用） |
| `LCoT_QA_Pair.jsonl` | QA 训练样本（Socrates 阶段输出） |
| `knowledge_index_raw.json` | 倒排索引原始结果（运行时生成） |
| `knowledge_index_refined.json` | Top-K 筛选后的索引结果（运行时生成） |
| `Plato_Articles/` | 按领域/关键词拆分保存的 Markdown 文章 |
| `Plato_Training_Data.jsonl` | 长文训练样本（Plato 阶段输出） |

## 数据格式

### 1) QA 样本（`LCoT_QA_Pair.jsonl`）

```json
{
  "instruction": "问题文本",
  "input": "",
  "output": "【深度推导】...\n\n【答案总结】...",
  "meta": {
    "task_id": "uuid",
    "type": "multiple_choice|calculation|code|short_text",
    "field": "子领域名"
  }
}
```

### 2) 文章样本（`Plato_Training_Data.jsonl`）

```json
{
  "instruction": "请以《...》风格撰写...",
  "input": "",
  "output": "# 标题\n\n正文（Markdown）",
  "meta": {
    "subject": "Materials Science (...)",
    "field": "子领域名",
    "keyword": "关键词",
    "source": "Synthetic_Plato"
  }
}
```

## 关键参数（默认值）

位于 `main.py`：

- `MAX_WORKERS_SOCRATES = 32`
- `MAX_WORKERS_PLATO = 48`
- `BATCH_SIZE = 4`
- `TARGET_PER_FIELD = 200`
- 索引筛选：`k = 20`，`sim_threshold = 0.65`

并发较高，首次运行建议根据 API 配额与机器资源下调线程数。

## 断点续跑与缓存策略

- 已存在 `keywords_for_search.json` 时直接加载，不重复生成
- `LCoT_QA_Pair.jsonl` 会按 field 统计进度并补齐缺口
- 文章阶段检测已有 Markdown 文件（且内容长度足够）后自动跳过
- 索引阶段优先复用 `knowledge_index_refined.json` / `knowledge_index_raw.json`

## 常见问题

### Q1：并发运行频繁报错或限流怎么办？

- 降低 `MAX_WORKERS_SOCRATES` 与 `MAX_WORKERS_PLATO`
- 减少 API 池中无效 key，确保每个 endpoint 稳定可用

### Q2：想从零重跑怎么办？

删除缓存与产物文件后重新执行 `python main.py`（如 `keywords_for_search.json`、`LCoT_QA_Pair.jsonl`、索引文件、`Plato_Articles/`、`Plato_Training_Data.jsonl`）。

### Q3：结果是否完全可复现？

不可保证完全复现。流程依赖大模型采样与多线程调度，不同时间与模型状态下结果会有差异。

