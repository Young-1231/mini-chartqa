# MINI_CHARTQA

Mini ChartQA 是一个基于 Qwen2.5-VL、verl/EasyR1、Ray/FSDP 和 vLLM 的图表问答多模态 RL 项目。训练流程支持模型先生成视觉工具调用，对图表进行高亮/遮罩/框选，再把编辑后图像拼入第二轮 rollout，并用 rule reward 或 LLM judge reward 优化最终答案。

## 环境准备

```bash
pip install -r requirements.txt
```

## 数据准备

`data/preprocess.py` 会生成 train/val/test 三个 split；如果本地没有 test jsonl，会自动跳过。

```bash
cd data
bash preprocess_data.sh
```

## 运行

规则 reward 主实验：

```bash
bash train.sh
```

LLM judge reward 主实验：

```bash
JUDGE_OPENROUTER_API_KEY=<your-key> \
REWARD_TYPE=llm_batch \
REWARD_FUNCTION=./examples/reward_function/refocus_llm.py:compute_score \
EXPERIMENT_NAME=mini_chartQA_llm_judge_reward \
bash train.sh
```

默认输出：

- 日志：`logs/mini_chartQA-<RUN_ID>.log`
- checkpoint：`experiments/mini_chartQA/<RUN_ID>/checkpoints/`
- 运行信息：`experiments/mini_chartQA/<RUN_ID>/run_info.env`

可通过 `EXPERIMENT_NAME`、`RUN_ID`、`EXPERIMENT_ROOT`、`CHECKPOINT_DIR`、`LOG_DIR`、`LOG_FILE`、`TRAIN_FILES`、`VAL_FILES`、`FORMAT_PROMPT`、`VAL_ONLY`、`LOAD_CHECKPOINT_PATH` 覆盖保存位置和实验模式。

## 实验命令

ACP 上的完整启动命令分两批维护：

- `acp-commands/1.md` — **v1 实验 1–5**（rule reward 主实验、LLM judge reward 主实验、无工具 prompt baseline、两个 checkpoint 在 test split 上的评测）。
- `acp-commands/2.md` — **v2 实验 6–9**（reward 升级为 [`examples/reward_function/refocus_v2.py`](examples/reward_function/refocus_v2.py)，加入 tool shaping / length floor / format gate；含一组 test 上的对照评测）。

设计动机和 reward 形状解释见 [docs/v2_design.md](docs/v2_design.md)，跨实验分析与图表见 [reports/experiments_comparison/index.html](reports/experiments_comparison/index.html)。

## v2 reward 升级要点

针对 v1 实验 1–5 暴露的三个问题（短答案 shortcut / tool_call_ratio 单调下滑 / 格式漂移），v2 在保持 outcome reward 主导地位的前提下加了三个**便宜、可解释、可关停**的过程信号：

- `delta_format` —— 缺 `FINAL ANSWER` / `TERMINATE` 时软扣分（最多 5%）
- `delta_length` —— 没用工具且回答太短时（< 20 tokens）软扣分
- `delta_tool` —— 工具合法执行 + 答案至少半对时给 +5%；工具调用失败扣 5%

每条都可以通过 `REFOCUS_V2_*` 环境变量单独关掉（设为 0），方便消融实验。完整字段表与默认值在 `examples/reward_function/refocus_v2.py:ShapingConfig`。

## 版本管理

仓库只管理源码、配置、文档和小型示例图片。以下高体量或高频变动内容通过 `.gitignore` 排除：

- `checkpoints/`
- `experiments/`
- `logs/`
- `datasets/`
- `data/ChartQA/`
- `data/chartqa_vcot/`
- `*.zip`、`*.parquet`、`*.pt`、`*.safetensors`

judge API key 不应写入仓库。LLM judge 优先从 `JUDGE_OPENROUTER_API_KEY` 或 `OPENROUTER_API_KEY` 读取密钥；本地私有配置可写入被忽略的 `judge/judge_info.local.json`。

## 快速检查（CPU-only）

```bash
bash scripts/validate.sh
```

`validate.sh` 一次性跑 5 个 stage：`py_compile`、`bash -n`、`unittest discover`、v2 reward invariant smoke、可选的 `pytest`。在 GPU 训练任务前先跑一遍，能拦掉 90% 的低级 bug。

也可以分步跑：

```bash
python3 -m unittest discover -s tests        # v1 + v2 全部 reward 单测（28 个）
python3 -m py_compile \
  examples/reward_function/refocus.py \
  examples/reward_function/refocus_llm.py \
  examples/reward_function/refocus_v2.py \
  data/preprocess.py
bash -n train.sh data/preprocess_data.sh acp-commands/repair_env_before_train.sh
```

## 把 v2 训练日志接入分析报告

每个 v2 实验跑完后，用 `scripts/extract_metrics.py` 把训练日志解析成 `reports/experiments_comparison/metrics.json` 的格式：

```bash
python3 scripts/extract_metrics.py \
  --name rule_v2 \
  --log logs/mini_chartQA_rule_v2-<RUN_ID>.log \
  --out reports/experiments_comparison/metrics.json --merge
```

`--test-eval` 用于单步评测 run（实验 7、9）。`reports/experiments_comparison/index.html` 已经按 v1 / v2 同一份 JSON schema 渲染，新增 series 即时可见。
