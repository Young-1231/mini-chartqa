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

ACP 上的完整启动命令统一维护在 `acp-commands/1.md`，包括：

- rule reward 工具 RL 主实验
- LLM judge reward 工具 RL 主实验
- 无工具 prompt baseline
- checkpoint 在 test split 上的 rule/LLM judge 评测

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

## 快速检查

```bash
python3 -m unittest discover -s tests
python3 -m py_compile examples/reward_function/refocus.py examples/reward_function/refocus_llm.py data/preprocess.py
bash -n train.sh data/preprocess_data.sh acp-commands/repair_env_before_train.sh
```
