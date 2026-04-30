# MINI_CHARTQA

## 环境准备
pip install -r requirements.txt

## 数据准备
cd data
bash preprocess_data.sh

## 运行
bash train.sh

默认输出：

- 日志：`logs/mini_chartQA-<RUN_ID>.log`
- checkpoint：`experiments/mini_chartQA/<RUN_ID>/checkpoints/`
- 运行信息：`experiments/mini_chartQA/<RUN_ID>/run_info.env`

可通过 `EXPERIMENT_NAME`、`RUN_ID`、`EXPERIMENT_ROOT`、`CHECKPOINT_DIR`、`LOG_DIR`、`LOG_FILE` 覆盖保存位置。
