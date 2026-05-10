# Mini ChartQA · Batch size 配置原理与陷阱

> 这份文档解释 verl/EasyR1 训练栈里 batch size 相关参数的**完整层级**，**为什么有那些除尽约束**，以及 v3 e13/e14 在 8 卡上踩到的 `actor global batch size per device must be divisible by the micro batch size` 究竟是怎么发生的。
>
> 阅读本文之前可以先看 [`acp-commands/3.md`](../acp-commands/3.md) 中任何一条启动命令——`GLOBAL_BATCH_SIZE` / `MICRO_BATCH_SIZE_UPDATE` / `ROLLOUT_BATCH_SIZE` / `ROLLOUT_N` / `N_GPUS` / `TENSOR_PARALLEL_SIZE` 这一组参数就是本文要拆解的对象。

---

## 1. 7 个相关参数的层级关系

按从"采样语义"到"显存语义"的顺序，参数共 7 个：

```
                                    [data 层 · 采样语义]
   data.rollout_batch_size       ── 一次 train step 取多少个 unique prompt
   worker.rollout.n              ── 每个 prompt 在 vLLM 里采样多少条 completion
   data.val_batch_size           ── val 阶段一次取多少个 unique prompt
   worker.rollout.tensor_parallel_size (TP)  ── vLLM rollout 的 tensor 并行度

                                    [actor 层 · 训练语义]
   worker.actor.global_batch_size            ── 用户配置的 mini-batch 大小
   worker.actor.micro_batch_size_per_device_for_update  ── 一次 forward+backward 的 GPU-local 大小
   trainer.n_gpus_per_node (N_GPUS)          ── 总卡数
```

verl 内部还会派生一个不暴露给用户的中间量：

```
   worker.actor.global_batch_size_per_device ── 自动算，不可手动设
                                                = global_batch_size / DP_size
                                                  (考虑 rollout.n 与 ulysses 后的真实值)
```

---

## 2. 三层 batch 是怎么对应的（rollout → mini-batch → micro-batch）

### Layer 1 · Rollout phase

vLLM 一次推理处理：

```
total_samples_in_rollout = rollout_batch_size × n
```

举例 v3 8-card 训练（commit `dd164f9` 后的 acp-commands/3.md §实验 10）：

| 参数 | 值 |
|---|---|
| `rollout_batch_size` | 32 |
| `n` | 5 |
| **采样总数 / step** | **160** |

这 160 个生成结果（每个 prompt 5 条）是接下来 actor 训练步的"原料"。

### Layer 2 · Actor mini-batch（PPO 一次梯度更新的逻辑批）

verl 内部在 `fsdp_workers.py:128-129` 做一次**关键的乘法**：

```python
if self.config.rollout.n > 1:
    config.global_batch_size *= self.config.rollout.n
```

所以你在 `train.sh` 里设的 `GLOBAL_BATCH_SIZE=16` 实际进入 trainer 时是 `16 × 5 = 80`。这个 80 才是 PPO 一个 mini-batch 真正的样本数。**这个静默乘法是踩坑的第一个根源**——大多数人按"我设了 16 那 actor 就吃 16"的直觉看代码，结果离 verl 的内部计算差一个 `n` 倍。

### Layer 3 · Micro-batch（GPU 一次 forward 实际能跑的）

显存上只能装得下 `micro_batch_size_per_device_for_update` 个样本一次 forward + backward。所以 verl 把 mini-batch 切成更小的 micro-batch，做梯度累积：

```
gradient_accumulation_steps = global_batch_size_per_device / micro_batch_size_per_device_for_update
```

在 `dp_actor.py:234-237` 的实现：

```python
gradient_accumulation = (
    self.config.global_batch_size_per_device //
    self.config.micro_batch_size_per_device_for_update
)
micro_batches = mini_batch.split(
    self.config.micro_batch_size_per_device_for_update
)
```

每个 micro-batch 跑一次 forward+backward，loss 除以 `gradient_accumulation` 累加梯度，最后一个 micro-batch 完成后才 optimizer step。这是标准的 PPO + 梯度累积。

---

## 3. 关键派生量：`global_batch_size_per_device`

verl 在 `fsdp_workers.py:132-134` 自动计算：

```python
config.global_batch_size_per_device = (
    config.global_batch_size // self.device_mesh.size()
    * config.ulysses_sequence_parallel_size
)
```

参数解读：

| 项 | 在 v3 8-card 设置下的值 |
|---|---|
| `config.global_batch_size`（已乘 n=5 后） | `16 × 5 = 80` |
| `self.device_mesh.size()` | 等于 actor FSDP 的 DP 维度。**对 actor 而言 = N_GPUS = 8**（actor 不分 TP，TP 只在 vLLM rollout 用） |
| `config.ulysses_sequence_parallel_size` | 默认 `1` |
| ⇒ `global_batch_size_per_device` | `80 // 8 × 1 = 10` |

然后 `dp_actor.py:226` 用这个值做 `mini_batches = data.split(global_batch_size_per_device)` —— **每张卡每次拿 10 个样本作为它的 mini-batch**。

---

## 4. 关键约束：`global_batch_size_per_device % micro_batch_size_per_device_for_update == 0`

`fsdp_workers.py:138`：

```python
if config.global_batch_size_per_device % config.micro_batch_size_per_device_for_update != 0:
    raise ValueError(f"{role} global batch size per device must be divisible by the micro batch size.")
```

**为什么必须整除？**

梯度累积要求：每张卡上的 mini-batch 必须能被 micro-batch 完整切分，否则最后一个 micro-batch 大小不一致，loss 归一化系数失效（每个 micro 的 loss 都除以 `gradient_accumulation`，但最后一个实际样本数不足，会让 effective gradient 偏小）。

理论上可以做一个"残余 micro-batch"特殊处理（比如 PyTorch Lightning 那样），但 verl 选择了"硬约束 + 一次性失败"，让用户配置错的时候立刻知道。

---

## 5. 4 卡 → 8 卡的陷阱（e13 / e14 的本质）

### v2 历史配置（4 卡，可工作）

`train.sh` 默认值：`GLOBAL_BATCH_SIZE=8`、`MICRO_BATCH_SIZE_UPDATE=2`、`ROLLOUT_N=5`。
v2 的 `acp-commands/2.md` 用 `N_GPUS=4`：

```
global_batch_size                        = 8 × 5     = 40
device_mesh.size() (= N_GPUS, FSDP all)  = 4
global_batch_size_per_device             = 40 / 4    = 10
gradient_accumulation                    = 10 / 2    = 5         ✓ 整除
```

正常工作。

### v3 训练块（8 卡，可工作）

我在 `acp-commands/3.md` §实验 10–12 把 `GLOBAL_BATCH_SIZE` 显式抬到了 16（commit `dd164f9` 的 8 卡放大）：

```
global_batch_size                        = 16 × 5    = 80
device_mesh.size()                       = 8
global_batch_size_per_device             = 80 / 8    = 10
gradient_accumulation                    = 10 / 2    = 5         ✓ 整除
```

也正常。

### v3 eval 块（8 卡，**爆炸**）

但 `acp-commands/3.md` §实验 13 / §实验 14 这两个 eval 块**没有**显式设 `GLOBAL_BATCH_SIZE`，默认吃 train.sh 的 `8`：

```
global_batch_size                        = 8 × 5     = 40
device_mesh.size()                       = 8
global_batch_size_per_device             = 40 / 8    = 5
gradient_accumulation                    = 5 / 2     = 2.5       ✗ 不整除
```

**`5 % 2 != 0` → ValueError**，trainer init 直接退出。

---

## 6. 为什么 `VAL_ONLY=true` 还要管 actor batch？

直觉上 eval 不做训练，actor 的 batch 配置应该不重要。但 verl 的 init 流程里 actor / critic 的 config 检查（`fsdp_workers.py:_validate_config`）**先于** `val_only` 的分支判断。这个检查在所有 worker 启动时都会跑，无论后面是不是真的会 update。

为什么这样设计？因为：
1. `val_only=true` 时 actor 仍然要做 forward 来算 `old_log_probs`（GRPO 需要它来计算 advantage），所以 micro_batch 仍要切
2. 如果 init 时不检查，就要等到第一次 backward 时才报错——浪费几分钟模型加载时间

所以 verl 把 batch divisibility 提到 init 阶段做"前置检查"。代价是 eval 块也得保持 batch 配置自洽。

---

## 7. 为什么 e13 看起来 status=0、e14 报 status=1？

两个 run 都死于同一处 `fsdp_workers.py:139` 的 ValueError，但 bash trap 抓到的退出码不同：

- **e14**: ValueError 在 actor `__init__` 里被抛出，Ray 把它转换成 `ActorDiedError` 并写到 stderr，python 进程以非零退出码终止 → bash 看到 `$?=1` → 日志记 `status 1`
- **e13**: 同样的 ValueError 但**抛出时机略早**——在 Ray actor 还没注册到 dashboard 之前就死了，stderr 没经过 Ray 的统一收集。python 进程退出时碰巧返回 0（可能是 Ray 的 cleanup 路径有 try/except），bash 看到 `$?=0` → 日志记 `status 0`

这是 Ray 的"早期失败 vs 中期失败"的退出码不一致问题——不是 trainer 自己的 bug。**只看 status 不够，必须看日志末尾是否真的有 `Step N` 的 val 块**才能判断 eval 是否成功。

我们的 `train.sh` 的 trap：
```bash
trap finish EXIT
finish() { status=$?; ... }
```
忠实反映 `$?`，但 `$?` 自身不可靠时也跟着不可靠。这是一类"upstream 报错路径不统一"的 corner case，trainer 文档应该指引"以日志内容为准而非 exit code"。

---

## 8. 配置时的心智模型（每次都从这步走）

写一个新的 launch 块时按这个顺序：

```
[1] 选 N_GPUS、TP、ROLLOUT_N        ← 集群与算法决定
[2] 选 ROLLOUT_BATCH_SIZE           ← 每步采样多少 prompt（影响 wall-clock）
[3] 选 GLOBAL_BATCH_SIZE            ← 每个 PPO mini-batch 多少 unique prompt
[4] 算 global_batch_size_per_device:
       = GLOBAL_BATCH_SIZE × ROLLOUT_N / N_GPUS
[5] 选 MICRO_BATCH_SIZE_UPDATE      ← 单卡显存能装多大
[6] 检查整除：
       global_batch_size_per_device % MICRO_BATCH_SIZE_UPDATE == 0
   不整除 → 调 GLOBAL_BATCH_SIZE 或 MICRO_BATCH_SIZE_UPDATE
```

简化的整除条件（消去 `_per_device` 派生量）：

```
GLOBAL_BATCH_SIZE × ROLLOUT_N
─────────────────────────────  必须是  MICRO_BATCH_SIZE_UPDATE 的整数倍
        N_GPUS
```

进一步合并：

```
GLOBAL_BATCH_SIZE × ROLLOUT_N
─────────────────────────────────────────  ∈ ℕ＋
   N_GPUS × MICRO_BATCH_SIZE_UPDATE
```

mini ChartQA 项目里 `MICRO_BATCH_SIZE_UPDATE=2`、`ROLLOUT_N=5` 是 fixed convention，所以约束简化为：

```
GLOBAL_BATCH_SIZE × 5  必须是  N_GPUS × 2 = 2·N_GPUS  的倍数

⇒  GLOBAL_BATCH_SIZE 必须是  (2/5) × N_GPUS 的倍数（取整后再乘 5 看能否被 2N 整除）
⇒  实用形式：GLOBAL_BATCH_SIZE 必须能让 GLOBAL_BATCH_SIZE × 5 % (N_GPUS × 2) == 0
```

| N_GPUS | 可选的 GLOBAL_BATCH_SIZE |
|---|---|
| 4 | 8, 16, 24, 32, ... （任何能让 5G % 8 == 0 的，G 倍数最小 8） |
| 8 | 16, 32, 48, 64, ... （任何能让 5G % 16 == 0 的，G 倍数最小 16） |

这就是为什么 v2 4 卡用 8 没事、v3 8 卡用 8 必爆——**N_GPUS 翻倍但 GLOBAL_BATCH_SIZE 没跟着翻倍**。

---

## 9. e13 / e14 修复（已在 commit `586da51` 落地）

`acp-commands/3.md` §实验 13 / §实验 14 的 eval 块各加一行：

```bash
GLOBAL_BATCH_SIZE=16 MICRO_BATCH_SIZE_UPDATE=2 MICRO_BATCH_SIZE_EXPERIENCE=8 \
ROLLOUT_BATCH_SIZE=32 ROLLOUT_N=5 VAL_BATCH_SIZE=256 \
```

数学：

```
global_batch_size         = 16 × 5      = 80
global_batch_size_per_dev = 80 / 8      = 10
gradient_accumulation     = 10 / 2      = 5                    ✓ 整除
```

修复后 trainer init 不再 reject。

---

## 10. 同类陷阱：未来可能再踩的几个

1. **`MICRO_BATCH_SIZE_EXPERIENCE` 也有除尽约束**（`fsdp_workers.py` 同一函数 `_validate_config` 后面）。当前默认 8 在 4/8 卡上都 ok，但如果哪天单卡显存吃紧降到 4 或 1，要重新算
2. **改 `ROLLOUT_N`** 会同时影响 rollout 总采样数和 actor mini-batch 大小（line 129 的乘法）。新值要重做整除检查
3. **`ulysses_sequence_parallel_size > 1`** 时（长序列优化）`global_batch_size_per_device` 会乘 ulysses 倍数，等效"放大"约束。我们目前不用 ulysses，但有 `worker.actor.ulysses_sequence_parallel_size` 这个字段
4. **加 critic（GAE）** 时同样要把 critic 的 global/micro batch 也按整除检查一遍（critic 走的是另一个 `_validate_config` 实例）

---

## 11. 参考代码位置

| 文件 | 行 | 内容 |
|---|---|---|
| `verl/workers/fsdp_workers.py` | 125–145 | `_validate_config`：rollout.n 乘法 + per_device 派生 + 整除检查 |
| `verl/workers/actor/dp_actor.py` | 226–237 | mini-batch / micro-batch 切分 + 梯度累积 |
| `verl/workers/critic/dp_critic.py` | 180–189 | critic 同样的 mini/micro 切分 |
| `verl/workers/actor/config.py` | 95 | `global_batch_size_per_device: int = field(default=-1, init=False)` 不能用户设 |
| `verl/workers/rollout/config.py` | 35 | `tensor_parallel_size: int = 2` |
| `train.sh` | 71–75 | 用户层 `GLOBAL_BATCH_SIZE / MICRO_BATCH_SIZE_UPDATE / ROLLOUT_BATCH_SIZE / ROLLOUT_N` 默认值 |
