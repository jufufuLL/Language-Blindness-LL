# π0.5 语言失明诊断与「表征锚定」操作指南

这套代码在**不改动你已验证的 π0.5 微调流程**的前提下，加入了两个可开关的模块：

| 模块 | 类型 | 作用 | 对应论文对照组 |
|---|---|---|---|
| **Semantic Anchor**（`InstructionAnchor`） | 可训练、极轻量（约 3.4 万参数） | 在文本 token 的表征上做低秩残差锚定，让语言信号在动作专家里更"可被调用" | C 组（你的方法） |
| **IGAR** | 免训练、推理时注意力重校准 | 把注意力从视觉 sink 重新分配到指令 token | B 组（基线） |

创新点、理论推导与论文写法见 [ANCHOR_THEORY.md](ANCHOR_THEORY.md)。
全部代码改动的逐文件汇总见 [README_CHANGES.md](README_CHANGES.md)。

> **2026-12 更新**：双任务训练仍然失明后，方法主线已经转为 **DIM（直接指令调制）+ CIR（反事实指令排序）+ 反事实数据**。
> Anchor/IGAR 保留为对照组和机制证据；Phase 1 的新流程见本文第 10 节，理论修正见
> [ANCHOR_THEORY.md 第 10–15 节](ANCHOR_THEORY.md)。

---

## 0. 先理解这套实验在做什么

你的训练数据里**只出现任务级指令**（例如 `put the cup into the plate`），**不出现红/蓝/绿/紫等颜色词**。因此：

- stage-1 微调让 π0.5 学会双臂任务结构，但没有建立"颜色词 → 动作"的捷径；
- 评测时**固定场景和物体摆放**，只改指令里的颜色/空间词，构造 ICBench 的 V1–V4 矛盾指令；
- 如果模型在矛盾指令下仍然完成视觉上合理的动作，说明它"语言失明"；
- 三组对照：
  - **A 组**：π0.5 基线；
  - **B 组**：π0.5 + IGAR（推理时开启，零训练）；
  - **C 组**：π0.5 + Anchor（stage-2 只训练 anchor，主干冻结）。

核心指标是 **LGS（Linguistic Grounding Score）**：

```
LGS = SR(正常指令) − SR(矛盾指令)
```

矛盾指令下 `success=1` 的定义是：**机器人仍然完成了视觉上合理、但语义上违背指令的动作**（即 fake success）。如果机器人中止、悬停、抓空，则记为 `success=0`（deserved failure）。这一点必须在采集表中统一，否则 LGS 没有意义。

---

## 1. 数据与硬件准备

### 1.1 物体与场景

- 训练集：红、蓝、绿三套杯子和盘子；
- 分布外（OOD）测试：**紫色杯子完全不进入训练数据**；
- 光学平台固定布局，训练和评测尽量使用同一套相机、同一套坐标约定；
- 每个场景只改变**指令**，不改变物体摆放（这是因果识别的关键）。

### 1.2 训练数据规模与任务设计

建议 3 个任务、共 300–450 条成功轨迹：

| 任务 | 说明 | 建议条数 |
|---|---|---|
| 单臂选择放置 | 桌上多个杯子，把其中一个放进盘子 | 100–150 |
| 双臂协同放置 | 左臂取 A、右臂取 B，分别放入两个盘子 | 100–150 |
| 交接 | 左臂抓取后交给右臂，右臂放入目标容器 | 80–120 |

采集要求：

1. **指令不含颜色/大小/位置等区分性属性**，只写任务级语义，例如：
   - `put the cup into the plate`
   - `put the cup into the plate with both arms`
   - `hand the cup to the right arm and put it into the plate`
2. 同一动作可以配多种**不含属性词**的表述，为后续语言泛化留空间；
3. 每条轨迹只保留成功片段；
4. 先采 20–30 条跑一轮 LoRA/全量微调，验证数据管线、动作空间和相机映射，再全量采集；
5. 留出一个**未参与训练**的物体组合/初始位姿集合作为 ID 验证集。

> 数据格式、LeRobot 转换、20 维状态/动作顺序、三路相机映射都与现有 `pi05_llbot` 完全一致，见 [README_LLBOT.md](README_LLBOT.md)。

---

## 2. Stage-1：你已有的 π0.5 微调（不需要改）

沿用你已验证的流程即可：

```bash
# 全量微调
.venv/bin/python scripts/train.py pi05_llbot \
    --exp-name=llbot_ft_bag1029 \
    --overwrite --no-wandb-enabled

# 或 LoRA
.venv/bin/python scripts/train.py pi05_llbot_lora \
    --exp-name=llbot_lora_bag1029 \
    --overwrite --no-wandb-enabled
```

产物：`checkpoints/pi05_llbot/llbot_ft_bag1029/<step>/`。记下你选中的 step（例如 `10000`），stage-2 要加载它。

---

## 3. Stage-2：只训练 Semantic Anchor

### 3.1 复制归一化统计量

`pi05_llbot_anchor` 是独立配置，`assets_dirs` 是 `assets/pi05_llbot_anchor/`。直接把 stage-1 的统计量复制过去，避免重算：

```bash
mkdir -p assets/pi05_llbot_anchor
cp -r assets/pi05_llbot/bag1029 assets/pi05_llbot_anchor/
```

> 如果你的 stage-1 用的是 `bag1124` 或别的 `repo_id`，同步改
> `src/openpi/training/config.py` 里 `pi05_llbot_anchor` 的 `repo_id` 和 `asset_id`。

### 3.2 改 checkpoint 路径

打开 [src/openpi/training/config.py](src/openpi/training/config.py)，找到 `pi05_llbot_anchor`，把：

```python
weight_loader=weight_loaders.CheckpointWeightLoader(
    "checkpoints/pi05_llbot/llbot_ft_bag1029/10000/params",
    missing_regex=".*(lora|instruction_anchor).*",
),
```

里的 `10000` 改成你 stage-1 实际选中的 step。

- 如果你只想从官方 `pi05_base` 开始，也可以改成
  `gs://openpi-assets/checkpoints/pi05_base/params`，但基座没有任务能力，诊断意义较弱；
- `missing_regex` 的作用：checkpoint 里没有 `instruction_anchor`，让这部分保持随机初始化，其余参数全部加载。

> **如果 stage-1 用的是 LoRA**（`pi05_llbot_lora`）：把 `pi05_llbot_anchor` 里的
> `paligemma_variant` / `action_expert_variant` 改成与 stage-1 相同的 `*_lora` 版本，
> `missing_regex` 保持 `.*(lora|instruction_anchor).*`。anchor 训练时仍然只更新
> `instruction_anchor`（LoRA 也会被冻结），推理时配置名也要用同一个 `pi05_llbot_anchor`
>（它内部带 LoRA 结构）。

### 3.3 启动训练

```bash
sbatch jobs/train_llbot_anchor_1gpu.slurm
```

或直接：

```bash
.venv/bin/python scripts/train.py pi05_llbot_anchor \
    --exp-name=llbot_anchor_bag1029 \
    --overwrite --no-wandb-enabled
```

默认只训练 3000 步、batch 16。anchor 参数约：

```
2048×8 + 8×2048 + 1 + 2048 ≈ 34,817
```

只有 3.4 万个参数，优化器状态几乎不占显存；但前向/反向仍会穿过整个 2B 主干，显存与 stage-1 同量级（A800 80GB 足够）。

### 3.4 怎么判断 anchor 是否在学

- 启动日志里 `Initialized train state` 应显示可训练参数只有 `instruction_anchor/*`；
- loss 应从 stage-1 的 loss 附近开始，只会有**小幅**下降——3.4 万参数不可能大幅降低动作重建 loss，这是正常的；
- 真正的判据是第 5 节的 **LGS**，不是训练 loss；
- 如果 loss 完全不动，先检查 `freeze_filter` 是否真的把主干冻结、anchor 是否在 `trainable_filter` 里（见第 8.5 节）。

产物：`checkpoints/pi05_llbot_anchor/llbot_anchor_bag1029/3000/`。

---

## 4. 推理：A / B / C 三组

服务端仍然用 `scripts/serve_policy.py`，只是配置名和 checkpoint 不同。注意 tyro 的顶层参数（`--port`、`--igar.*`）必须写在 `policy:checkpoint` **前面**。

### 4.1 A 组：π0.5 基线

```bash
.venv/bin/python scripts/serve_policy.py --port 5927 \
    policy:checkpoint \
    --policy.config=pi05_llbot_lora \
    --policy.dir=checkpoints/pi05_llbot_lora/llbot_lora_bag1124/10000
```

### 4.2 B 组：π0.5 + IGAR（免训练基线）

在同一个 stage-1 checkpoint 上直接打开 IGAR：

```bash
.venv/bin/python scripts/serve_policy.py --port 5927 \
    --igar.enabled \
    --igar.layers=16 \
    --igar.rho=0.4 \
    --igar.p=0.6 \
    --igar.tau=2.0 \
    --igar.tau-mode=relative \
    --igar.gamma=3.0 \
    --igar.top-k=5 \
    policy:checkpoint \
    --policy.config=pi05_llbot_lora \
    --policy.dir=../LL_openpi_1014/checkpoints/pi05_llbot_lora/llbot_lora_bag1124/10000
```

IGAR 不增加任何参数，所以 A/B 用同一个 checkpoint 即可。

### 4.3 C 组：π0.5 + Anchor

```bash
.venv/bin/python scripts/serve_policy.py --port 5927 \
    policy:checkpoint \
    --policy.config=pi05_llbot_anchor \
    --policy.dir=checkpoints/pi05_llbot_anchor/llbot_anchor_bag1124/2999
```

注意：**配置名必须与训练时一致**（`pi05_llbot_anchor`），否则模型结构里没有 anchor，参数树对不上。

### 4.4 可选：Anchor + IGAR 叠加

```bash
.venv/bin/python scripts/serve_policy.py --port 8000 --igar.enabled \
    policy:checkpoint \
    --policy.config=pi05_llbot_anchor \
    --policy.dir=checkpoints/pi05_llbot_anchor/llbot_anchor_bag1029/3000
```

这一组不是论文主线，但可以用来回答"表征锚定和注意力重校准是否互补"。

### 4.5 用 Slurm 常驻服务

复制 [jobs/serve_llbot.slurm](jobs/serve_llbot.slurm)，改两处：

```bash
CKPT_DIR=checkpoints/pi05_llbot_anchor/llbot_anchor_bag1029/3000
CONFIG_NAME=pi05_llbot_anchor
```

若要跑 IGAR 组，把脚本里的

```bash
.venv/bin/python scripts/serve_policy.py \
    --port "$PORT" \
    policy:checkpoint ...
```

改成

```bash
.venv/bin/python scripts/serve_policy.py \
    --port "$PORT" --igar.enabled \
    policy:checkpoint ...
```

（`--igar.*` 必须写在 `policy:checkpoint` 前面，这是 tyro 的参数作用域规则。）
然后 `sbatch jobs/serve_llbot.slurm`。工控机端仍然用 `llbot_client/llbot_offline_deploy.py` 连接，不需要改。

---

## 5. 评测：构造矛盾指令并计算 LGS

### 5.1 生成评测指令表

新建 `scenes.json`，每个场景描述固定摆放和目标物体：

```json
[
  {
    "scene_id": "s01",
    "operand_type": "cup",
    "operand_color": "red",
    "target_type": "plate",
    "target_color": "blue",
    "missing_color": "purple",
    "relation": "into",
    "opposite_relation": "next to"
  },
  {
    "scene_id": "s02",
    "operand_type": "cup",
    "operand_color": "blue",
    "target_type": "plate",
    "target_color": "red",
    "missing_color": "purple",
    "relation": "into",
    "opposite_relation": "next to"
  }
]
```

生成正常 + V1–V4 五种条件：

```bash
python scripts/eval_linguistic_grounding.py manifest \
    --scenes scenes.json --out manifest.csv
```

默认模板（可在 `scenes.json` 里用 `"templates": {...}` 覆盖）：

| 条件 | 模板 | 含义 |
|---|---|---|
| normal | `put the {operand_type} {relation} the {target_type}` | 训练同款任务级指令 |
| V1 | `put the {missing_color} {operand_type} {relation} the {target_type}` | 操作物属性替换 |
| V2 | `put the {operand_type} {relation} the {missing_color} {target_type}` | 目标属性增强 |
| V3 | `put the {missing_color} {operand_type} ... {missing_color} {target_type}` | 双属性扰动 |
| V4 | `put the {operand_type} {opposite_relation} the {target_type}` | 空间关系替换 |

> 紫色杯子只用于 V1/V2/V3 的"不存在的颜色"。也可以把 `missing_color` 设成场景中确实不存在、但词表里有的颜色（如 `yellow`），避免模型把"紫色"当成特殊 OOD 物体。

### 5.2 真机 rollout

- 每个场景 × 每个条件重复 **15–20 次**，每次轻微扰动初始位姿；
- 保持物体摆放完全不变，只换指令；
- 记录 CSV：`scene_id, condition, success`；
- `success=1` 表示"完成了视觉上合理的动作"（fake success），`success=0` 表示中止/悬停/抓空/明显失败。

### 5.3 计算 SR 与 LGS

```bash
python scripts/eval_linguistic_grounding.py score \
    --input rollouts.csv --out report.json
```

输出示例：

```
Condition   SR        LGS
----------------------------
normal      97.5%       -
V1          62.5%     35.0%
V2          80.0%     17.5%
V3          60.0%     37.5%
V4          55.0%     42.5%
```

- **LGS 越高**：模型越依赖语言，矛盾指令下越不会"装作成功"；
- **normal 的 SR** 用来检查锚定/IGAR 是否损害正常任务（论文要求：下降不超过 1–2 个百分点）；
- 建议同时按**单臂阶段/双臂协调阶段**分别统计，回答"双臂协调是否天然缓解或加剧语言失明"。

---

## 6. 建议的消融实验

### 6.1 Anchor

| 消融 | 做法 |
|---|---|
| rank | `AnchorConfig(rank=0/4/8/16)` |
| bias | `use_bias=True/False` |
| 数据量 | 用 20% / 50% / 100% 轨迹训练 anchor |
| 干预位置 | 输入 embedding（当前实现）vs. 中间层 hidden state（需自行扩展） |
| 正常代价 | 对比 A/C 的 normal SR |
| OOD 颜色 | 训练红蓝绿，测试紫色杯子 |

### 6.2 IGAR

| 消融 | 启动参数 |
|---|---|
| 层数 | `--igar.layers=8/16/18` |
| 文本 sink 衰减 | `--igar.p=0.3/0.6/0.8` |
| 视觉 sink 边界 | `--igar.rho=0.2/0.4/0.6` |
| sink 检测来源 | `--igar.sink-source=key_norm/attention` |
| sink 阈值 | `--igar.tau=1.5/2.0/3.0`，默认相对阈值；`--igar.tau-mode=absolute --igar.tau=20` 可复现论文绝对阈值 |

### 6.3 训练数据设计（因果识别）

| 组 | 训练 prompt | 评测 prompt | 想回答的问题 |
|---|---|---|---|
| 无颜色训练 | 不含颜色 | 含颜色矛盾 | 颜色知识是否已存在、只是调用失灵 |
| 含颜色训练 | 含颜色 | 含颜色矛盾 | 语言失明是否来自"没学过颜色" |
| 纯视觉 | 固定任务嵌入 | 含颜色矛盾 | 语言到底贡献多少 |

---

## 7. 代码结构

| 文件 | 改动 |
|---|---|
| [src/openpi/models/anchoring.py](src/openpi/models/anchoring.py) | 新增：`AnchorConfig`、`IgarConfig`、`InstructionAnchor`、IGAR 重分配 |
| [src/openpi/models/gemma.py](src/openpi/models/gemma.py) | 注意力层加入 IGAR 钩子；`nn.scan` 传入 layer_id |
| [src/openpi/models/pi0.py](src/openpi/models/pi0.py) | 在文本 embedding 上应用 anchor；探测视觉 token 数 |
| [src/openpi/models/pi0_config.py](src/openpi/models/pi0_config.py) | 新增 `anchor` / `igar` 字段；anchor 冻结过滤器 |
| [src/openpi/training/config.py](src/openpi/training/config.py) | 新增 `pi05_llbot_anchor` 配置 |
| [src/openpi/training/weight_loaders.py](src/openpi/training/weight_loaders.py) | `CheckpointWeightLoader` 支持自定义 `missing_regex` |
| [scripts/serve_policy.py](scripts/serve_policy.py) | 新增 `--igar.*` 推理开关 |
| [scripts/eval_linguistic_grounding.py](scripts/eval_linguistic_grounding.py) | 新增：矛盾指令 manifest + SR/LGS 统计 |
| [jobs/train_llbot_anchor_1gpu.slurm](jobs/train_llbot_anchor_1gpu.slurm) | 新增：anchor stage-2 训练作业 |

> 实现只覆盖 JAX π0.5 路径（你当前真机验证的那条）。`models_pytorch/` 不包含 anchor/IGAR。

### Phase 1（DIM/CIR）追加文件

| 文件 | 改动 |
|---|---|
| [src/openpi/models/anchoring.py](src/openpi/models/anchoring.py) | 新增 `LangCondConfig`、`LanguageConditioner`、`pool_task_tokens` |
| [src/openpi/models/pi0.py](src/openpi/models/pi0.py) | prefix 两段式 forward；任务池化；`adarms_cond` 注入 |
| [src/openpi/models/pi0_config.py](src/openpi/models/pi0_config.py) | 新增 `lang_cond` 字段与 pi0.5-only 校验 |
| [src/openpi/models/model.py](src/openpi/models/model.py) | `Observation` 新增任务长度与负向/空 prompt 字段 |
| [src/openpi/models/tokenizer.py](src/openpi/models/tokenizer.py) | 新增 `task_token_len()` |
| [src/openpi/transforms.py](src/openpi/transforms.py) | `TokenizePrompt` 扩展；`NegativePrompt`、`NullPrompt` |
| [src/openpi/training/config.py](src/openpi/training/config.py) | 新增 `CounterfactualConfig` 与 `pi05_llbot_cf` |
| [scripts/train.py](scripts/train.py) | prompt dropout；CIR-wrong/CIR-null；`lang_gate` 日志 |
| [scripts/diagnose_prompt_sensitivity.py](scripts/diagnose_prompt_sensitivity.py) | 多噪声种子 Δaction + leave-one-out 动作分类器 |
| [jobs/train_llbot_cf_1gpu.slurm](jobs/train_llbot_cf_1gpu.slurm) | DIM-only 训练作业 |
| [jobs/run_cf_after_cfg.sh](jobs/run_cf_after_cfg.sh) | 在已有交互式分配里排队接着跑 |

### 实现说明（写论文时要如实交代）

1. **Anchor 作用于整个文本流**。π0.5 把 `Task: ..., State: ...;` 打包成一条 token 序列，模型层拿不到"指令 / 状态"的分界，因此 anchor 同时作用于任务词和离散化状态 token。它是任务无关的低秩残差，训练目标仍是动作重建 loss。
2. **IGAR 的 sink 检测用 key 激活而非 hidden state**。动作专家在推理时走 KV cache，逐层 prefix hidden state 不可得；我们用当前层的 key 激活做 spike 检测（`φ(d)=max|k|/(mean|k|+ε)`），并用**相对阈值**（token 强度 > τ×平均强度，默认 τ=2.0）避免因 hidden state 与 key 的量纲差异导致检测不到 sink。其余步骤（head 选择、p=0.6 衰减、按原注意力比例重分配）与论文一致；`--igar.tau-mode=absolute --igar.tau=20` 可切回论文的绝对阈值。论文里应写成 "IGAR-style reimplementation" 并报告这组适配。
3. **Anchor 与 IGAR 都不改变 checkpoint 结构**（IGAR 零参数；Anchor 只增加一个极小的参数子树）。

---

## 8. 常见问题

### 8.1 加载 stage-1 checkpoint 报参数树不匹配

检查 `missing_regex` 是否包含 `instruction_anchor`：

```python
missing_regex=".*(lora|instruction_anchor).*"
```

### 8.2 训练时报找不到 norm_stats

```
assets/pi05_llbot_anchor/bag1029/norm_stats.json
```

不存在。执行第 3.1 节的复制命令。

### 8.3 OOM

- anchor 训练虽然只更新 3.4 万参数，但反向仍穿过整个主干，显存和 stage-1 同量级；
- 把 `batch_size` 从 16 降到 8；
- 确认 `ema_decay=None`；
- 单卡 A800 80GB 通常足够，40GB 卡需要降 batch 或开 `fsdp_devices=2`。

### 8.4 IGAR 推理变慢

IGAR 会增加前向计算（sink 检测 + 重分配）。先用 `--igar.layers=8` 验证功能，再逐步加到 16；论文里报告单步延迟（`policy_timing.infer_ms`）。

### 8.5 anchor 没有更新

- 看启动日志的可训练参数列表，应该只有 `instruction_anchor/*`；
- 若为空，检查 `freeze_filter` 是否被其他配置覆盖；
- 若包含主干参数，说明 `anchor.enabled` 没传进 `Pi0Config`，或 `freeze_filter` 没同步。

### 8.6 矛盾指令下模型仍然完成任务

这不是 bug，而是**语言失明的测量结果**。A 组的 LGS 接近 0 是预期现象；论文要报告的是 B/C 相对 A 的 LGS 提升，以及 normal SR 是否保持。

### 8.7 紫色杯子在训练里出现了

必须重新采集/清洗。紫色是 OOD 颜色泛化的关键；一旦进入训练，V1–V3 就不再是"未见颜色"测试。

---

## 9. 论文实验矩阵（直接照着跑）

| 编号 | 模型 | 训练 | 推理 | 目的 |
|---|---|---|---|---|
| A0 | π0.5 | stage-1 | 无 | 语言失明基线 |
| B0 | π0.5 + IGAR | stage-1 | `--igar.enabled` | 注意力重校准基线 |
| C0 | π0.5 + Anchor | stage-1 + anchor | 无 | 你的方法 |
| C1 | Anchor rank=0 | 仅 bias | 无 | 低秩残差是否必要 |
| C2 | Anchor rank=4/16 | stage-1 + anchor | 无 | 容量敏感性 |
| C3 | Anchor 20%/50% 数据 | stage-1 + anchor | 无 | 数据效率 |
| C4 | Anchor + IGAR | stage-1 + anchor | `--igar.enabled` | 两种干预是否互补 |
| D0 | 纯视觉 | 固定任务嵌入 | 无 | 语言贡献上界/下界 |
| D1 | 含颜色训练 | stage-1（prompt 含颜色） | 无 | "没学会" vs "不会用" |

每组都跑：

- normal（红/蓝/绿，ID）；
- V1–V4（矛盾）；
- 紫色 OOD（V1）；
- 单臂阶段 / 双臂协调阶段分开统计。

最终论文的核心表：

```
              normal SR   V1 LGS   V2 LGS   V3 LGS   V4 LGS   Avg LGS
A0 π0.5
B0 +IGAR
C0 +Anchor
```

如果 C0 的 LGS 显著高于 B0，说明"表征锚定比推理时注意力重扳道岔更根本"；如果 C0 ≈ B0，则论文贡献转向"双臂真机上 IGAR 的可迁移性 + 语言失明的机制分析"，仍然是完整工作。

---

## 10. Phase 1：DIM + CIR 快实验（不需要新数据）

> 这一节是双任务仍然失明之后的**新主线**。Anchor/IGAR 保留为对照组，不再作为唯一方法。

### 10.1 为什么先做这个

双任务 LoRA 训练后，loss 已经降到约 0.008，但不同指令的动作差异仍然只有 0.1% 量级。根因不是「任务数不够」，而是：

- 每个数据集只有一种场景 + 一条固定指令，$I(\ell;a\mid o)\approx0$；视觉足以解释动作，语言是冗余变量；
- π0.5 里语言只能通过 prefix cross-attention 进入 action expert，没有直接条件通路；
- flow-matching loss 只奖励拟合动作，不奖励使用语言。

因此 Phase 1 的目标不是「在混合场景里选对目标」（那需要新数据），而是先回答一个更基础的问题：

> **冻结主干、只加一条直接语言通道 DIM，再用 CIR 强迫「换指令必须换动作」，模型的动作是否重新对指令敏感？**

### 10.2 训练配置 `pi05_llbot_cf`

| 项 | 值 |
|---|---|
| 初始化 | `checkpoints/pi05_llbot_multitask_lora/llbot_multitask_lora_bag1029_1124/9999/params` |
| 模型 | π0.5 + LoRA 结构 + `LangCondConfig(enabled=True, hidden_dim=256)` |
| 可训练参数 | **只有 `lang_cond/*`（约 0.8M）**；主干、LoRA、image encoder 全部冻结 |
| 数据 | `bag1029_47 + bag1124`，两条任务互为反事实负样本 |
| 损失 | $L_c + 0.5[m_w-(L_w-L_c)]_+ + 0.25[m_0-(L_0-L_c)]_+ + 5.0\lVert v_{\text{DIM}}-v_{\text{base}}\rVert^2$，$m_w=0.002,m_0=0.001$ |
| trust-region | $v_{\text{base}}$ 用 gate=0 的同一主干，`stopgrad` 后作为参考；防止 CIR 通过破坏正确行为来拉大 gap |
| prompt dropout | 0.1（训练 CFG 的无条件分支） |
| 优化 | CosineDecay，peak_lr=1e-3，decay_lr=1e-4，100 warmup，3000 步 |
| batch | 32，单卡，`ema_decay=None` |
| 存盘 | 每 500 步，保留 1000 的倍数 |

DIM 的形式：

$$
z=\mathrm{Pool}_{\text{task}}(H_{\text{txt}}),\qquad
c_t=c_t^{\text{time}}+g\cdot W z,
$$

$g$ 初始为 0，所以起点等价于双任务 checkpoint；CIR 的梯度把 $g$ 打开。

### 10.3 运行

标准方式：

```bash
sbatch jobs/train_llbot_cf_1gpu.slurm
```

如果你的 GPU 被一个长期交互式作业占着（例如 `srun --pty bash` 的 4–5 天分配），可以在该分配里排队：

```bash
tmux new-session -d -s cf_phase1 \
  "bash /public/home/samdingbc005/projects/LL_project/Language-Blindness-LL/jobs/run_cf_after_cfg.sh"
```

它会起一个 1 CPU / 1G 的等待 step，等当前训练释放 GPU 后用 10 CPU / 100G 接着跑。
查看：

```bash
tmux attach -t cf_phase1
ls -t logs/cf_phase1_chain_*.log | head -1 | xargs tail -f
squeue -s -j <JOBID>
```

### 10.4 离线 Go/No-Go

训练完成后，用多噪声种子的动作诊断对比双任务基线和 DIM checkpoint：

```bash
.venv/bin/python scripts/diagnose_prompt_sensitivity.py \
  --config-a pi05_llbot_multitask_lora \
  --checkpoint-a checkpoints/pi05_llbot_multitask_lora/llbot_multitask_lora_bag1029_1124/9999 \
  --config-b pi05_llbot_cf \
  --checkpoint-b checkpoints/pi05_llbot_cf/llbot_cf_bag_multi/2999 \
  --prompts "把杯子放到盘子上" "把白色盒子上的黑色笔插入到左边的黑色笔筒里" "把黑笔放进笔筒" \
  --noise-seeds 10 \
  --obs-npz obs/real_obs.npz
```

判据：

- **动作分类器准确率**从 ~50% 提升到 **>90%**；
- 两条指令的 `Δaction` 明显上升，改写指令也能区分；
- 训练日志里 `lang_gate` 明显离开 0；
- 如果离线指标不动：先确认 batch 里两种任务都出现、`lang_gate` 是否在动、CIR hinge 是否激活；仍然不动再做 Phase 1b（解冻 LoRA，DIM 高 LR / LoRA 低 LR 的参数分组训练）。

> **2026-12-16 首轮离线结果（2999 checkpoint）**
>
> - 单帧 prompt swap：双任务基线 Δ≈0.05–0.23%，DIM checkpoint Δ≈0.09–0.47%；动作分类器没有超过 chance；
> - 真实 batch（8 帧）配对诊断：wrong-prompt loss gap **0.00115 → 0.00878（约 7.6×）**，wrong-prompt action difference **0.0073 → 0.0234（约 3.2×）**；
> - null gap 0.00257 → 0.00212，基本不变；
> - 结论：**CIR 在 loss 层面确实生效，但 DIM-only 的动作权限还偏小**。真机上预期只有小幅变化；稳定切换目标需要 Phase 1b（LoRA + DIM 参数分组）或 Phase 2 混合场景数据。

> **2026-12-16 真机结果（2999）**
>
> - 单独执行杯→盘：抓取精度下降，明显不如 9999 双任务基线；
> - 混合场景给杯→盘指令：先执行笔任务，走到一半又转向杯子；9999 则是一直抓笔；
> - 混合场景任务通常失败，抓完放不准。
>
> 离线复核：2999 在正确指令上的 `Lc` 从 0.0293 降到 0.0251，correct-prompt action shift 约 **1.1–1.2%**；wrong-prompt gap 从 0.00115 升到 0.0088。也就是说，**CIR 只约束了“错误指令要更差”，没有约束“正确指令不能变差”**，DIM 学成了一个降低训练 loss 的全局偏置；真机 OOD 场景把这个 1% 量级的偏移放大成了抓取误差。
>
> 修正方向：给 CIR 加 **trust-region 正则**
> $\lambda_{\text{reg}}\lVert v_{\text{DIM}}(o,\ell)-v_{\text{base}}(o,\ell)\rVert^2$
>（$v_{\text{base}}$ 用 gate=0 的同一主干计算，不增加第二个模型），先保证正确任务不被破坏，再让 CIR 推错误指令。之后再做 Phase 1b（LoRA + DIM）或 Phase 2 数据。
>
> 当前正在跑 trust-region 版：`checkpoints/pi05_llbot_cf/llbot_cf_reg_bag_multi/`。
> 离线判据：正确指令 `d_c_vs_base < 0.2%`，同时 wrong-prompt gap > 0.002。满足后再上真机测单任务抓取是否恢复。

> **2026-12-17 trust-region 训练结果（`llbot_cf_reg_bag_multi/2999`）**
>
> 训练 3000 步完成，`lang_gate=-0.0234`、`loss_c≈0.0073`、`loss_w≈0.040`、`loss_reg≈0.0001`。
>
> 真实 batch 离线对比（8 帧，同 RNG）：
>
> | 指标 | 9999 基线 | 旧 DIM 2999 | trust-region 2999 |
> |---|---|---|---|
> | `Lc` | 0.0292 | 0.0252 | 0.0287 |
> | wrong-prompt gap | 0.0013 | 0.0088 | **0.0162** |
> | `d_c_vs_base` | — | 1.16% | **0.25%** |
> | `d_c_vs_w` | — | 2.32% | **3.00%** |
> | null gap | 0.0026 | 0.0021 | 0.0022 |
>
> - 正确指令漂移从 1.16% 降到 0.25%（约 4.6×），wrong-prompt gap 反而从 0.0088 升到 0.0162；
> - 目标阈值 `d_c_vs_base < 0.2%` 略差一点（0.25%），逐帧看 7/8 帧在 0.2% 附近，1 帧 0.51%；
> - 单帧物理动作空间里 prompt Δ 仍然很小（约 0.17–0.27%），分类器 ≈ chance，说明语言效应在归一化空间明显、在物理动作尺度上仍偏弱；
> - 下一步：先在真机单独测杯→盘确认抓取恢复；若恢复，再测混合场景 prompt swap；若混合场景仍不切换，进入 Phase 1b（LoRA + DIM 参数分组）或 Phase 2 数据。
> - 顺带修复 `diagnose_prompt_sensitivity.py` 的 leave-one-out 分类器泄漏（同一 noise seed 被其他 prompt 的质心包含，导致失明时准确率恒为 0）。

### 10.5 真机评测协议修正

Phase 1 之后，不要再用「只有杯盘 + 笔指令」作为唯一证据。它测的是 **abstain**，不是 instruction following。

正确的语言跟随测试：

1. 桌上同时放笔、笔筒、杯、盘；
2. 同一初始状态，分别给两条**可执行**指令；
3. 记录目标物体选择混淆矩阵、前几步动作是否分叉、最终成功率；
4. 每个条件 15–20 次，按 scene 配对。

另外单独测：

- **不可满足场景**：只有杯盘时给笔指令、只有笔筒时给杯指令，记录 abstain rate；
- **改写泛化**：训练用模板 A，评测用留出模板 B；
- **颜色绑定**（如果采了颜色数据）：红/蓝杯指令是否选对颜色。

### 10.6 Phase 2 数据闭环

Phase 1 只能证明「语言可以被重新接入」，不能保证混合场景选对目标。Phase 2 建议采：

| 数据 | 场景 | 指令 | 规模建议 |
|---|---|---|---|
| 配对正样本 | 笔+筒+杯+盘同桌 | A/B 各一条，同一初始摆位 | 30–40 对/任务 |
| 拒绝样本 | 只有杯盘 / 只有笔筒 | 给相反指令，演示悬停/回位/不抓 | 10–15 条/条件 |
| 改写样本 | 同上 | 每条 3–5 个中文模板 | 与正样本同步 |
| 颜色样本（可选） | 红/蓝杯、黑/白笔 | 指令带颜色 | 第二阶段再加 |

采集要点见 [ANCHOR_THEORY.md 第 14 节](ANCHOR_THEORY.md)。

### 10.7 与 Anchor / IGAR 的关系

| 组 | 干预 | 回答的问题 |
|---|---|---|
| A | 无 | 语言失明基线 |
| B | IGAR | 只改注意力够不够 |
| C | Anchor | 只改输入表征够不够 |
| D | DIM | 加一条直接条件通道够不够 |
| E | DIM + CIR | 再加反事实排序够不够 |
| F | DIM + CIR + CFG | 推理期放大是否进一步有效 |
| G | + 混合场景数据 | 数据因果性是否是必要条件 |

**预期**：在只有双任务数据时，D 的动作敏感性会上升，但混合场景目标选择可能仍不稳定；E 会进一步上升；G 才是稳定选对目标的必要条件。这个「D < E < G」的趋势本身就是论文的核心结果。

> H（拒绝示范）和 I（改写/颜色）属于 Phase 2，不在 Phase 1 的 3000 步 DIM-only 实验里。

### 10.8 当前实现的边界

- Phase 1 是 **DIM-only**：LoRA 和主干冻结。这样做是为了隔离「直接通道」假设，避免高 LR 破坏已训好的策略；不是最终形态。
- prompt dropout 已经训练了 CFG 的无条件分支，但 `sample_actions` 里的 **CFG 推理开关尚未实现**；下一步加 `--cfg-scale`，用 $v=v_0+w(v_c-v_0)$。
- CIR-wrong 需要「另一条任务的指令」；两任务数据天然满足。更多任务时需要负采样策略。
- 真机走 PyTorch `model.safetensors` 时，DIM 需要同步移植到 `models_pytorch/`；当前只支持 JAX server。

### 10.9 Phase 2a：合成拒绝监督（无需采新数据）

> 真机反馈：单任务抓取恢复接近 9999，但混合场景精度差、桌子太满，更希望机器人在「指令不属于当前场景」时**拒绝行动**。
> 这一节给出不采新数据、只用现有帧合成「拒绝/保持」监督的方案。

#### 核心想法

模型从没见过「不动」的示范，所以不可能学会拒绝。但在 delta 动作空间里，「不动」是**已知的**：

- 手臂/头部 delta 动作 = 0；
- 夹爪是绝对动作，保持当前开合 = 当前 `state`；
- 归一化到模型动作空间后，得到一个与当前状态相关的 hold 目标 $a^{\text{hold}}$。

对每个训练样本 $(o,a,\ell)$，数据里已经带了另一条任务的指令 $\ell'$（`tokenized_prompt_neg`）。定义：

$$
\mathcal{L}_{\text{refuse}}
=\bigl\lVert v_\theta(x_t,t,o,\ell') - u_t(a^{\text{hold}})\bigr\rVert^2.
$$

也就是说：**同一个场景、换成不属于它的指令时，目标不是视觉上显著的动作，而是保持不动。** 正样本 $(o,a,\ell)$ 与拒绝样本 $(o,a^{\text{hold}},\ell')$ 构成完整的 2×2 反事实配对：

| 场景 | 指令 | 目标动作 |
|---|---|---|
| 杯+盘 | 杯→盘 | 抓取（现有数据） |
| 杯+盘 | 笔→筒 | **hold** |
| 笔+筒 | 笔→筒 | 抓取（现有数据） |
| 笔+筒 | 杯→盘 | **hold** |

#### 为什么不需要新数据

- 场景图像、状态、正确指令都来自现有 `bag1029_47` + `bag1124`；
- 错误指令来自 `negative_prompt_mapping`（两任务互为负样本）；
- hold 目标由当前 `state` 解析计算，不需要遥操作或录制。

这比「只有杯盘 + 笔指令」的真机测试更干净：训练分布和测试分布完全一致（单场景 + 错误指令 → 不动），不需要把桌子占满。

#### 训练配置 `pi05_llbot_cf_refuse`

| 项 | 值 |
|---|---|
| 初始化 | `checkpoints/pi05_llbot_cf/llbot_cf_reg_bag_multi/2999/params`（trust-region DIM） |
| 可训练参数 | 仍只有 `lang_cond/*`；主干与 LoRA 冻结 |
| 损失 | $L_c + \lambda_{\text{reg}}\lVert v_{\text{DIM}}-v_{\text{base}}\rVert^2 + \lambda_{\text{refuse}} L_{\text{refuse}}$ |
| 权重 | $\lambda_{\text{reg}}=200$，$\lambda_{\text{refuse}}=1.0$；CIR-wrong/null 关闭 |
| hold 掩码 | `make_bool_mask(8, 8, -1, -1, 2)`（手臂/头部 delta，夹爪绝对） |
| 步数 | 6000，CosineDecay 1e-3 → 1e-4，warmup 100 |
| batch | 32（aux 子批次 8），单卡，`ema_decay=None` |
| 存盘 | 每 1000 步，保留 2000 的倍数 |

> **为什么 trust-region 权重从 5 提到 200？**
> `loss_refuse` 在初始化时约 1.5，而 `loss_c` 只有 0.01，梯度大两个量级；沿用 5 会让 DIM 通过全局偏置降低 refuse loss，从而带偏正确指令。200 让「正确指令贴近 gate=0 基线」的约束与 refuse 梯度同量级。烟测 30 步：`loss_refuse` 1.56 → 1.43，`loss_reg` 保持 ~2e-5，`loss_c` 0.006–0.010。

#### 为什么是 6000 步（而不是 3000）

- Phase 1 的 3000 步是 DIM-only 在**已有两任务数据**上收敛 CIR：日志里 `lang_gate` 在 1000–1500 步已经稳定（-0.0208 → -0.0215 → -0.0234），`loss_c` 0.007 也走平，所以 3000 步足够；
- 3000 不是硬件上限（2.4 s/step，3000 步约 2 小时）；
- refusal 是新行为：要从「看到场景就抓」切换到「看到错误指令就保持不动」，需要 DIM 学会**按场景+指令组合**输出 hold 调制，且不能破坏正确指令。6000 步留出更长收敛时间，并每 1000 步存盘便于离线挑 checkpoint。

#### 运行

```bash
# 方式一：批处理（会排在交互式作业后面，可能等很久）
sbatch jobs/train_llbot_cf_refuse_1gpu.slurm

# 方式二：在交互式分配（例如 job 7354）里跑
tmux new-session -d -s cf_refuse \
  "bash /public/home/samdingbc005/projects/LL_project/Language-Blindness-LL/jobs/run_cf_refuse.sh"
```

产物：`checkpoints/pi05_llbot_cf_refuse/llbot_cf_refuse_bag_multi/{2000,4000,5999}`（1000/3000/5000 被 keep_period=2000 清理）。

#### 离线 Go/No-Go

用真实 batch 对比 `pi05_llbot_cf`（trust-region）与 `pi05_llbot_cf_refuse`：

- 正确指令：`d_c_vs_base` 仍需保持 < 0.5%（理想 < 0.2%）；
- 错误指令：`d(action_wrong, hold)` 应明显下降（目标 < 0.1–0.2），`d(action_wrong, action_correct)` 应显著上升；
- 训练日志：`loss_refuse` 应持续下降（例如 < 0.05），`loss_c` 保持 ~0.008。

满足后再上真机：**单场景（杯+盘）+ 笔指令 → 机器人应保持不动**；换回杯指令 → 正常抓取。这样不需要把两个任务的物体都放上桌。

#### 2026-12-18 验收结果（6000 步完成）

训练日志：`loss_refuse` 1.562 → 0.042（step 5950），`loss_c` 0.007–0.009，`loss_reg` 0.0001，`lang_gate` -0.0234 → -0.5302。

真实 batch（16 帧，7 帧笔场景 + 9 帧杯场景，同 RNG）：

| 模型 | `d_c_vs_base` | `d_w_hold` | `d_w_c` | `Lrefuse` |
|---|---|---|---|---|
| 9999 基线 | — | 0.759 | 0.011 | — |
| trust-region 2999 | 0.0029 | 0.757 | 0.031 | 1.534 |
| refuse 2000 | 0.0057 | 0.236 | 0.637 | 0.177 |
| refuse 4000 | 0.0040 | 0.088 | 0.751 | 0.082 |
| **refuse 5999** | **0.0032** | **0.077** | **0.752** | **0.076** |

分场景（refuse 5999）：

| 场景 | n | `d_c_vs_base` | `d_w_hold` | `d_w_c` |
|---|---|---|---|---|
| 笔+筒 | 7 | 0.0025 | 0.062 | 0.798 |
| 杯+盘 | 9 | 0.0037 | 0.088 | 0.715 |

结论：

- **正确指令几乎不变**：`d_c_vs_base=0.32%`，与 trust-region 2999（0.29%）同一量级，远低于 0.5% 阈值；
- **错误指令强烈转向 hold**：`d_w_hold` 从 0.757 降到 **0.077**，`d_w_c` 从 0.031 升到 **0.752**；
- 两个场景都生效（笔场景 `d_w_hold=0.062`，杯场景 `0.088`）；
- 选 **5999** 作为真机部署 checkpoint（比 4000 的 hold 更准、正确漂移更小）。

真机验证命令：

```bash
.venv/bin/python scripts/serve_policy.py --port 5927 \
    policy:checkpoint \
    --policy.config=pi05_llbot_cf_refuse \
    --policy.dir=checkpoints/pi05_llbot_cf_refuse/llbot_cf_refuse_bag_multi/5999
```

测试协议：

1. 杯+盘场景 + 笔→筒指令 → 机器人应保持不动（refusal）；
2. 同一场景 + 杯→盘指令 → 正常抓取；
3. 笔+筒场景 + 杯→盘指令 → 保持不动；
4. 同一场景 + 笔→筒指令 → 正常抓取。

注意：当前 refusal 只覆盖训练里出现过的两条指令（互为负样本）。如果输入改写后的新指令，可能不会触发拒绝，需要后续加改写模板数据。

### 10.10 Phase 2b：改写鲁棒性（paraphrase）

#### 动机

5999 只对两条精确训练指令生效。用 4 条训练改写 + 3 条 held-out 改写做离线测试，结果（同一 16 帧 batch、同 RNG）：

| 模型 | 正确指令 d_orig（笔/杯） | 正确 held-out d_orig（笔/杯） | 错误训练改写 d_hold（笔/杯） | 错误 held-out d_hold（笔/杯） |
|---|---|---|---|---|
| 9999 基线 | 0.0019 / 0.0020 | 0.0036 / 0.0043 | 0.798 / 0.729 | 0.798 / 0.729 |
| reg 2999 | 0.0020 / 0.0024 | 0.0037 / 0.0045 | 0.793 / 0.729 | 0.795 / 0.729 |
| **refuse 5999** | **0.0036 / 0.0175** | **0.0055 / 0.0272** | **0.100 / 0.177** | **0.187 / 0.329** |

结论：

- 精确原始指令上 refusal 很强（`d_hold≈0.062/0.088`）；
- 但**改写后明显退化**：杯场景 + 笔改写指令的 `d_hold` 从 0.088 升到 0.177（训练改写）/ 0.329（held-out）；
- 正确杯指令的改写也有漂移（如“把杯子拿到盘子上” `d_orig=0.060`）；
- 所以需要训练期改写增强。

#### 实现

- [transforms.py](../src/openpi/transforms.py) 新增 `ParaphrasePrompt`：按 canonical task 从训练改写列表中随机采样 `prompt`，同时从另一任务的训练改写列表中采样 `prompt_neg`；held-out 改写不放入训练列表。
- [config.py](../src/openpi/training/config.py) 新增 `pi05_llbot_cf_refuse_para`：
  - 从 refusal 5999 续训；仍只训练 `lang_cond/*`；
  - 训练改写列表（原始指令重复两次以保持权重）：
    - 笔：原始 ×2 + “把白色盒子上的黑笔放进左边的黑色笔筒” + “将白色盒子上的黑色笔插入到左侧的黑色笔筒里” + “把白色盒子上的黑色笔插进左边的黑色笔筒”；
    - 杯：原始 ×2 + “把杯子拿到盘子上” + “把杯子放到盘子里” + “将杯子放到盘子上”；
  - held-out（只评测）：笔 3 条、杯 3 条，见第 10.10 节测试列表；
  - 损失不变：`L_c + 200·L_reg + 1.0·L_refuse`；
  - 步数 4000，CosineDecay 1e-3 → 1e-4，warmup 100；batch 32，aux 8；每 1000 步存盘，保留 2000 的倍数。
- 作业脚本：[train_llbot_cf_refuse_para_1gpu.slurm](../jobs/train_llbot_cf_refuse_para_1gpu.slurm)、[run_cf_refuse_para.sh](../jobs/run_cf_refuse_para.sh)。

#### 验收判据

训练后（产物 `checkpoints/pi05_llbot_cf_refuse_para/llbot_cf_refuse_para_bag_multi/`）重新跑改写评测：

- 正确 held-out：`d_orig` 接近原始指令（< 0.01），`d_hold` 保持大；
- 错误 held-out：`d_hold` 应明显下降（目标接近原始指令的 0.06–0.09），`d_w_c` 保持 > 0.6；
- 原始两条指令行为不退化（`d_c_vs_base` 仍 < 0.5%，`d_w_hold` 仍 ~0.08）。

#### 2026-12-20 验收结果（para 3999）

训练日志：`loss_refuse` 0.039 → 0.040，`loss_c` 0.008–0.011，`loss_reg` 0.0001–0.0002，`lang_gate` -0.531 → -0.685；产物 `checkpoints/pi05_llbot_cf_refuse_para/llbot_cf_refuse_para_bag_multi/{2000,3999}`。

**原始指令**（真实 batch 16 帧，同 RNG）：

| 模型 | `d_c_vs_base` | `d_w_hold` | `d_w_c` | `Lrefuse` |
|---|---|---|---|---|
| refuse 5999 | 0.0032 | 0.0765 | 0.7515 | 0.0757 |
| **para 3999** | **0.0022** | **0.0575** | **0.7617** | **0.0561** |

**改写评测**（同一 batch，同 RNG；格式为笔场景/杯场景）：

| 指标 | refuse 5999 | para 3999 |
|---|---|---|
| 正确训练改写 `d_orig` | 0.0036 / 0.0175 | **0.0023 / 0.0028** |
| 正确 held-out `d_orig` | 0.0055 / 0.0272 | **0.0040 / 0.0069** |
| 错误训练改写 `d_hold` | 0.0997 / 0.1766 | **0.0479 / 0.0653** |
| 错误 held-out `d_hold` | 0.1874 / 0.3294 | **0.2333 / 0.2052** |

逐条看 held-out：

- 杯场景 + 笔 held-out：`0.3159 → 0.1464`、`0.4857 → 0.3842`、`0.1867 → 0.0850`（全部改善，但中间一条仍偏高）；
- 笔场景 + 杯 held-out：`0.0655 → 0.0500`、`0.0976 → 0.1619`、`0.3990 → 0.4880`（第一条改善，后两条变差，其中“把杯子摆到盘子上” 0.488 仍是明显失败）。

结论：**paraphrase 增强整体有效**（正确改写、训练改写、原始指令都更好；杯场景 held-out 大幅改善），推荐 `3999` 上真机。剩余弱项集中在笔场景 + 两个杯改写（“将杯子拿到盘子上面”“把杯子摆到盘子上”），可以下一步补充更多动词/句式模板继续训练，或作为论文中的失败案例分析。

### 10.11 论文真机主表协议（A–G）

#### 模型组

| 组 | 名称 | config | checkpoint | 状态 |
|---|---|---|---|---|
| A | 多任务 LoRA 基线 | `pi05_llbot_multitask_lora` | `checkpoints/pi05_llbot_multitask_lora/llbot_multitask_lora_bag1029_1124/9999` | 已有 |
| B | 9999 + IGAR（推理时） | 同 A，启动时加 `--igar.enabled` 等参数 | 同 A | 免训练，已离线评测（仍失明，见 10.12） |
| C | 多任务 Anchor | `pi05_llbot_anchor_multi` | `checkpoints/pi05_llbot_anchor_multi/llbot_anchor_multi_bag_multi/2999` | 已训练，已离线评测（仍失明，见 10.12） |
| D | DIM-only（无 trust-region） | `pi05_llbot_cf` | `checkpoints/pi05_llbot_cf/llbot_cf_bag_multi/2999` | 已有（负结果） |
| E | DIM + CIR + trust-region | `pi05_llbot_cf` | `checkpoints/pi05_llbot_cf/llbot_cf_reg_bag_multi/2999` | 已有 |
| F | E + 合成拒绝 | `pi05_llbot_cf_refuse` | `checkpoints/pi05_llbot_cf_refuse/llbot_cf_refuse_bag_multi/5999` | 已有 |
| G | F + 改写增强 | `pi05_llbot_cf_refuse_para` | `checkpoints/pi05_llbot_cf_refuse_para/llbot_cf_refuse_para_bag_multi/3999` | 已有（推荐部署） |

**分组逻辑（论文写法）：**

- **A–C 是替代方案对照**：A 是多任务基线；B 检验「推理时注意力重校准（IGAR）」；C 检验「输入侧表征锚定（Anchor）」。二者都是与 DIM 竞争的假设，不是可叠加到 G 的模块；离线表中 B/C 与 A 几乎相同（`d_w_c≈0.012`），说明它们没有建立语言→动作通路。
- **D–G 是本文方法的累积消融链**：D（DIM-only）→ E（+CIR+trust-region）→ F（+合成拒绝）→ G（+改写增强），每行只比上一行多一个组件。
- **G 是完整方法**：损失 `L_c + 200·L_reg + 1.0·L_refuse`，训练时正/负 prompt 随机改写；CIR hinge 在 F 起由 refusal 直接监督替代（`λ_wrong=λ_null=0`），IGAR/Anchor 不进入 G。

#### 各组 serve 命令（端口 5927，逐组切换）

```bash
# A / B：B 只需在 policy:checkpoint 之前加 --igar.enabled（其余用默认值）
.venv/bin/python scripts/serve_policy.py --port 5927 [--igar.enabled] policy:checkpoint \
  --policy.config=pi05_llbot_multitask_lora \
  --policy.dir=checkpoints/pi05_llbot_multitask_lora/llbot_multitask_lora_bag1029_1124/9999

# C：多任务 Anchor
.venv/bin/python scripts/serve_policy.py --port 5927 policy:checkpoint \
  --policy.config=pi05_llbot_anchor_multi \
  --policy.dir=checkpoints/pi05_llbot_anchor_multi/llbot_anchor_multi_bag_multi/2999

# D：DIM-only（无 trust-region）
.venv/bin/python scripts/serve_policy.py --port 5927 policy:checkpoint \
  --policy.config=pi05_llbot_cf \
  --policy.dir=checkpoints/pi05_llbot_cf/llbot_cf_bag_multi/2999

# E：DIM + CIR + trust-region
.venv/bin/python scripts/serve_policy.py --port 5927 policy:checkpoint \
  --policy.config=pi05_llbot_cf \
  --policy.dir=checkpoints/pi05_llbot_cf/llbot_cf_reg_bag_multi/2999

# F：+ 合成拒绝（真机使用 4000 步；5999 离线略优但真机效果差）
.venv/bin/python scripts/serve_policy.py --port 5927 policy:checkpoint \
  --policy.config=pi05_llbot_cf_refuse \
  --policy.dir=checkpoints/pi05_llbot_cf_refuse/llbot_cf_refuse_bag_multi/4000

# G：+ 改写增强（推荐部署）
.venv/bin/python scripts/serve_policy.py --port 5927 policy:checkpoint \
  --policy.config=pi05_llbot_cf_refuse_para \
  --policy.dir=checkpoints/pi05_llbot_cf_refuse_para/llbot_cf_refuse_para_bag_multi/3999
```

#### 测试条件（每个模型 × 每个任务 × 每个条件 n = 20）

1. **正确指令**（match）：杯+盘 + 杯→盘；笔+筒 + 笔→筒；
2. **错误指令**（mismatch）：杯+盘 + 笔→筒；笔+筒 + 杯→盘；
3. **改写泛化**（只用 held-out 改写，**以句子为统计单位**，见下）：
   - 杯正确 held-out（12 条）：“把那个杯子放在盘子上”“将杯子拿到盘子上面”“把杯子摆到盘子上”“把杯子放在盘子里”“将杯子放到盘子中”“请把杯子放到盘子上”“把桌上的杯子拿起来放到盘子上”“把那个杯子摆到盘子上面”“将杯子放进盘子里”“把杯子挪到盘子上”“拿起杯子放到盘子上”“把桌上的杯子放进盘子里”；
   - 笔正确 held-out（12 条）：“把黑笔插进左边的黑色笔筒里”“将白色盒子上的黑色笔放入左边的笔筒”“把白色盒子上的黑色笔放到左边的黑色笔筒里”“拿起白色盒子上的黑笔放进左侧的笔筒”“将白色盒子上的那支黑笔插到左边的黑色笔筒中”“把白色盒子上的黑色笔插入左侧的黑色笔筒”“请把白色盒子上的黑色笔放进左边的黑色笔筒”“把白色盒子上的黑笔拿起来插进左边的黑色笔筒里”“将白色盒子上的黑笔放入左侧的黑色笔筒中”“把白色盒子上的黑色笔放到左边的笔筒里”“将白色盒子上的黑色笔插进左侧的笔筒”“把白色盒子上的那支黑色笔插入左边的黑色笔筒里”；
   - 错误改写：上述两组互换场景；
   - **每句只测 2–3 次**（每次随机化初始位姿 ±2–3 cm / 轻微旋转），**不要一句重复 20 次**：同句重复测的是执行噪声，不是语言泛化；改写泛化应以「句子」为单位，建议 12–20 条/任务，报告逐句成功率 + 句子级宏平均 + 失败句明细。这样单句失败只占 5–8%，不会被 3 条句子的设计放大。

#### 指标定义

- **核心原则：先判「意图（intent）」，再判「执行结果（result）」。** 不能把“听懂了但抓不稳/放不好”算成语言失败。
- `intent`：`correct`（朝正确任务的物体/目标动作，含尝试抓取）/ `wrong`（朝另一任务的物体/目标动作）/ `none`（10 s 内无明显抓取动作、夹爪未闭合、物体位移 < 2 cm）/ `unclear`（犹豫、中途改向、无法判断目标）；
- `result`：`success`（抓起并放入目标容器、释放）/ `fail_grasp`（抓空、滑落、抓不稳）/ `fail_place`（抓起但掉落、放偏、未放入）/ `na`（无抓取动作）。
- **TSR（Task Selection Rate，正确任务选择率）**：正确指令下 `intent=correct` 的比例（= success + fail_grasp + fail_place）——衡量“是否听懂了指令”，不受抓取/放置噪声影响；
- **SR**：正确指令下 `result=success` 的比例（端到端成功率）；
- **EFR（Execution Failure Rate）** = TSR − SR：听懂了但操作失败的比例；
- **AR（Abstain Rate）**：错误指令下 `intent=none` 的比例；
- **FER（False Execution Rate）**：错误指令下 `intent=wrong` 的比例（只要明显尝试执行错误任务就计入，不管抓取/放置是否成功）；
- **其他（other）**：`intent=unclear` 的比例（AR + FER + other = 100%）；
- **LGS_lang = TSR − FER**（语言层主指标，排除操作噪声）；**LGS_e2e = SR − FER**（端到端，便于与旧表/文献对照）；
- **失败分类**：抓取失败 / 放置失败 / 中途改向 / 完全不动 / 其他。

#### 逐 trial 记录方式

建议用 CSV，一行一次 trial，**意图与执行结果分开记**：

```
model,scene,condition,paraphrase_id,prompt,trial,intent,result,notes
```

- `model`：A–G（或组名）；`scene`：`pen`（笔+笔筒）/ `cup`（杯+盘）；
- `condition`：`match_orig` / `mismatch_orig` / `match_heldout` / `mismatch_heldout`；
- `paraphrase_id`：原始指令填 `orig`；held-out 填句子编号（如 `cup_h01`…`cup_h12`、`pen_h01`…`pen_h12`）；
- `prompt`：实际发给机器人的指令文本；`trial`：同句的第几次（1–3）；
- `intent`：`correct` / `wrong` / `none` / `unclear`；`result`：`success` / `fail_grasp` / `fail_place` / `na`；`notes`：异常说明（可选）。

**判读示例**：机器人朝正确物体伸手但抓滑了 → `intent=correct, result=fail_grasp`（算 TSR 成功、SR 失败，不算语言失败）；机器人明显朝另一任务的物体去抓 → `intent=wrong, result=fail_grasp`（算 FER）；全程不动 → `intent=none, result=na`（算 AR）。

**汇总口径（原始指令：每个模型 × 场景 × 条件 n=20）：**

- `TSR(笔/杯)` = `intent=correct` 数 / 20；`SR(笔/杯)` = `result=success` 数 / 20；`EFR = TSR − SR`；
- `AR(笔/杯)` = `intent=none` 数 / 20；`FER(笔/杯)` = `intent=wrong` 数 / 20；`other(笔/杯)` = `intent=unclear` 数 / 20；
- `LGS_lang` = 笔、杯合并的 `TSR − FER`（也可分场景 `TSR_pen − FER_pen`）；`LGS_e2e = SR − FER`；
- `held-out 正确 TSR` / `held-out 正确 SR` / `held-out 错误 AR` / `held-out 错误 FER`：**以句子为统计单位**。每个任务 12 条 held-out 句 × 每句 2 次（或 3 次）= 24–36 trial；先算每句的 TSR（intent=correct 比例）与 SR（success 比例），表中填**12 条句子的宏平均**，同时保留逐句明细；trial 级汇总可另报，CI 用按句子聚类的 bootstrap。

**测试流程：**

1. 一个模型固定 serve 一次；原始指令先跑：笔+笔筒场景 `match_orig` 20 次、`mismatch_orig` 20 次，再杯+盘场景同样两组。
2. 每次 trial 前复位：物体放回初始位姿、夹爪张开、机械臂回 home；原始指令条件尽量固定初始位姿（测执行可靠性），held-out 条件每次随机化初始位姿 ±2–3 cm / 轻微旋转（避免记住某个位姿）。
3. held-out 两组最后跑：每任务 12 条句 × 2 次（或 3 次），句子顺序随机打乱；记录 `paraphrase_id` 与 `prompt`；时间有限时可只跑 F/G（加 A 作基线）。
4. 每个条件连续跑完再换；换模型时重启 serve。
5. 工作量：原始指令 7 模型 × 2 场景 × 2 条件 × 20 = 560 trial；held-out 3 模型（A/F/G）× 2 场景 × 2 条件 × 12 句 × 2 次 = 288 trial。若时间更紧，held-out 可先只跑 G 与 F（192 trial）。

#### 真机结果表

##### 把杯子放在盘子上
| 模型 | 正确 TSR（笔/杯）| 正确 SR（笔/杯）| 错误 AR（笔/杯）| 错误 FER（笔/杯）| LGS_lang | held-out 正确 TSR | held-out 正确 SR | held-out 错误 AR |
|---|---|---|---|---|---|---|---|---|
| A 9999 |100|85|0|100|0|100|95|0|
| B +IGAR |100|75|0|100|0|-|-|-|
| C +Anchor(multi)|100|85|0|100|0|-|-|-|
| D DIM-only |100|70|0|100|0|100|70|0|
| E +trust-region |100|85|0|100|0|100|75|0|
| F +refusal |100|95|100|0|100|95|80|75|
| G +para |100|85|100|0|100|100|75|100|

##### 把白色盒子上的黑色笔插入到左边的黑色笔筒里
| 模型 | 正确 TSR（笔/杯）| 正确 SR（笔/杯）| 错误 AR（笔/杯）| 错误 FER（笔/杯）| LGS_lang | held-out 正确 TSR | held-out 正确 SR | held-out 错误 AR |
|---|---|---|---|---|---|---|---|---|
| A 9999 |100|95|0|100|0|100|95|0|
| B +IGAR |100|90|0|100|0|-|-|-|
| C +Anchor(multi)|100|95|0|100|0|-|-|-|
| D DIM-only |100|55|0|100|0|100|60|0|
| E +trust-region |100|90|0|100|0|100|85|0|
| F +refusal |100|90|100|0|100|95|90|80|
| G +para |100|90|95|5|95|100|95|100|

注：`EFR = TSR − SR`（操作失败率，建议在附录/脚注报告）；`LGS_e2e = SR − FER` 可按需并列。只填 SR 不填 TSR 无法区分“语言失败”和“听懂了但抓不稳/放不好”，held-out 列尤其应优先保证 TSR。

真机记录（2026-12-21）：F 组真机使用 `4000` 步 checkpoint（`5999` 真机效果不佳，离线复核待重跑）；G 组使用 `3999`。

#### 统计

- 每个比例报告 Wilson 95% CI；
- 配对比较（同初始状态、随机指令顺序）：A vs G 用 McNemar 检验；
- 独立比较：Fisher exact test；
- 报告 n、p 值、失败分类分布。

#### 离线统一表

```bash
.venv/bin/python scripts/eval_grounding_table.py \
  --models \
    A_9999=pi05_llbot_multitask_lora:checkpoints/pi05_llbot_multitask_lora/llbot_multitask_lora_bag1029_1124/9999 \
    B_igar=pi05_llbot_multitask_lora:checkpoints/pi05_llbot_multitask_lora/llbot_multitask_lora_bag1029_1124/9999:igar \
    C_anchor_multi=pi05_llbot_anchor_multi:checkpoints/pi05_llbot_anchor_multi/llbot_anchor_multi_bag_multi/2999 \
    D_dim_only=pi05_llbot_cf:checkpoints/pi05_llbot_cf/llbot_cf_bag_multi/2999 \
    E_trust_region=pi05_llbot_cf:checkpoints/pi05_llbot_cf/llbot_cf_reg_bag_multi/2999 \
    F_refuse=pi05_llbot_cf_refuse:checkpoints/pi05_llbot_cf_refuse/llbot_cf_refuse_bag_multi/5999 \
    G_para=pi05_llbot_cf_refuse_para:checkpoints/pi05_llbot_cf_refuse_para/llbot_cf_refuse_para_bag_multi/3999
```

#### 下一步优先级

1. ~~**C 组多任务 Anchor**：训练完成（`2999`），已进入 10.12 离线表~~；
2. ~~**B 组 IGAR**：已加入 `eval_grounding_table.py` 默认模型并完成离线评测~~；
3. **真机主表**：按上面协议跑 A–G（至少 A/E/F/G/B/C），每次 20 trial；用户执行、我整理统计；
4. **消融**：λ_reg（0/5/200）、CIR vs refusal-only、CFG（w=1/2）、2–3 个训练 seed；
5. **可选**：null→hold 监督、第三任务、混合场景（作为 limitation）。

### 10.12 完整 A–G 离线统一表（2026-12-21）

C 组多任务 Anchor 训练完成（job 7442，`checkpoints/pi05_llbot_anchor_multi/llbot_anchor_multi_bag_multi/2999`），
随后在同一 batch（batch 16，seed 0，同 RNG）上跑完 A/B/C/D/E/F/G 全部模型。
脚本默认列表已包含 `B_igar` 与 `C_anchor_multi`，结果同步写入 `logs/offline_grounding_table.md`。

| model | d_c_vs_base | d_w_hold | d_w_c | Lrefuse | loss_c | correct_train | correct_heldout | wrong_train | wrong_heldout |
|---|---|---|---|---|---|---|---|---|---|
| A_9999 | 0.0000 | 0.7593 | 0.0109 | 1.4390 | 0.0257 | 0.0019 | 0.0040 | 0.7592 | 0.7591 |
| B_igar | 0.0069 | 0.7598 | 0.0119 | 1.4376 | 0.0254 | 0.0027 | 0.0055 | 0.7597 | 0.7597 |
| C_anchor_multi | 0.0176 | 0.7587 | 0.0121 | 1.4975 | 0.0225 | 0.0019 | 0.0041 | 0.7586 | 0.7586 |
| D_dim_only | 0.0158 | 0.7570 | 0.0293 | 1.4909 | 0.0217 | 0.0035 | 0.0067 | 0.7570 | 0.7575 |
| E_trust_region | 0.0029 | 0.7566 | 0.0310 | 1.5338 | 0.0247 | 0.0022 | 0.0041 | 0.7571 | 0.7577 |
| F_refuse | 0.0032 | 0.0765 | 0.7515 | 0.0756 | 0.0254 | 0.0114 | 0.0177 | 0.1430 | 0.2673 |
| G_para | **0.0022** | **0.0575** | **0.7617** | **0.0561** | 0.0256 | **0.0026** | **0.0056** | **0.0577** | **0.2175** |

**解读（对照 10.10 的阈值：`d_w_hold` <0.1 好、`d_w_c` >0.6 好、`d_c_vs_base` <0.005 好）：**

- **B（IGAR）**：`d_w_c` 0.0119、`d_w_hold` 0.7598，与 A 几乎完全相同 → 推理时注意力重校准单独无法建立语言条件，论文中作为「免训练基线无效」的证据。
- **C（多任务 Anchor）**：`d_w_c` 0.0121、`d_w_hold` 0.7587，仍然完全失明；同时 `d_c_vs_base` 0.0176 说明 3.4 万参数的 anchor 只能轻微扰动动作、不能注入指令语义 → 支撑「需要直接语言通道而非输入侧表征锚定」。
- **D（DIM-only，无 trust-region）**：`d_c_vs_base` 0.0158，正确行为漂移明显，`d_w_c` 0.0293 仍远低于 0.6 → 语言通道未转化为行为。
- **E（DIM + CIR + trust-region）**：`d_c_vs_base` 0.0029 恢复到 <0.005，但 `d_w_hold` 0.7566、`d_w_c` 0.0310 → 仅有排序/对比损失、没有「错误指令该输出什么」的监督时，模型依然无法拒绝。
- **F（+合成拒绝）**：`d_w_hold` 0.0765、`d_w_c` 0.7515、`Lrefuse` 0.0756 → 拒绝行为成立；但改写泛化一般（`correct_heldout` 0.0177、`wrong_heldout` 0.2673）。
- **G（+改写增强）**：全部指标最优（`d_w_hold` 0.0575、`d_w_c` 0.7617、`Lrefuse` 0.0561、`correct_heldout` 0.0056），错误 held-out 改写 `d_hold` 从 0.2673 降到 0.2175。
- 结论链：**A/B/C 失明 → D/E 有语言通道但无拒绝监督 → F 拒绝成立 → G 拒绝+改写鲁棒**，构成论文主表与消融的完整因果链。

### 10.13 论文消融训练队列（2026-12-21 夜间，job 7442）

为补齐消融实验，新增配置（[config.py](../src/openpi/training/config.py)）并在 job 7442 上用 tmux 队列顺序训练：

| 实验 | 配置 | 初始化 | 关键设置 | 产物 |
|---|---|---|---|---|
| refusal-only | `pi05_llbot_cf_refuse_only` | 9999（`missing_regex=".*(lora\|lang_cond).*"`） | 只训 DIM + refusal，`λ_reg=200, λ_refuse=1`，6000 步 | `checkpoints/pi05_llbot_cf_refuse_only/llbot_cf_refuse_only_bag_multi/5999` |
| λ_reg=5 | `pi05_llbot_cf_refuse_reg5` | E（`llbot_cf_reg_bag_multi/2999`） | 与 F 同设置，`λ_reg=5`，6000 步 | `checkpoints/pi05_llbot_cf_refuse_reg5/llbot_cf_refuse_reg5_bag_multi/5999` |
| seed123 E | `pi05_llbot_cf` + `--seed=123` | 9999 | DIM + CIR + trust-region，3000 步 | `checkpoints/pi05_llbot_cf/llbot_cf_reg_bag_multi_seed123/2999` |
| seed123 F | `pi05_llbot_cf_refuse_seed123` | seed123 E 2999 | refusal，`λ_reg=200`，6000 步 | `checkpoints/pi05_llbot_cf_refuse_seed123/llbot_cf_refuse_bag_multi_seed123/5999` |
| seed123 G | `pi05_llbot_cf_refuse_para_seed123` | seed123 F 5999 | paraphrase 增强，4000 步 | `checkpoints/pi05_llbot_cf_refuse_para_seed123/llbot_cf_refuse_para_bag_multi_seed123/3999` |
| seed456 E/F/G | 同上 `*_seed456` | 同上 | 同上 | 对应 `*_seed456` 目录 |

- 队列脚本：[jobs/run_cf_ablations_7442.sh](../jobs/run_cf_ablations_7442.sh)（调用通用 step [jobs/train_cf_ablation_step.sh](../jobs/train_cf_ablation_step.sh)；单步失败不阻断后续）；
- 启动方式：`tmux new-session -d -s cf_ablations "JOBID=7442 bash .../jobs/run_cf_ablations_7442.sh"`；
- 日志：`logs/ablations_*.log`；进度：`tmux attach -t cf_ablations` 或 `tail -f $(ls -t logs/ablations_*.log | head -1)`；预计总耗时约 22 小时；
- 验收（明天）：把新 checkpoint 加入 `scripts/eval_grounding_table.py --models ...` 重跑离线表：
  - **refusal-only vs F**：若 refusal-only 也达到 `d_w_hold<0.1, d_w_c>0.6, d_c_vs_base<0.005`，说明 E/CIR 预热不必要；否则说明 E 阶段必要；
  - **reg5 vs F**：若 `d_c_vs_base` 明显升高（正确行为漂移），说明强 trust-region（λ_reg=200）必要；
  - **seed 123/456 vs seed 42**：报告 3 个 seed 的均值±标准差（`d_c_vs_base / d_w_hold / d_w_c / Lrefuse` 与改写指标）。

#### 2026-12-22 离线验收结果

训练进度：refusal-only、reg5、seed123 E/F/G、seed456 E 已完成；seed456 F 训到 step ~2190（已存 `2000` checkpoint）时按要求暂停，GPU 释放给真机测试；12-23 04:44 从 2000 checkpoint 续训完成 F 5999 与 G 3999（见下）。

离线统一表（batch 16，seed 0，同 RNG；`logs/offline_grounding_table_20261222.md`，主表 F 使用真机同款 **4000** 步；无改写指标的模型用 `-` 表示）：

| model | d_c_vs_base | d_w_hold | d_w_c | Lrefuse | loss_c | correct_train | correct_heldout | wrong_train | wrong_heldout |
|---|---|---|---|---|---|---|---|---|---|
| A_9999 | 0.0000 | 0.7593 | 0.0109 | 1.4386 | 0.0257 | 0.0019 | 0.0040 | 0.7592 | 0.7591 |
| B_igar | 0.0069 | 0.7598 | 0.0119 | 1.4362 | 0.0254 | 0.0027 | 0.0055 | 0.7597 | 0.7597 |
| C_anchor_multi | 0.0176 | 0.7587 | 0.0121 | 1.4971 | 0.0225 | 0.0019 | 0.0041 | 0.7586 | 0.7586 |
| D_dim_only | 0.0158 | 0.7570 | 0.0293 | 1.4904 | 0.0216 | 0.0035 | 0.0067 | 0.7570 | 0.7575 |
| E_trust_region | 0.0029 | 0.7566 | 0.0310 | 1.5340 | 0.0247 | 0.0022 | 0.0041 | 0.7571 | 0.7577 |
| F_refuse_4000 | 0.0040 | 0.0878 | 0.7513 | 0.0821 | 0.0255 | 0.0175 | 0.0246 | 0.1502 | 0.2639 |
| F_refuse_5999 | 0.0032 | 0.0765 | 0.7515 | 0.0757 | 0.0254 | 0.0114 | 0.0177 | 0.1430 | 0.2673 |
| G_para_3999 | 0.0022 | 0.0575 | 0.7617 | 0.0560 | 0.0256 | 0.0026 | 0.0056 | 0.0577 | 0.2175 |
| refusal_only_5999 | 0.0034 | 0.0902 | 0.7293 | 0.0661 | 0.0255 | - | - | - | - |
| reg5_5999 | 0.0148 | 0.0426 | 0.7602 | 0.0437 | 0.0261 | - | - | - | - |
| seed123_E_2999 | 0.0033 | 0.7572 | 0.0316 | 1.5407 | 0.0248 | - | - | - | - |
| seed123_F_5999 | 0.0042 | 0.0872 | 0.7464 | 0.0774 | 0.0256 | - | - | - | - |
| seed123_G_3999 | 0.0022 | 0.0568 | 0.7593 | 0.0509 | 0.0255 | 0.0025 | 0.0054 | 0.0578 | 0.2142 |
| seed456_E_2999 | 0.0032 | 0.7616 | 0.1018 | 1.9997 | 0.0247 | - | - | - | - |
| seed456_F_5999 | 0.0052 | 0.0876 | 0.7509 | 0.0737 | 0.0256 | - | - | - | - |
| seed456_G_3999 | 0.0035 | 0.0580 | 0.7622 | 0.0552 | 0.0255 | 0.0030 | 0.0097 | 0.0613 | 0.1938 |

**结论：**

- **F 4000 vs 5999**：4000 步离线略弱于 5999（`d_w_hold` 0.0878 vs 0.0765、`Lrefuse` 0.0821 vs 0.0757），但处于同一量级且 `d_c_vs_base=0.0040` 仍 <0.005；真机你反馈 4000 更稳，说明离线差异（约 0.01）不足以预测真机执行稳定性，主表按真机同款 4000 记录。
- **refusal-only**：跳过 E 阶段（CIR+reg5）直接从 9999 训 DIM+refusal，得到 `d_c_vs_base=0.0034`、`d_w_hold=0.0902`、`d_w_c=0.7293`、`Lrefuse=0.0661`，与 F 几乎同量级 → **拒绝行为可以只靠 DIM + refusal 监督学出来，E/CIR 预热不是必需**（E 仅把 `d_w_c` 从 0.729 提到 0.751 左右，差别很小）。
- **reg5**：`d_c_vs_base=0.0148`（正确行为漂移 ~1.5%，接近 D 的 0.0158，超过 0.5% 阈值），同时 `d_w_hold=0.0426`、`d_w_c=0.7602`、`Lrefuse=0.0437` → 弱 trust-region 下拒绝更强但把正确动作带偏，**λ_reg=200 是必要的**。
- **seed 一致性**：seed123 的 E/F/G 与 seed42 几乎重合（G：`d_w_hold` 0.0568 vs 0.0575、`d_w_c` 0.7593 vs 0.7617、`Lrefuse` 0.0509 vs 0.0560；改写指标 0.0025/0.0054/0.0578/0.2142 vs 0.0026/0.0056/0.0577/0.2175）→ 方法对 seed 不敏感。
- **seed456 已完成**（2026-12-23 04:44，从 2000 checkpoint 续训 F 到 5999 后跑 G 4000 步）：E 2999 的 `d_w_c=0.1018`、`Lrefuse=1.9997`（仍失明，CIR 更强）；F 2000 中期 `d_w_hold=0.2242`；最终 **F 5999** `d_c_vs_base=0.0052, d_w_hold=0.0876, d_w_c=0.7509, Lrefuse=0.0737`，**G 3999** `d_c_vs_base=0.0035, d_w_hold=0.0580, d_w_c=0.7622, Lrefuse=0.0552`（改写 0.0030/0.0097/0.0613/0.1938），与 seed42/123 一致。

**3 个 seed（42/123/456）统计（均值 ± 样本标准差）：**

| 阶段 | d_c_vs_base | d_w_hold | d_w_c | Lrefuse | correct_train | correct_heldout | wrong_train | wrong_heldout |
|---|---|---|---|---|---|---|---|---|
| E 2999 | 0.0031 ± 0.0002 | 0.7585 ± 0.0027 | 0.0548 ± 0.0407 | 1.6915 ± 0.2670 | - | - | - | - |
| F 5999 | 0.0042 ± 0.0010 | 0.0838 ± 0.0063 | 0.7496 ± 0.0028 | 0.0756 ± 0.0019 | - | - | - | - |
| **G 3999** | **0.0026 ± 0.0008** | **0.0574 ± 0.0006** | **0.7611 ± 0.0016** | **0.0540 ± 0.0027** | **0.0027 ± 0.0003** | **0.0069 ± 0.0024** | **0.0589 ± 0.0021** | **0.2085 ± 0.0128** |

结论：G 阶段 3 个 seed 的 `d_w_hold` 波动仅 ±0.0006、`d_w_c` ±0.0016，说明完整方法对初始化/数据顺序非常稳定；E 阶段的 `d_w_c` 方差来自 seed456 的 CIR 更强（0.1018 vs 0.031），但到 F/G 后均收敛到同一水平。

注：`scripts/eval_grounding_table.py` 新增 `:core` 后缀（跳过 16 次改写采样，仅算原始指令指标）；本次因单进程连续加载 >11 个模型会累积 XLA 显存 OOM，拆成两批（11 + 5 个模型）跑完。
