# π0.5 语言失明 / 表征锚定：代码改动总览

本文档汇总为「语言失明诊断 + Semantic Anchor + IGAR 基线 + LGS 评测」所做的全部代码改动。
使用方法、数据采集协议和论文实验矩阵见 [README_ANCHOR.md](README_ANCHOR.md)；
理论推导与论文写作骨架见 [ANCHOR_THEORY.md](ANCHOR_THEORY.md)。

> 范围：只覆盖 JAX π0.5 路径（你当前真机验证的那条）。`models_pytorch/` 未改动，
> 也不包含 Anchor / IGAR / DIM。
>
> **2026-12 更新**：双任务实验仍然失明后，新增 Phase 1（DIM + CIR + prompt dropout），
> 见本文第 9 节；理论修正见 [ANCHOR_THEORY.md 第 10–15 节](ANCHOR_THEORY.md)。

---

## 1. 一句话总结

在你已验证的 `pi05_llbot` 微调流程之上，新增了三组可开关模块：

- **Semantic Anchor**：冻结 2B 主干，只训练约 3.4 万参数的文本表征低秩残差；
- **IGAR**：零参数、推理时的注意力重校准基线；
- **DIM + CIR（Phase 1，新主线）**：冻结主干和 LoRA，只训练约 0.8M 参数的直接指令调制通道，并用反事实指令排序损失强迫「换指令必须换动作」；
- 配套一个 **ICBench 式矛盾指令生成 + SR/LGS 统计**脚本，以及 stage-2 / Phase 1 训练配置和 Slurm 作业。

> 双任务实验仍然失明后，方法主线已经转为 DIM + CIR + 反事实数据；Anchor/IGAR 保留为对照组和机制证据。Phase 1 的逐文件改动见第 9 节。

---

## 2. 改动地图

| 文件 | 类型 | 改了什么 | 目的 |
|---|---|---|---|
| `src/openpi/models/anchoring.py` | 新增 | `AnchorConfig`、`IgarConfig`、`InstructionAnchor`、IGAR 重分配 | 方法主体 |
| `src/openpi/models/gemma.py` | 修改 | 注意力层加入 IGAR 钩子；`nn.scan` 传入 layer id | 让 IGAR 能按层干预 action query |
| `src/openpi/models/pi0.py` | 修改 | 在文本 embedding 上应用 anchor；探测视觉 token 数 | 把 anchor 接进 π0.5 前向 |
| `src/openpi/models/pi0_config.py` | 修改 | 新增 `anchor`/`igar` 字段；anchor 冻结过滤器 | 配置与只训 anchor |
| `src/openpi/training/weight_loaders.py` | 修改 | `CheckpointWeightLoader` 支持自定义 `missing_regex` | 从 stage-1 ckpt 加载时保留随机初始化的 anchor |
| `src/openpi/training/config.py` | 修改 | 新增 `pi05_llbot_anchor` 配置 | stage-2 训练入口 |
| `scripts/serve_policy.py` | 修改 | 新增 `--igar.*` 推理开关 | A/B 共用同一 checkpoint |
| `scripts/eval_linguistic_grounding.py` | 新增 | 矛盾指令 manifest + SR/LGS 统计 | 真机评测 |
| `jobs/train_llbot_anchor_1gpu.slurm` | 新增 | stage-2 训练作业 | 集群提交 |
| `README_ANCHOR.md` | 新增 | 完整操作指南 | 使用说明 |
| `docs/ANCHOR_THEORY.md` | 新增 | 理论拆解与论文骨架 | 写作素材 |

---

## 3. 新增文件详解

### 3.1 `src/openpi/models/anchoring.py`

这是方法主体，不依赖 openpi 其他模块（只依赖 `jax` / `flax.nnx`），避免循环导入。

**配置**

- `AnchorConfig`（第 37 行）
  - `enabled`：是否实例化 anchor；
  - `rank`：低秩瓶颈维度，默认 8；`rank=0` 退化为 bias-only；
  - `use_bias`：是否学习共享偏置；
  - `scale_init`：残差缩放初值；
  - `detach_input`：是否阻断流向主干的梯度（消融用）。

- `IgarConfig`（第 62 行）
  - `layers`：干预前多少层，默认 16；
  - `rho`、`alpha`、`p`：head 选择与重分配超参，默认 0.4 / 0.01 / 0.6；
  - `tau`、`tau_mode`、`gamma`、`top_k`：sink 检测阈值；
  - `sink_source`：`key_norm`（默认）或 `attention`。

**`InstructionAnchor`（第 105 行）**

对文本 embedding 做：

```
h' = h + scale · W_u · Swish(W_d · h) + b
```

实现要点：

- `W_u` 用 `jax.nn.initializers.zeros` 零初始化，`b` 初始为零；
- 因此初始化时 `h' == h`，严格不破坏 stage-1 策略；
- 内部把输入 cast 到 float32 计算，再 cast 回原 dtype，保证小参数训练的数值稳定；
- 参数预算：`D×r + r×D + 1 + D`；`D=2048, r=8` 时为 **34,817**；
- `rank=0` 时不创建 `down/up`，只保留 `bias`（和无效的 `scale`），对应 bias-only 消融。

**`_spike_sink_mask`（第 177 行）**

IGAR 第一阶段的 sink 检测：

1. 取 key 激活 `[B,S,K,H]`；
2. 计算每个特征维的 spike ratio `φ(d)=max_s|k|/(mean_s|k|+ε)`；
3. 选 top-k 且 `φ>γ` 的维度；
4. token 强度 = 这些维度上的最大绝对值；
5. `tau_mode="relative"` 时阈值 = `τ×平均强度`（默认 τ=2.0），
   `tau_mode="absolute"` 时阈值 = `τ`（可设 20 复现论文）。

> 为什么默认用相对阈值：我们的实现拿不到逐层 hidden state，只能用 key 激活；
> hidden state 与 key 的量纲不同，论文的绝对阈值 20 在 key 上通常检测不到 sink，
> 会让 IGAR 退化成 no-op。相对阈值对量纲不敏感。

**`igar_recalibrate`（第 220 行）**

IGAR 第二、三阶段：

- 按 `num_image_tokens` 和 `suffix_len` 把 token 分成 visual / text / action；
- 计算每个 head/query 的视觉注意力质量 `vis_mass`、视觉 sink 质量 `vis_sink_mass`；
- `c1: vis_sink_mass <= rho·vis_mass`（或没有视觉 sink）；
- `c2: vis_mass >= alpha`；
- 只对 action query 且 `layer_id < layers` 的 head/query 生效；
- 把 text sink 的注意力乘以 `p`，释放的预算按原始注意力比例分给非 sink 文本 token；
- 无 text sink 或无可用预算时自动跳过。

**`count_anchor_params`（第 160 行）**

文档 / 测试用的参数预算计算函数。

---

### 3.2 `scripts/eval_linguistic_grounding.py`

只依赖标准库，可在工控机或集群直接跑。

- `manifest` 子命令：读取场景 JSON，生成 normal + V1–V4 的指令 CSV；
- `score` 子命令：读取 `scene_id,condition,success` CSV，按场景和全局计算：
  - 每个条件的成功率 SR；
  - `LGS = SR(normal) − SR(contradiction)`；
  - 输出 JSON 报告和终端表格。

默认指令模板：

| 条件 | 模板 |
|---|---|
| normal | `put the {operand_type} {relation} the {target_type}` |
| V1 | `put the {missing_color} {operand_type} ...` |
| V2 | `put the {operand_type} ... the {missing_color} {target_type}` |
| V3 | 同时替换操作物和目标属性 |
| V4 | 把 `{relation}` 换成 `{opposite_relation}` |

场景 JSON 可覆盖 `templates`，适配你的红/蓝/绿杯子 + 紫色 OOD 设置。

---

### 3.3 `jobs/train_llbot_anchor_1gpu.slurm`

基于现有 `train_llbot_lora_1gpu.slurm` 改写：

- 作业名 `pi05_llbot_anchor`；
- 训练配置 `pi05_llbot_anchor`；
- `exp-name=llbot_anchor_bag1029`；
- 单卡、batch 16、3000 步、关闭 EMA。

---

## 4. 修改文件详解

### 4.1 `src/openpi/models/gemma.py`

**`Attention`（第 159 行起）**

- 新增静态字段 `num_image_tokens`、`igar`；
- `__call__` 新增 `layer_id` 参数；
- softmax 之后插入 IGAR 分支（第 238–247 行）：
  - 从 `xs[1]` 推断 suffix 长度；
  - 调用 `anchoring.igar_recalibrate`；
  - 计算在 float32 下进行，再 cast 回原 dtype。

**`Block`（第 303 行起）**

- 新增 `num_image_tokens`、`igar` 字段；
- `__call__` 新增 `layer_id`，透传给 `Attention`。

**`Module`（第 375 行起）**

- 新增 `num_image_tokens`、`igar` 字段；
- `nn.scan` 的 `in_axes` 增加一项 `0`，把 `layer_ids` 作为 scan 输入（第 403–414 行）；
- `__call__` 生成 `jnp.arange(depth)` 并传入 scan（第 446–447 行）。

> `layer_ids` 走 scan 的 layer 轴，不新增参数，不改变 checkpoint 结构。
> 已用 dummy gemma 验证：full forward、KV-cache decode、IGAR 四种阈值组合均正常。

### 4.2 `src/openpi/models/pi0.py`

**`__init__`（第 68–124 行）**

- 提取 `fake_obs` 复用；
- 先初始化图像编码器，再跑一次 probe 得到每个视角的 token 数：
  `num_image_tokens = tokens_per_view × 视角数`（3 视角 × 256 = 768）；
- 把 `num_image_tokens` 和 `config.igar` 传给 `_gemma.Module`；
- 按 `config.anchor.enabled` 创建 `InstructionAnchor`，否则为 `None`。

**`embed_prefix`（第 148–153 行）**

- 在 `PaliGemma.llm(..., method="embed")` 之后、拼接 prefix 之前应用 anchor。

> 因为 π0.5 把 `Task: ..., State: ...;` 打包成一条 token 序列，anchor 作用于整个文本流
>（任务词 + 离散化状态）。这是实现取舍，论文里需如实说明。

### 4.3 `src/openpi/models/pi0_config.py`

- 新增字段（第 38、41 行）：
  - `anchor: AnchorConfig`
  - `igar: IgarConfig`
- `get_freeze_filter`（第 96–102 行）：
  - 若 `anchor.enabled`，返回 `nnx.Not(PathRegex(".*instruction_anchor.*"))`；
  - 即冻结除 anchor 外的全部参数，优先于 LoRA 逻辑。

### 4.4 `src/openpi/training/weight_loaders.py`

- `CheckpointWeightLoader` 新增 `missing_regex` 字段，默认仍是 `.*lora.*`（第 53 行）；
- `load` 使用该字段（第 59 行）。

stage-2 配置传入 `.*(lora|instruction_anchor).*`，从而：

- 主干 / LoRA 权重从 stage-1 checkpoint 加载；
- `instruction_anchor` 保持随机初始化；
- `_load_weights_and_validate` 的 pytree 结构校验仍然通过。

### 4.5 `src/openpi/training/config.py`

新增 `TrainConfig(name="pi05_llbot_anchor")`（第 915–962 行）：

- 模型：`Pi0Config(pi05=True, action_horizon=10, anchor=AnchorConfig(enabled=True, rank=8, use_bias=True))`；
- 数据：复用 `LeRobotLLbotDataConfig(repo_id="bag1029", ...)`；
- `weight_loader`：默认指向 `checkpoints/pi05_llbot/llbot_ft_bag1029/10000/params`，
  使用前必须改成你的 stage-1 step；
- `missing_regex=".*(lora|instruction_anchor).*"`；
- 优化：AdamW，`peak_lr=1e-3`，100 步 warmup，3000 步，batch 16；
- `ema_decay=None`；
- `freeze_filter` 使用同一个 anchor 配置的 `get_freeze_filter()`。

### 4.6 `scripts/serve_policy.py`

- 新增 `IgarArgs`（第 26 行）：`enabled/layers/rho/alpha/p/tau/tau_mode/gamma/top_k/sink_source`；
- `Args` 新增 `igar` 字段（第 82 行），CLI 形式为 `--igar.enabled`、`--igar.tau-mode` 等；
- 新增 `_with_igar`（第 118 行）：
  - 只在 `policy:checkpoint` 分支生效；
  - 用 `dataclasses.replace` 把 `IgarConfig` 注入 `Pi0Config`；
  - IGAR 不增加参数，A/B 可共用同一个 checkpoint；
- `create_policy` 中先应用 IGAR 配置，再创建 policy。

---

## 5. 新增配置项 / CLI 参数

### 5.1 `Pi0Config`

```python
Pi0Config(
    ...,
    anchor=AnchorConfig(
        enabled=True,      # 是否训练/使用 anchor
        rank=8,            # 低秩瓶颈
        use_bias=True,
        scale_init=1.0,
        detach_input=False,
    ),
    igar=IgarConfig(
        enabled=True,      # 推理时是否启用 IGAR
        layers=16,
        rho=0.4,
        alpha=0.01,
        p=0.6,
        tau=2.0,
        tau_mode="relative",
        gamma=3.0,
        top_k=5,
        sink_source="key_norm",
    ),
)
```

### 5.2 `serve_policy.py`

```bash
--igar.enabled
--igar.layers
--igar.rho
--igar.alpha
--igar.p
--igar.tau
--igar.tau-mode          # relative | absolute
--igar.gamma
--igar.top-k
--igar.sink-source       # key_norm | attention
```

> tyro 会把下划线转成连字符，因此是 `--igar.top-k` / `--igar.tau-mode`，
> 并且这些顶层参数必须写在 `policy:checkpoint` 前面。

---

## 6. 兼容性与边界

1. **旧配置完全不受影响**：`anchor.enabled` 和 `igar.enabled` 默认都是 `False`，
   参数树、checkpoint 结构和默认推理行为与改动前一致。
2. **Anchor 会增加一小段参数树** `instruction_anchor/*`：
   - stage-1 旧 checkpoint 没有这些 key，因此 stage-2 需要 `missing_regex`；
   - 用 `pi05_llbot_anchor` 配置名加载 stage-2 checkpoint 时结构一致。
3. **IGAR 零参数**：同一个 checkpoint 可以在 A/B 之间切换。
4. **只支持 JAX π0.5**：`models_pytorch/pi0_pytorch.py` 未接入 anchor/IGAR。
5. **IGAR 是 IGAR-style reimplementation**：
   - sink 检测用 key 激活而不是 hidden state；
   - 默认相对阈值 τ=2.0，避免 key 量纲导致 no-op；
   - 其余 head 选择、p=0.6 衰减、按比例重分配与论文一致。
6. **Anchor 作用于整个文本流**：任务指令 + 离散化状态，模型层拿不到二者分界。
7. **stage-1 若是 LoRA**：anchor 配置要改成相同的 `*_lora` variants，
   `missing_regex` 保持 `.*(lora|instruction_anchor).*`。

---

## 7. 验证记录

在本地 CPU JAX（`jax==0.6.2`、`flax==0.10.7`）上用 dummy gemma 配置做了烟测：

- `Pi0Config.create` + `nnx.eval_shape`：anchor 关闭 / 开启均能初始化；
- anchor-only 冻结过滤器：可训练参数只有
  `instruction_anchor/{bias,down.kernel,up.kernel,scale}`；
- `Pi0.compute_loss` + `Pi0.sample_actions`：anchor + IGAR 同时开启时 loss/actions 有限；
- `gemma.Module`：full forward、KV-cache decode、IGAR 的
  `key_norm/attention × relative/absolute` 四种组合均正常；
- `InstructionAnchor`：rank=0/8 的恒等初始化、梯度有限性；
- `eval_linguistic_grounding.py`：manifest 生成与 SR/LGS 统计；
- `serve_policy.py` 的 tyro 参数命名：`--igar.tau-mode`、`--igar.top-k` 可解析。

**未验证**：A800 上真实 π0.5 权重训练、真机 rollout、IGAR 实际延迟。
这些需要在你的集群和机器人上按 `README_ANCHOR.md` 跑。

---

## 8. 最小使用路径

```bash
# 1) 复制 stage-1 的 norm stats
mkdir -p assets/pi05_llbot_anchor
cp -r assets/pi05_llbot/bag1029 assets/pi05_llbot_anchor/

# 2) 改 config.py 里 pi05_llbot_anchor 的 weight_loader 指向 stage-1 ckpt

# 3) stage-2：只训练 anchor
sbatch jobs/train_llbot_anchor_1gpu.slurm

# 4) C 组：Anchor
.venv/bin/python scripts/serve_policy.py --port 8000 policy:checkpoint \
  --policy.config=pi05_llbot_anchor \
  --policy.dir=checkpoints/pi05_llbot_anchor/llbot_anchor_bag1029/3000

# 5) B 组：IGAR（同一个 stage-1 ckpt）
.venv/bin/python scripts/serve_policy.py --port 8000 --igar.enabled \
  policy:checkpoint --policy.config=pi05_llbot \
  --policy.dir=checkpoints/pi05_llbot/llbot_ft_bag1029/10000

# 6) 生成矛盾指令与统计 LGS
python scripts/eval_linguistic_grounding.py manifest --scenes scenes.json --out manifest.csv
python scripts/eval_linguistic_grounding.py score --input rollouts.csv --out report.json
```

完整步骤、数据采集协议、消融表和论文实验矩阵见 [README_ANCHOR.md](README_ANCHOR.md)。

---

## 9. Phase 1：DIM + CIR + prompt dropout（新增）

> 这一节是双任务仍然失明之后的第二版方法。它不再假设「语言已经在表征里，只是没被调用」，而是直接补三条缺失：数据因果性、架构直接通道、目标函数。

### 9.1 一句话总结

在双任务 LoRA checkpoint 之上，**冻结主干和 LoRA**，只训练约 0.8M 参数的 **DIM（Direct Instruction Modulation）**；同时用 **CIR（Counterfactual Instruction Ranking）** 让「正确指令的动作 loss 必须比错误/空指令低一个 margin」，并用 prompt dropout 训练 CFG 的无条件分支。目标是在**不采新数据**的情况下，先验证语言通路能否被重新接入。

### 9.2 改动地图

| 文件 | 类型 | 改了什么 | 目的 |
|---|---|---|---|
| [src/openpi/models/anchoring.py](../src/openpi/models/anchoring.py) | 修改 | 新增 `LangCondConfig`、`LanguageConditioner`、`pool_task_tokens` | DIM 主体 |
| [src/openpi/models/pi0.py](../src/openpi/models/pi0.py) | 修改 | prefix 两段式 forward；池化任务 token；注入 `adarms_cond`；`sample_actions` 同步 | DIM 接入 π0.5 |
| [src/openpi/models/pi0_config.py](../src/openpi/models/pi0_config.py) | 修改 | 新增 `lang_cond` 字段与 pi0.5-only 校验 | 配置与结构 |
| [src/openpi/models/model.py](../src/openpi/models/model.py) | 修改 | `Observation` 新增 `task_token_len`、`task_token_len_neg`、`task_token_len_null`、`tokenized_prompt_neg/null` 及 mask | 反事实/空 prompt 数据通道 |
| [src/openpi/models/tokenizer.py](../src/openpi/models/tokenizer.py) | 修改 | 新增 `task_token_len()` | 任务词与 state 的分界 |
| [src/openpi/transforms.py](../src/openpi/transforms.py) | 修改 | `TokenizePrompt` 生成任务长度与负向/空 prompt；新增 `NegativePrompt`、`NullPrompt` | 数据变换 |
| [src/openpi/training/config.py](../src/openpi/training/config.py) | 修改 | 新增 `CounterfactualConfig`、`ModelTransformFactory` 的负向/空 prompt 支持、`pi05_llbot_cf` 配置 | 训练入口 |
| [scripts/train.py](../scripts/train.py) | 修改 | prompt dropout；CIR-wrong/CIR-null hinge；`lang_gate` 日志 | 训练目标 |
| [scripts/diagnose_prompt_sensitivity.py](../scripts/diagnose_prompt_sensitivity.py) | 修改 | 新增 `--noise-seeds`、平均 Δaction、leave-one-out 动作分类器 | Phase 1 离线判据 |
| [jobs/train_llbot_cf_1gpu.slurm](../jobs/train_llbot_cf_1gpu.slurm) | 新增 | DIM-only 训练作业 | 集群提交 |
| [jobs/run_cf_after_cfg.sh](../jobs/run_cf_after_cfg.sh) | 新增 | 在已有交互式分配（如 6957）里等 GPU 释放后接着跑 | 不浪费 4–5 天交互式额度 |

> 仍然只覆盖 JAX π0.5 路径。`models_pytorch/` 不包含 DIM/CIR；如果真机走 PyTorch `model.safetensors`，需要同步移植。

### 9.3 DIM 的实现细节

前向被改成与推理一致的两段式：

1. 先跑 prefix，得到 `prefix_out` 和 KV cache；
2. 用 `task_token_len` 构造任务 mask，对 `prefix_out` 的文本段做 masked mean，得到 `z`；
3. `c_t = time_emb + gate * MLP(z)`；
4. 用 KV cache 跑 suffix（动作 token），把 `c_t` 作为 action expert 的 `adarms_cond`。

关键点：

- `gate` 初始为 0，初始化时模型与预训练策略完全一致；
- `MLP` 是 `2048 → 256 → 1024`，约 0.79M 参数；
- 任务 mask 排除 pi0.5 的离散化 state，避免语言向量被状态淹没；
- 训练和推理都走「prefix prefill + suffix KV cache」，没有路径不一致；
- DIM 关闭时走原来的 joint forward，旧配置/旧 checkpoint 完全不受影响。

### 9.4 CIR 的实现细节

`scripts/train.py` 的 `train_step` 在同一个 batch 上计算：

```text
L_c   = flow_loss(o, a, prompt)
L_w   = flow_loss(o, a, prompt_neg)
L_0   = flow_loss(o, a, prompt_null)
L_reg = ||v_DIM(o, prompt) − stopgrad(v_base(o, prompt))||²
L     = L_c + λ_w · relu(m_w − (L_w − L_c))
            + λ_0 · relu(m_0 − (L_0 − L_c))
            + λ_reg · L_reg
```

- 三路使用**同一个 RNG**，噪声、时间、图像增强完全相同；
- `prompt_neg` 由 `NegativePrompt` 从任务映射里取另一条任务；
- `prompt_null` 是空任务（`Task: , State: ...`），同时用于 CFG 的无条件分支；
- 默认 `λ_w=0.5, λ_0=0.25, m_w=0.002, m_0=0.001, λ_reg=5.0`；
- `m_w/m_0` 是相对当前 loss（≈0.008）选的，避免 hinge 永远激活；
- **trust-region**：`v_base` 用同一主干在 DIM gate=0 时的速度场，`stopgrad` 后作为参考；首轮 2999 的教训是，没有这一项时 CIR 会把正确行为也变差；
- prompt dropout 默认 0.1，在 `train_step` 里用 JAX RNG 完成，不依赖数据 worker 的随机性。

### 9.5 新增训练配置 `pi05_llbot_cf`

- 模型：`pi05=True`、`action_horizon=10`、LoRA variants（只为加载 checkpoint 结构）、`lang_cond=LangCondConfig(enabled=True, hidden_dim=256)`；
- 数据：`bag1029_47 + bag1124`，`negative_prompt_mapping` 两条任务互为负样本；
- 初始化：从 `checkpoints/pi05_llbot_multitask_lora/llbot_multitask_lora_bag1029_1124/9999/params` 加载，`missing_regex=".*(lora|lang_cond).*"`；
- 冻结：`freeze_filter=nnx.Not(PathRegex(".*lang_cond.*"))`，**只训练 5 个 `lang_cond` 参数**；
- 优化：CosineDecay，`peak_lr=1e-3`、`decay_lr=1e-4`、100 步 warmup、3000 步；
- batch 32、单卡、`ema_decay=None`、每 500 步存一次、保留 1000 的倍数；
- CIR：`λ_reg=5.0`；trust-region 版使用新 exp `llbot_cf_reg_bag_multi`，旧 `llbot_cf_bag_multi/2999` 保留为负面结果，不覆盖。

### 9.6 运行方式

标准方式：

```bash
sbatch jobs/train_llbot_cf_1gpu.slurm
```

如果你的 GPU 被一个长期交互式作业占着（例如 `srun --pty bash` 的 4–5 天分配），可以在这个分配里排队：

```bash
tmux new-session -d -s cf_phase1 \
  "bash /public/home/samdingbc005/projects/LL_project/Language-Blindness-LL/jobs/run_cf_after_cfg.sh"
```

`run_cf_after_cfg.sh` 会：

1. 起一个 1 CPU / 1G 的等待 step，轮询分配内 GPU；
2. 等当前训练释放 GPU 后，用 10 CPU / 100G 起新的 `srun` step；
3. 执行 `jobs/train_llbot_cf_1gpu.slurm`。

查看/取消：

```bash
tmux attach -t cf_phase1
ls -t logs/cf_phase1_chain_*.log | head -1 | xargs tail -f
tmux kill-session -t cf_phase1
```

### 9.7 验证记录（本轮新增）

在计算节点上用 dummy gemma + 真实 SigLIP 做的烟测：

- `pi0_test.py` + `transforms_test.py`：**14 passed**；
- DIM 开启时 `compute_loss` / `sample_actions` 输出有限；
- CIR 三路 loss 可计算；在非零 adaRMS Dense 下 DIM 获得非零梯度；
- 真实数据 batch：`task_token_len=18`、`task_token_len_neg=10`、`task_token_len_null=4`；
- 真实 batch 跑完整 `train_step`：`loss=1.938`、`grad_norm=0.0575`、`lang_gate=-0.00099999`（单步后离开 0）；
- `pi05_llbot_cf` 的可训练参数只有 `lang_cond/{gate, proj_in/*, proj_out/*}`；
- `scripts/train.py --help` 能注册 `pi05_llbot_cf`；
- trust-region 烟测：`train_step` 的 `info` 包含 `loss_c/loss_ref/loss_reg/loss_w/loss_0`；gate 打开后 `loss_reg` 从 0 变为非零；
- trust-region 正式训练（`llbot_cf_reg_bag_multi`）step 50：`lang_gate=-0.0013`、`loss_reg=0.0001`、GPU 73.5/80GB、约 2.4s/step；
- trust-region 正式训练 3000 步完成：`lang_gate=-0.0234`、`loss_c≈0.0073`、`loss_w≈0.040`、`loss_reg≈0.0001`；
- 离线对比（真实 batch，同 RNG）：正确指令漂移 `d_c_vs_base` 1.16% → **0.25%**，wrong-prompt gap 0.0088 → **0.0162**，`d_c_vs_w` 2.32% → **3.00%**；
- 修复 `diagnose_prompt_sensitivity.py` leave-one-out 分类器的 noise-seed 泄漏（排除测试 seed 时需对所有 prompt 都排除）。

**未验证**：A800 上真实 2B checkpoint 的 DIM-only 训练、真机 rollout、CFG 实际延迟。这些需要按 `README_ANCHOR.md` 的 Phase 1 步骤跑。

### 9.8 兼容性与边界

1. `lang_cond.enabled` 默认 False；旧配置、旧 checkpoint、旧推理行为完全不变。
2. 新 checkpoint 多了 `lang_cond/*` 参数；加载旧 checkpoint 时需要 `missing_regex` 包含 `lang_cond`。
3. DIM 只支持 π0.5；π0 没有 adaRMS，需要另写 action-time MLP 注入。
4. CIR-wrong 需要「另一条任务的指令」；两任务数据天然满足，更多任务时需要负采样策略。
5. Phase 1 是 **DIM-only**：LoRA 和主干都冻结。如果离线指标不够，下一步再做 **LoRA + DIM 的参数分组学习率**（DIM 高 LR、LoRA 低 LR），不要直接全量解冻。
6. 真机评测必须用**混合场景交换可执行指令**；单场景 + 不可满足指令测的是 abstain，不是 instruction following。

### 10.5 训练与验收结果（2026-12-18）

- 训练 6000 步完成，产物：`checkpoints/pi05_llbot_cf_refuse/llbot_cf_refuse_bag_multi/{2000,4000,5999}`；
- 训练日志：`loss_refuse` 1.562 → 0.042，`loss_c` 0.007–0.009，`loss_reg` 0.0001，`lang_gate` -0.0234 → -0.5302；
- 离线验收（真实 batch 16 帧，同 RNG）：
  - 正确指令 `d_c_vs_base`：trust-region 2999 为 0.29%，refuse 5999 为 **0.32%**；
  - 错误指令 `d_w_hold`：0.757 → **0.077**（5999）；
  - 错误指令 `d_w_c`：0.031 → **0.752**（5999）；
  - `Lrefuse`：1.534 → **0.076**（5999）；
  - 分场景：笔场景 `d_w_hold=0.062`，杯场景 `d_w_hold=0.088`；
- 结论：合成拒绝监督有效，推荐 `5999` 上真机测试。

### 10.8 论文实验补齐（2026-12-21 新增）

- [src/openpi/training/config.py](../src/openpi/training/config.py)：新增 `pi05_llbot_anchor_multi` 多任务 Anchor 公平对照（从 9999 初始化，数据 `bag1029_47 + bag1124`，只训 `instruction_anchor`，3000 步）。
- 新增作业脚本：[jobs/train_llbot_anchor_multi_1gpu.slurm](../jobs/train_llbot_anchor_multi_1gpu.slurm)、[jobs/run_anchor_multi.sh](../jobs/run_anchor_multi.sh)。
- 新增 [scripts/eval_grounding_table.py](../scripts/eval_grounding_table.py)：对 A–G 模型在同一 batch 上输出统一离线表（`d_c_vs_base / d_w_hold / d_w_c / Lrefuse / loss_c` + 改写指标），支持 `:igar` 后缀启用 IGAR。
- [docs/README_ANCHOR.md 第 10.11 节](README_ANCHOR.md)：真机主表协议（A–G 组、n=20/条件、SR/AR/FER/LGS 定义、失败分类、Wilson CI + McNemar/Fisher 检验、结果表模板）。
- `scripts/eval_grounding_table.py` 默认模型列表加入 `B_igar`（`.../9999:igar`）。
- 完成 C 组多任务 Anchor 训练（job 7442，`checkpoints/pi05_llbot_anchor_multi/llbot_anchor_multi_bag_multi/2999`）与 A–G 完整离线统一表（见 [README_ANCHOR.md 第 10.12 节](README_ANCHOR.md)）：B_igar（`d_w_c` 0.0119）与 C_anchor_multi（`d_w_c` 0.0121、`d_c_vs_base` 0.0176）均仍失明；F_refuse（`d_w_hold` 0.0765）与 G_para（`d_w_hold` 0.0575、`d_w_c` 0.7617）构成完整因果链。
- 新增消融/多 seed 配置（[config.py](../src/openpi/training/config.py)）：`pi05_llbot_cf_refuse_only`（从 9999 直接 DIM+refusal，跳过 E）、`pi05_llbot_cf_refuse_reg5`（λ_reg=5）、`pi05_llbot_cf_refuse_seed{123,456}`、`pi05_llbot_cf_refuse_para_seed{123,456}`（E 阶段复用 `pi05_llbot_cf` + `--seed`）。
- 新增脚本：[jobs/train_cf_ablation_step.sh](../jobs/train_cf_ablation_step.sh)、[jobs/run_cf_ablations_7442.sh](../jobs/run_cf_ablations_7442.sh)；2026-12-21 夜间在 job 7442 顺序启动（refusal-only → λ_reg=5 → seed123 E/F/G → seed456 E/F/G，约 22 小时，见 [README_ANCHOR.md 第 10.13 节](README_ANCHOR.md)）。
- 2026-12-22 离线验收（`logs/offline_grounding_table_20261222.md`，主表 F 用真机同款 4000 步）：refusal-only 5999（`d_c_vs_base=0.0034, d_w_hold=0.0902, d_w_c=0.7293`）说明 DIM+refusal 可从 9999 直接学、E/CIR 预热非必需；reg5 5999 的 `d_c_vs_base=0.0148` 漂移明显，证明 λ_reg=200 必要；seed123 的 E/F/G 与 seed42 几乎重合。seed456 F 停在 step ~2190（checkpoint 2000），待真机测完续训；`eval_grounding_table.py` 新增 `:core` 后缀（跳过改写采样）。
- 2026-12-23 seed456 续训完成（`logs/seed456_resume_*.log`）：F 5999（`0.0052 / 0.0876 / 0.7509 / 0.0737`）、G 3999（`0.0035 / 0.0580 / 0.7622 / 0.0552`，改写 `0.0030/0.0097/0.0613/0.1938`）；3 seed（42/123/456）G 均值±标准差：`d_c_vs_base=0.0026±0.0008`、`d_w_hold=0.0574±0.0006`、`d_w_c=0.7611±0.0016`、`Lrefuse=0.0540±0.0027`；离线统一表 `logs/offline_grounding_table.md` 已补入 seed456 F/G 行。
