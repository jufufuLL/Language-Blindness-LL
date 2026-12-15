# π0.5 语言失明 / 表征锚定：代码改动总览

本文档汇总为「语言失明诊断 + Semantic Anchor + IGAR 基线 + LGS 评测」所做的全部代码改动。
使用方法、数据采集协议和论文实验矩阵见 [README_ANCHOR.md](README_ANCHOR.md)；
理论推导与论文写作骨架见 [docs/ANCHOR_THEORY.md](docs/ANCHOR_THEORY.md)。

> 范围：只覆盖 JAX π0.5 路径（你当前真机验证的那条）。`models_pytorch/` 未改动，
> 也不包含 Anchor / IGAR。

---

## 1. 一句话总结

在你已验证的 `pi05_llbot` 微调流程之上，新增了两个可开关模块：

- **Semantic Anchor**：冻结 2B 主干，只训练约 3.4 万参数的文本表征低秩残差；
- **IGAR**：零参数、推理时的注意力重校准基线；
- 配套一个 **ICBench 式矛盾指令生成 + SR/LGS 统计**脚本，以及 stage-2 训练配置和 Slurm 作业。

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
