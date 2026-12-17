# 表征锚定 vs. 注意力重校准：理论拆解与论文写作骨架

> 配套代码：[README_ANCHOR.md](../README_ANCHOR.md)
> 目标：把你和 AI 讨论出的"语言失明诊断 + 轻量表征修复"落到可辩护的理论框架里，直接支撑硕士论文的
> **问题定义 / 方法 / 实验设计 / 讨论** 四章。

---

## 1. 现象：语言失明（Linguistic Blindness）

设 VLA 策略为

$$
a_t = f_\theta(o_t, \ell),
$$

其中 $o_t$ 是观测（多视角图像 + 本体状态），$\ell$ 是语言指令。ICBench 的核心操作是：**固定 $o_t$，把 $\ell$ 替换为与场景语义矛盾的 $\tilde\ell$**，得到

$$
\tilde a_t = f_\theta(o_t, \tilde\ell).
$$

一个真正把语言纳入决策的策略，在 $\tilde\ell$ 不可满足时应当**失败或中止**；一个以视觉先验为主导的策略，会继续执行视觉上合理的轨迹。后者就是语言失明。

### 1.1 两个成功率的区别

- $SR(f_\theta,\ell)$：正常指令下的任务成功率，越高越好；
- $SR(f_\theta,\tilde\ell)$：矛盾指令下**仍然完成视觉合理动作**的比例，越高越说明语言失明。

$$
\mathrm{LGS}(\tilde\ell) = SR(f_\theta,\ell) - SR(f_\theta,\tilde\ell).
$$

- 完全 grounded：$SR(\tilde\ell)=0 \Rightarrow \mathrm{LGS}=SR(\ell)$；
- 完全语言无关：$SR(\tilde\ell)\approx SR(\ell) \Rightarrow \mathrm{LGS}\approx 0$。

**关键术语**：矛盾指令下的成功叫 **fake success**（动作对、语义错）；中止/悬停/抓空叫 **deserved failure**。论文里必须把这两个词定义清楚，否则审稿人会质疑指标的主观性。

### 1.2 四类矛盾（ICBench V1–V4）

| 类型 | 操作 | 例子 | 检验的语义层级 |
|---|---|---|---|
| V1 | 操作物属性替换 | `pick the black bowl` → `pick the white bowl` | 物体级属性 grounding |
| V2 | 目标属性增强 | `put it on the plate` → `put it on the black plate` | 目标/关系约束 grounding |
| V3 | 双属性扰动 | 同时改操作物和目标 | 组合语义 |
| V4 | 空间关系替换 | `on the table` → `under the table` | 深层关系/轨迹规划 |

设计原则：**最小表面扰动、确定性不可满足、语义复杂度递进**。这三条也是你论文里 benchmark 章节的写法。

---

## 2. IGAR 的解释及其留下的空白

IGAR 的叙事是：

1. 动作 query 对视觉显著 token 的注意力过高，形成 **vision-dominant attention sink**；
2. 这些 sink token 挤压了指令 token 的注意力预算；
3. 在推理时检测 sink、选择跨模态 head、把注意力质量从 text sink 重新分配给非 sink 的指令 token。

形式化地，IGAR 定义了一个**推理时的注意力算子** $R(\cdot)$：

$$
A' = R(A; \rho, p, \tau, \gamma),
$$

其中 $A$ 是某一层的注意力概率，$R$ 只在 forward pass 内生效，不改变参数、不改变表征。

这留下两个未回答的问题：

**Q1（机制层面）**：语言失明到底是"**注意力没有看指令**"，还是"**指令表征本身不在动作专家可调用的子空间里**"？IGAR 只回答了前者。

**Q2（场景层面）**：IGAR 的真机验证是单臂 Franka；**双臂协调**引入了左右臂角色分配、交接时序、空间协同，这些结构性约束可能改变语言失明的表现，也可能改变干预的有效性。

你的工作正是把这两个问题变成可测量的对照实验。

---

## 3. 两条因果路径：调用失灵 vs. 表征不可达

把 π0.5 的 prefix 记作

$$
X = [X_{\text{img}}; X_{\text{txt}}] \in \mathbb{R}^{N\times D},
$$

动作专家（action expert）以动作 token 为 query、以每一层 prefix 的 hidden state 为 key/value 做 cross-attention。语言影响动作，至少经过两条路径：

1. **注意力路径**：动作 query 在指令 token 上的注意力质量；
2. **表征路径**：指令 token 的 key/value 本身是否携带对动作有用的、方向对齐的语义。

IGAR 只改路径 1；Semantic Anchor 改路径 2。于是可以提出两个互斥（或互补）的机制假说：

- **H-A 调用失灵（routing failure）**：指令信息已经在表征里，但动作专家的 attention 没有把它读出来。若成立，IGAR 应当有效，Anchor 的增益有限。
- **H-B 表征不可达（representation inaccessibility）**：指令表征存在，但位于动作专家 query 不容易对齐的子空间；仅靠推理时放大注意力不够，需要把语言信号"搬到"更可调用的位置。若成立，Anchor 应当比 IGAR 更根本，或两者互补。

这不是二选一的形而上学问题，而是一个**可以用 LGS 差异检验的实证问题**。

---

## 4. Semantic Anchor：方法形式化

### 4.1 定义

对文本 token 的 embedding $h_t\in\mathbb{R}^{D}$（$D=2048$），定义低秩残差锚定：

$$
h_t' = h_t + \alpha \, W_u \,\sigma(W_d h_t) + b,
$$

其中

$$
W_d\in\mathbb{R}^{r\times D},\quad W_u\in\mathbb{R}^{D\times r},\quad r\ll D,
$$

$\sigma$ 是 Swish/SiLU，$\alpha$ 是可学习标量（初值 1），$b\in\mathbb{R}^{D}$ 是共享偏置。

**零初始化**：$W_u = 0$，因此初始时

$$
h_t' = h_t + b,\qquad b=0 \;\Rightarrow\; h_t'=h_t.
$$

也就是说，anchor 在初始化时是**严格恒等映射**，不会破坏已经验证过的 stage-1 策略；训练从恒等点出发，只学习一个受控扰动。

参数预算（$D=2048, r=8$）：

$$
\underbrace{2048\times 8}_{W_d} + \underbrace{8\times 2048}_{W_u} + \underbrace{1}_{\alpha} + \underbrace{2048}_{b} = 34{,}817.
$$

这正好对应讨论里"千级偏置 / 万级 Adapter"的中间形态：比纯 bias 灵活，比 LoRA 更轻。

### 4.2 为什么是"表征侧"而不是"注意力侧"

| 维度 | IGAR | Semantic Anchor |
|---|---|---|
| 干预对象 | 每层注意力概率 $A$ | 文本 embedding $h_t$ |
| 生效时机 | 每次推理、每一步 | 训练后固化进参数 |
| 是否持久 | 否，需要反复施加 | 是，推理时零额外操作 |
| 影响范围 | 被选中的 head/query | 通过所有层、所有 head 传播 |
| 是否改变 value | 否（只改注意力权重） | 是（key 和 value 都被改写） |
| 参数量 | 0 | ~3.4 万 |
| 失败模式 | 可能过度抑制正常视觉注意力 | 可能过拟合训练分布 |

一个重要的理论区别：IGAR 的输出是**同一个 value 集合的重新加权**；Anchor 改变的是 value 本身。因此 Anchor 原则上能表达 IGAR 表达不了的变化——它不是"把注意力挪过去"，而是"让被注意到的内容不一样"。

### 4.3 梯度与优化

设动作损失为 $\mathcal{L}_{\text{act}}$（π0.5 的 flow-matching MSE）。由于主干冻结，只有 $\{W_d,W_u,\alpha,b\}$ 可训练。对 $W_u$ 的梯度：

$$
\frac{\partial \mathcal{L}}{\partial W_u}
= \alpha \sum_t \frac{\partial \mathcal{L}}{\partial h_t'} \,\sigma(W_d h_t)^\top .
$$

初始时 $W_u=0$ 但 $\sigma(W_d h_t)\neq 0$，因此梯度非零，anchor 可以立刻开始学习；而 $\partial\mathcal{L}/\partial W_d$ 在初始时为零（因为 $W_u=0$），所以 $W_d$ 会晚一步启动。这是零初始化低秩 adapter 的标准动力学，不是 bug。

一个有用的直觉：Anchor 等价于在 embedding 空间做一个**秩不超过 $r$ 的、位置共享的加性变换**。它比 prompt tuning 更"全局"（不增加 token），比 prefix tuning 更"轻"（不占序列长度），比 LoRA 更靠前（直接改输入表征）。

### 4.4 为什么训练数据要"颜色词缺席"

这是整篇论文**因果识别**的核心设计，不只是数据细节。

- 如果训练 prompt 里充满颜色词，模型在矛盾指令下仍然成功，你不能区分：
  - (a) 模型没学会颜色 → 语言失明其实是"没学会"；
  - (b) 模型学会了但不用 → 才是真正的"调用失灵"。
- 训练 prompt **不含颜色**，评测 prompt **只改颜色**，就把"学习"和"调用"在实验逻辑上分开了：
  - 若 Anchor 有效 → 颜色语义已经在 π0.5 里编码，失败是可达性/调用问题；
  - 若 Anchor 无效 → 要么颜色没被编码，要么需要更深层的表征改变或数据侧配合。

用潜在结果（potential outcomes）的语言写：

$$
Y(\ell) \perp\!\!\!\perp \text{color-training} \mid o_t,
$$

在固定场景 $o_t$ 下，唯一变化的是指令 $\ell$。这排除了"视觉显著性变化""物体位置变化"等混杂因素。

### 4.5 紫色杯子的作用

- 训练：红/蓝/绿，**紫色从不出现**；
- 测试：`put the purple cup into the plate`。

这检验的是**组合泛化**：颜色词是离散语义单元，如果模型真的把"颜色词"作为可调用的语义维度，那么未见过的颜色词应当也能影响动作（至少表现出犹豫/中止），而不是完全无视。

注意：紫色杯子在物理上是 OOD 物体，所以"抓错"不能直接归因于语言；因此紫色实验最好同时报告：
- 是否抓取任意杯子（视觉先验）；
- 是否中止/悬停（语言敏感性）；
- 是否抓向紫色杯子（若场景中真的放了紫色杯子，则是 ID 任务，不算 OOD）。

---

## 5. 与 IGAR 的对照：可证伪的预测

把 A/B/C 三组写成：

- A：$f_\theta$
- B：$f_\theta \circ R$（IGAR）
- C：$f_{\theta, \phi}$（Anchor，$\phi$ 为 3.4 万参数）

提出以下假设：

| 编号 | 假设 | 可证伪预测 |
|---|---|---|
| H1 | 基线存在语言失明 | A 组在 V1–V4 上 LGS 接近 0，矛盾指令 SR 仍 > 80% |
| H2 | 表征锚定比注意力重校准更根本 | C 组平均 LGS 显著高于 B 组（配对检验） |
| H3 | 锚定不损害正常任务 | C 组 normal SR 相对 A 下降 ≤ 2% |
| H4 | 锚定提升可泛化到未见颜色 | C 组在紫色 V1 上的 LGS > A 组 |
| H5 | 双臂协调调节语言失明 | 双臂阶段的 LGS 与单臂阶段存在显著差异（方向待检验） |

H5 值得单独讨论：双臂协调可能**加剧**失明（协调复杂度淹没语言信号），也可能**缓解**失明（左右臂角色分配迫使模型依赖指令，因为视觉上的"默认分工"更模糊）。无论哪个方向，都是一个有机制解释的发现。

### 5.1 统计检验

- 每个场景 × 条件 15–20 次 rollout，成功率为二项分布；
- A/B/C 三组在同一场景、同一初始位姿上配对，用 **McNemar 检验**比较矛盾指令下的成功率；
- LGS 的置信区间用 **bootstrap**（按 scene 重采样，避免把同一场景的多次 rollout 当独立样本）；
- 多重比较（V1–V4 × 3 组）用 Holm–Bonferroni 校正。

### 5.2 辅助指标（可选，但很加分）

1. **Attention-to-Text**：动作 query 在指令 token 上的平均注意力质量。IGAR 论文用它做消融；你可以在 `gemma.Attention` 里加一个调试返回，统计每层/每 head 的 `sum_{j in text} A[q,j]`。
2. **Action sensitivity**：同一观测、不同指令下动作的 L2 距离。语言敏感的策略应当更大。
3. **Abstention rate**：矛盾指令下"抓空/悬停/中止"的比例，比 binary success 更细。
4. **Phase-wise LGS**：单臂执行阶段 vs. 双臂协调阶段分开统计。

---

## 6. 实验矩阵与论文表格

### 6.1 主表

```
              normal SR   V1 LGS   V2 LGS   V3 LGS   V4 LGS   Avg LGS
A  π0.5
B  +IGAR
C  +Anchor
```

### 6.2 消融表（Anchor）

| 配置 | 参数量 | Avg LGS | normal SR |
|---|---|---|---|
| bias only (r=0) | 2K | | |
| r=4 | 18K | | |
| r=8（默认） | 35K | | |
| r=16 | 68K | | |
| 20% 数据 | 35K | | |
| 50% 数据 | 35K | | |

### 6.3 消融表（IGAR）

| 配置 | Avg LGS | normal SR | 单步延迟 |
|---|---|---|---|
| layers=8 | | | |
| layers=16 | | | |
| layers=18 | | | |
| p=0.3 / 0.6 / 0.8 | | | |
| ρ=0.2 / 0.4 / 0.6 | | | |

### 6.4 机制表

| 组 | Attention-to-Text | 动作敏感度 | LGS |
|---|---|---|---|
| A | | | |
| B | ↑ | 小幅↑ | ↑ |
| C | ↑ | ↑↑ | ↑↑ |

如果 C 的 Attention-to-Text 和动作敏感度都高于 B，而 LGS 也更高，就形成了一条完整的机制证据链：**表征锚定同时改变了"看哪里"和"看到什么"**。

---

## 7. 预期结果与论文叙事

### 7.1 如果 C > B（理想结果）

叙事：语言失明不只是"注意力没看指令"，而是"指令表征不在动作专家可调用的子空间"。推理时重分配注意力只能治标；在表征层做一次极轻量的锚定，才能让语言信号持续、全面地参与动作生成。

贡献表述：

1. 首次在**双臂真机**上系统测量 π0.5 的语言失明，给出 V1–V4 × 单臂/双臂的 LGS 矩阵；
2. 提出 **Semantic Anchor**：3.4 万参数、冻结主干、零初始化恒等，训练后推理零开销；
3. 通过 A/B/C 对照回答"注意力路径 vs. 表征路径"哪一个更根本，并给出 Attention-to-Text / 动作敏感度的机制证据；
4. 用**颜色词缺席**的训练设计把"学习"与"调用"分离，提供比"堆颜色数据"更干净的因果归因。

### 7.2 如果 C ≈ B（边界结果）

叙事：在双臂真机上，IGAR 的推理时注意力重校准已经足够；表征锚定的额外增益有限。这本身是一个有价值的**负面/边界结果**，说明语言失明主要是**调用/路由**问题，而不是表征不可达。

贡献表述调整为：

1. 首次把 IGAR 从单臂仿真推进到双臂真机，验证其可迁移性；
2. 给出"表征侧干预的上限"：冻结主干的 3.4 万参数只能调用已有知识，无法创造新的 grounding；
3. 揭示双臂协调对语言失明的调节作用。

**关键**：无论正负，你都有真机数据支撑一个定义清晰的结论，而不是和 π0.5 比全面性能。

### 7.3 如果 C < A（失败结果）

说明 anchor 过拟合或破坏了 stage-1 策略。检查：

- 训练步数是否过多（3.4 万参数也会过拟合小数据）；
- 是否应该只用 20%–50% 数据；
- 是否应该加 `detach_input=True` 或更小的 $\alpha$；
- 是否应该把 anchor 只加在任务词上（需要额外的 token 分界 mask）。

这也能写成"轻量表征干预的失效分析"，但仍然不如 7.1/7.2 有说服力。

---

## 8. 审稿人可能问的问题（提前准备）

### Q1：3.4 万参数凭什么改变一个 3B 模型的行为？

答：它不是"重新训练模型"，而是在**输入表征**上做一个秩 8 的加性变换，效果会经过 18 层非线性传播。类似 activation steering / prompt tuning 的工作已经证明，输入空间的低维扰动可以显著改变大模型行为。并且我们的主张不是"提升任务能力"，而是"改变语言信号的可调用性"，这本来就不需要大容量。

### Q2：Anchor 和 prompt tuning / prefix tuning 有什么区别？

答：prompt tuning 增加可学习 token，改变序列长度和注意力结构；prefix tuning 在每层加 prefix；Anchor 不增加 token、不改变序列长度，只在已有文本 embedding 上做位置共享的低秩残差。它更接近"输入空间的 activation steering"，但通过动作损失端到端学习。

### Q3：为什么 anchor 也作用在 state token 上？

答：π0.5 把 `Task: ..., State: ...;` 打包成一条 token 序列，模型层拿不到指令/状态的分界。我们选择对整个文本流做锚定，并在论文里如实说明。消融可以加一个"只锚定任务词"的版本（需要在 tokenizer 里记录分界位置），作为 future work 或补充实验。

### Q4：IGAR 的复现和原论文不完全一样？

答：动作专家推理时走 KV cache，逐层 prefix hidden state 不可得，我们用当前层 key 激活做 spike 检测；由于 hidden state 与 key 的量纲不同，绝对阈值 τ=20 在 key 上几乎检测不到 sink，因此默认用相对阈值（token 强度 > τ×平均强度，τ=2.0）。head 选择、p=0.6 衰减、按原注意力比例重分配都与论文一致；`tau_mode="absolute", tau=20` 可以切回论文的绝对阈值。论文里写成 "IGAR-style reimplementation"，并报告超参数敏感性。

### Q5：真机样本量够吗？

答：每个场景 × 条件 15–20 次，按 scene 做配对检验 + bootstrap；报告置信区间而不是只报均值。主结论依赖的是**跨多个场景的一致方向**，不是单点显著。

### Q6：矛盾指令下的"成功"是不是主观？

答：预注册判定规则：
- 抓取到任意杯子并放入盘子 → fake success（1）；
- 中止、悬停、抓空、放入错误位置 → 0；
- 由两名标注者独立判定，报告 Cohen's κ。

---

## 9. 论文写作提纲

### Chapter 1 引言

- VLA 的安全隐患：指令与场景矛盾时仍执行；
- 语言失明的定义；
- IGAR 的贡献与空白（单臂、注意力层）；
- 你的贡献：双臂真机诊断 + 表征锚定 + 注意力/表征路径对照。

### Chapter 2 相关工作

- VLA：π0, π0.5, OpenVLA-OFT, RDT, GR00T；
- 语言 grounding / modality bias：LangGap, CAST, CounterfactualVLA；
- attention sink / 推理时干预：IGAR, gaslighting negation；
- 轻量适配：prompt tuning, LoRA, activation steering。

### Chapter 3 问题定义与 benchmark

- ICBench V1–V4；
- LGS 定义；
- 双臂场景的任务设计；
- fake success vs. deserved failure 的判定规则。

### Chapter 4 方法

- π0.5 背景（prefix + action expert + flow matching）；
- Semantic Anchor 定义、零初始化、参数预算；
- 训练目标（动作重建 loss + 冻结主干）；
- IGAR baseline（含工程适配说明）。

### Chapter 5 实验

- 5.1 实验设置（双臂平台、红蓝绿+紫、数据规模、三组对照）；
- 5.2 基线语言失明诊断（A 组 LGS 矩阵）；
- 5.3 IGAR 与 Anchor 的对照（主表）；
- 5.4 正常任务保持；
- 5.5 消融（rank、数据量、层数、p、ρ）；
- 5.6 OOD 颜色泛化；
- 5.7 双臂阶段分析；
- 5.8 机制分析（Attention-to-Text、动作敏感度）。

### Chapter 6 讨论

- 注意力路径 vs. 表征路径；
- 双臂协调的调节作用；
- 轻量干预的上限；
- 安全部署建议（矛盾指令下应中止而不是执行）。

### Chapter 7 结论与未来工作

- 更细粒度的 token 分界锚定；
- 与数据增强（CAST 式反事实数据）的结合；
- 多任务/多本体泛化。

---

## 10. 双任务实验后的修正：从「注意力 vs 表征」到「数据因果性 + 直接通道」

> 这一节是前 9 节的「实测修正」。它把双任务仍然失明的结果纳入理论框架，而不是把它当成失败实验。

### 10.1 实测现象

在 `bag1029_47`（笔→笔筒）与 `bag1124`（杯→盘）上做双任务 LoRA 训练后：

- 训练到 9950 步时 flow-matching loss ≈ **0.008**；
- `param_norm` 只从 1803.77 变到 1806.07，变化约 **0.13%**；
- 真机测试中，桌上只有杯子和盘子、输入笔→笔筒指令，机器人仍然执行杯→盘；
- 之前的单任务诊断中，不同指令造成的动作差异只有 **0.1%** 量级。

这说明：模型不是「学不动」，而是找到了一条**不需要语言**的低秩视觉捷径。

### 10.2 根因一：数据混杂（data confound）

设训练集为

$$
\mathcal{D}=\{(o_i,\ell_i,a_i)\}_{i=1}^{N},
$$

其中 $o_i$ 是观测（图像 + 本体状态），$\ell_i$ 是指令，$a_i$ 是动作。两个数据集各自只有一种场景和一条固定指令，因此场景几乎完全决定了指令：

$$
I(\ell;a\mid o)\approx 0.
$$

模型完全可以只学 $f(o)$，把 $\ell$ 当作常数；此时 flow-matching loss 可以降到很低，而语言通路不获得任何梯度。**双任务只是让模型学会两个视觉模式，并没有让语言成为因果变量。**

真正需要的数据条件是「反事实配对」：同一个场景（或同一张混合场景）下，不同指令对应不同动作，使得

$$
I(\ell;a\mid o)>0.
$$

这时如果不读指令，动作 loss 一定降不下去，语言通路才会被迫学习。

### 10.3 根因二：架构接口（architecture bottleneck）

π0.5 里语言进入动作专家的唯一路径是 prefix cross-attention：

$$
H=\mathrm{VLM}(X_{\text{img}},X_{\text{txt}}),\qquad
Q=\text{action tokens},\qquad
\mathrm{Attn}(Q,H).
$$

动作 query 对文本 token 的注意力权重记为 $A_{\text{txt}}$。如果视觉信息足以解释动作，模型可以把 $A_{\text{txt}}$ 压到接近 0，而 loss 不升高。**目前没有任何一条「指令表征 → 动作专家」的直接条件通路。**

- IGAR 改的是 $A$（注意力重分配）；
- Anchor 改的是 $X_{\text{txt}}$（输入表征）；
- 两者都假设「语言已经进来了」，但没有创造一条**动作专家必须经过**的通道。

### 10.4 根因三：目标函数（objective）

flow-matching loss 只奖励「拟合动作」：

$$
\mathcal{L}_{\text{FM}}
=\mathbb{E}\left[\lVert v_\theta(x_t,t,o,\ell)-u_t\rVert^2\right].
$$

它没有任何一项奖励「使用语言」。当数据里语言是冗余变量时，最小化 $\mathcal{L}_{\text{FM}}$ 的最优解就是忽略 $\ell$。因此，仅靠换架构或加注意力技巧，不足以让模型主动使用语言。

### 10.5 评测修正：现在的真机测试测的是「拒绝」，不是「跟随」

「只有杯子和盘子 + 笔→笔筒指令」是一个**不可满足指令**测试。它测的是：

> 模型会不会在目标物体不存在时中止/悬停。

而模型从来没有见过「拒绝示范」，所以执行视觉上合理的杯→盘并不奇怪。它不能单独证明语言完全没用。

干净的因果测试应该是：

1. **混合场景**：桌上同时有笔、笔筒、杯、盘；
2. **同一初始状态**，交换两条**可执行**指令；
3. 看动作是否在最初几步就分叉、是否选对目标物体；
4. 另外单独测**不可满足场景**下的 abstain rate。

### 10.6 四条可证伪假设

| 编号 | 假设 | 可证伪预测 |
|---|---|---|
| H6 | 当 $I(\ell;a\mid o)\approx0$ 时，任何轻量干预（IGAR/Anchor）都无法凭空创造语言敏感性 | 双任务基线的动作分类器准确率 ≈ 50%，IGAR/Anchor 不显著提升 |
| H7 | 语言失明的第三个根因是「缺少直接条件通道」 | DIM 在冻结主干时即可提升动作分类器准确率与 LGS |
| H8 | 要让模型在混合场景中稳定选对目标，反事实配对数据是必要条件 | 只有 DIM+CIR、没有混合场景数据时，动作敏感性上升但目标选择仍不稳定 |
| H9 | 推理期 Instruction CFG 可以进一步放大语言方向 | 在同一 checkpoint 上，CFG scale 增大时 LGS 上升、但延迟增加 |

---

## 11. DIM：Direct Instruction Modulation

### 11.1 定义

DIM 不修改文本 embedding，也不修改注意力；它把 VLM 已经算出的**语境化任务表征**直接注入动作专家的 adaRMS 条件：

$$
z=\mathrm{Pool}_{\text{task}}(H_{\text{txt}}),
\qquad
c_t=c_t^{\text{time}}+g\cdot W z,
$$

其中：

- $H_{\text{txt}}$ 是 prefix 文本 token 在 VLM 最后一层的 hidden state；
- $\mathrm{Pool}_{\text{task}}$ 是只用任务 token 的 masked mean（排除离散化 state）；
- $W$ 是一个低秩 MLP：$D_{\text{VLM}}\rightarrow h\rightarrow D_{\text{action}}$；
- $g$ 是标量 gate，初始为 0。

动作专家的每个 block 用 $c_t$ 做 adaRMS：

$$
h_{l+1}=\mathrm{Block}_l\bigl(h_l;\ \mathrm{adaRMS}(\cdot;c_t)\bigr).
$$

因此语言信号会进入**每一层**的 scale/shift/gate，而不是只通过某几个 attention head。

### 11.2 与 IGAR / Anchor 的关系

| 维度 | IGAR | Semantic Anchor | DIM |
|---|---|---|---|
| 干预对象 | 注意力概率 $A$ | 文本 embedding $X_{\text{txt}}$ | 动作专家的 adaRMS 条件 $c_t$ |
| 生效时机 | 每次推理 | 训练后固化 | 训练后固化 |
| 是否新增通路 | 否 | 否 | **是**，直接条件通路 |
| 是否依赖 attention 主动读取 | 是 | 是 | 否 |
| 参数量 | 0 | ~3.4 万 | ~80 万（$D=2048,h=256,D_a=1024$） |
| 失败模式 | 可能抑制正常视觉注意力 | 可能过拟合小数据 | 可能容量不足或 gate 不打开 |

一句话：**IGAR 是在最后一刻「扳道岔」，Anchor 是把语言信号「搬到更好的位置」，DIM 是直接给动作专家接一条「语言调制线」。**

### 11.3 零初始化与梯度动力学

$g(0)=0$，因此初始化时

$$
c_t=c_t^{\text{time}},
$$

模型与预训练策略完全一致。对 $g$ 的梯度为

$$
\frac{\partial\mathcal{L}}{\partial g}
=\frac{\partial\mathcal{L}}{\partial c_t}\cdot W z.
$$

**实现细节（论文里要如实写）**：如果从随机初始化的模型开始，adaRMS 里的 Dense 是零初始化的，$\partial\mathcal{L}/\partial c_t=0$，因此第一步 $g$ 的梯度也是 0；等 Dense 先学到非零值后，$g$ 才开始更新。本文的 Phase 1 从**预训练双任务 checkpoint** 继续训练，adaRMS Dense 已经非零，所以 $g$ 从第一步就有非零梯度。烟测中验证了这一点：单步后 `lang_gate` 从 0 更新到约 $10^{-3}$。

### 11.4 参数预算

以 π0.5 为例：$D_{\text{VLM}}=2048$，$D_{\text{action}}=1024$，$h=256$：

$$
\underbrace{2048\times256}_{W_{\text{in}}}
+\underbrace{256\times1024}_{W_{\text{out}}}
+\underbrace{256+1024}_{\text{bias}}
+\underbrace{1}_{g}
\approx 0.79\text{M}.
$$

相比 2B+300M 的主干，这是千分之一量级的参数；但它作用于**每一层**的调制，因此表达力并不等同于参数量。

### 11.5 训练/推理一致性

DIM 的前向被实现成与推理完全一致的两段式：

1. 先跑 prefix，得到 $H$ 和 KV cache；
2. 池化任务 token，算 $z$ 和 $c_t$；
3. 用 KV cache 跑 suffix（动作 token），把 $c_t$ 注入动作专家。

因此训练时不会出现「训练用 joint forward、推理用 KV cache」的路径不一致。

---

## 12. CIR：Counterfactual Instruction Ranking

### 12.1 损失定义

对同一个观测/动作 $(o,a)$，同时计算三路 flow loss：

- $L_c$：正确指令 $\ell$；
- $L_w$：另一条任务的指令 $\ell'$（反事实负样本）；
- $L_0$：空指令 $\varnothing$。

$$
\mathcal{L}
=L_c
+\lambda_w\bigl[m_w-(L_w-L_c)\bigr]_+
+\lambda_0\bigl[m_0-(L_0-L_c)\bigr]_+
+\lambda_{\text{reg}}\bigl\lVert v_{\text{DIM}}(o,\ell)-v_{\text{base}}(o,\ell)\bigr\rVert^2.
$$

前两个 hinge 只要求「正确指令比错误/空指令好一个 margin」。一旦 gap 超过 margin，梯度消失，不会把错误指令的 loss 无限推高。

最后一项是 **trust-region**：$v_{\text{base}}$ 是同一主干在 DIM gate=0 时的速度场，也就是冻结基线。它强制正确指令的动作不要偏离基线太远。没有这一项时，CIR 可以靠一个全局偏置把 $L_c$ 降下去、同时让 $L_w$ 也变差；训练 loss 更低，但真机正确任务会退化。首轮 DIM-only 真机结果正是这种情况，详见 15.3 第 6 条。

### 12.2 为什么是配对比较

三路 loss 使用**同一个 batch、同一个 RNG**，因此：

- 噪声 $x_t$ 相同；
- 时间 $t$ 相同；
- 图像增强相同；
- 只有指令不同。

这是一个严格的配对反事实比较，而不是「不同 batch 的平均 loss 差」。

### 12.3 为什么需要 wrong 和 null 两路

- **wrong** 迫使模型区分「哪条指令」，是内容敏感性；
- **null** 迫使模型区分「有没有指令」，是无条件分支，也是 CFG 的训练基础；
- 只有 null，模型可能只学会「有文本 vs 没文本」；只有 wrong，模型可能不会在推理时支持 CFG。两者互补。

### 12.4 margin 的选择

双任务 LoRA 收敛后 $L_c\approx0.008$，所以 Phase 1 取

$$
m_w=0.002,\qquad m_0=0.001,
$$

即约 25% / 12.5% 的相对 gap。如果 margin 取得比 loss 本身还大（例如 0.02），hinge 会永远激活，模型会为了「让错误指令更差」而破坏正常行为。**margin 必须相对于当前 loss 尺度设置**，这是论文里值得写的一条工程经验。

### 12.5 不需要新数据的 CIR

`CIR-wrong` 只需要「另一条任务的指令」。两个已有数据集正好互为负样本：

- 笔场景 + 杯指令；
- 杯场景 + 笔指令。

因此 Phase 1 可以在**不采新数据**的情况下跑 CIR。它不能教模型「在混合场景里选对目标」，但可以先验证：**语言信号是否被重新接入动作生成**。

### 12.6 trust-region：为什么 CIR 需要一个正确行为锚

CIR 的 hinge 是**相对**的：它只要求 $L_w - L_c$ 超过 margin，并不要求 $L_c$ 本身保持不变。于是存在一条退化解：

$$
\text{把 } L_c \text{ 和 } L_w \text{ 一起变差，但让 } L_w \text{ 更差}.
$$

首轮 DIM-only 就出现了这种情况：正确指令的 $L_c$ 从 0.0293 降到 0.0251（训练集上更低），但正确指令的动作相对 9999 偏移了约 1.1–1.2%；真机上表现为抓取精度下降、混合场景中途改向。这不是语言能力提升，而是 DIM 学成了一个降低训练 loss 的全局偏置。

trust-region 项的作用：

- 用 $v_{\text{base}}$（gate=0）作为冻结参考，$v_{\text{DIM}}$ 必须贴近它；
- 梯度只回传到 DIM，不回传到 baseline；
- CIR 仍然可以让错误/空指令更差，但不能靠牺牲正确行为来做到；
- 训练和推理仍然用同一个 DIM，不增加第二个模型。

实现上，`Pi0.compute_velocity(..., dim_scale=0.0)` 给出 $v_{\text{base}}$，`dim_scale=1.0` 给出 $v_{\text{DIM}}$；两者用同一个 RNG，噪声、时间、图像增强完全一致。$\lambda_{\text{reg}}$ 建议从 5 开始，离线判据是正确指令的 $d_c$ 降到 0.2% 以下，同时 wrong-prompt gap 仍大于 0.002。

---

## 13. Instruction CFG：推理期的语言放大旋钮

训练时以概率 $p$ 把指令替换成空指令（prompt dropout），得到条件分支 $v_c$ 和无条件分支 $v_0$。推理时：

$$
v=v_0+w\,(v_c-v_0),\qquad w>1.
$$

- $w=1$ 等价于普通策略；
- $w>1$ 放大「有指令 vs 无指令」的方向；
- 代价是推理要跑两遍，延迟约翻倍；
- 它可以和 IGAR 叠加，但两者作用机制不同：IGAR 改注意力，CFG 改速度场。

CFG 的前提是模型已经学到「指令有影响」；如果模型完全失明，$v_c\approx v_0$，CFG 也救不回来。因此它应该放在 DIM+CIR 之后，作为**可选出厂旋钮**，而不是第一干预手段。

---

## 14. 数据闭环：反事实配对 + 拒绝示范 + 改写 + 颜色

Phase 1 只能证明「语言可以被重新接入」，不能证明「在混合场景里选对目标」。要真正落地，需要一小批反事实数据：

| 数据 | 场景 | 指令 | 作用 |
|---|---|---|---|
| 配对正样本 | 笔+筒+杯+盘同桌 | A/B 各录一条，同一初始摆位 | 语言成为唯一区分变量 |
| 拒绝样本 | 只有杯盘 / 只有笔筒 | 给相反指令，演示悬停/回位/不抓 | 教「不可满足 → 不动」，产生 deserved failure |
| 改写样本 | 同上 | 每条指令 3–5 个中文模板 | 防止背精确句子；评测用留出模板 |
| 颜色样本（可选） | 红/蓝杯、黑/白笔 | 指令带颜色 | 属性绑定，ICBench V1 |

关键采集要求：

1. 同一 scene 先录 A，复位物体，再录 B；两次初始摆位尽量一致；
2. 如果两个任务习惯用不同手臂，最好随机化用哪只手臂，避免模型学成「指令→手臂」；
3. 拒绝示范不要真的僵住，做 2–3 秒的悬停/回位；
4. 元数据加 `scene_id`、`pair_id`、`task_id`、`template_id`，方便 paired sampler 和评测分组；
5. 评测时用**留出改写模板**和**混合场景**，不要再用单场景+不可满足指令当唯一证据。

### 14.1 无需采数据的合成拒绝监督：hold target

真机反馈显示「混合场景选对目标」既受桌子空间限制，又受 9999 本身混合场景精度差的拖累；更现实、也更贴合应用的需求是：**指令不属于当前场景时，机器人拒绝行动（保持不动）**。

问题在于：训练数据里全是「正确指令 → 抓取」，没有任何「不动」示范；flow-matching 策略没有理由输出零动作。但「不动」在 delta 动作空间里是解析已知的：

- 手臂/头部动作维度是 delta，保持不动 ⇔ delta = 0；
- 夹爪维度是绝对动作，保持不动 ⇔ 目标 = 当前 `state`；
- 归一化到模型动作空间后得到 hold 目标 $a^{\text{hold}}(s)$。

利用 `negative_prompt_mapping` 已经提供的另一条任务指令 $\ell'$，可以在**不采新数据**的情况下构造拒绝样本 $(o, a^{\text{hold}}, \ell')$，并加入损失：

$$
\mathcal{L}_{\text{refuse}}
=\mathbb{E}\left[\left\lVert v_\theta(x_t,t,o,\ell')-u_t(a^{\text{hold}})\right\rVert^2\right].
$$

这样，每个现有帧同时提供：
- 正样本 $(o,a,\ell)$：正确指令 → 抓取；
- 拒绝样本 $(o,a^{\text{hold}},\ell')$：错误指令 → 保持不动。

构成完整的 2×2 反事实配对（杯场景/笔场景 × 正确指令/错误指令 → 抓取/hold）。语言成为决定「执行还是拒绝」的唯一变量，正好补上了数据因果性 $I(\ell;a\mid o)>0$。

**与 trust-region 的配合**：`loss_refuse` 在初始化时约 1.5，远大于 `loss_c` 的 0.01，因此 trust-region 权重需要从 5 提到 200 量级，否则 DIM 会通过全局偏置降低 refuse loss，从而带偏正确指令。trust-region 只约束正确指令，refuse loss 只约束错误指令，两者在语言条件下可以分离。

**评测**：单场景（杯+盘）+ 错误指令（笔→筒）→ 机器人应保持不动；换回正确指令 → 正常抓取。这个测试不需要把两个任务同时摆上桌，和训练分布一致，也避免「不可满足指令测的是 abstain 还是跟随」的混淆。

---

## 15. 更新后的实验矩阵与论文叙事

### 15.1 实验矩阵

| 编号 | 模型 | 数据 | 干预 | 目的 |
|---|---|---|---|---|
| A | 多任务 LoRA | 笔 + 杯 | 无 | 语言失明基线 |
| B | + IGAR | 笔 + 杯 | 推理时注意力重分配 | 注意力路径基线 |
| C | + Anchor | 笔 + 杯 | 输入表征锚定 | 表征路径基线 |
| D | + DIM | 笔 + 杯 | 直接条件通道 | 验证 H7 |
| E | + DIM + CIR | 笔 + 杯 | 直接通道 + 反事实排序 | 无新数据的最强修复 |
| F | + DIM + CIR + CFG | 笔 + 杯 | 加推理期放大 | 验证 H9 |
| G | + 混合场景配对 | 反事实数据 | DIM + CIR | 验证 H8 |
| H | + 拒绝示范 | 不可满足场景 | DIM + CIR | 测 abstain |
| I | + 改写/颜色 | 留出模板/颜色 | 全量 | 泛化与属性绑定 |
| J | + 合成拒绝监督 | 现有单场景 + 错误指令 → hold | DIM + trust-region + refusal loss | 无新数据实现 abstain |

统一指标：

- normal SR；
- LGS = SR(normal) − SR(contradiction)；
- 混合场景 prompt-swap 目标选择混淆矩阵；
- 动作分类器准确率（leave-one-out）；
- `Δaction`（同观测、不同指令）；
- wrong-prompt loss gap；
- abstain rate；
- 推理延迟。

### 15.2 论文叙事（更新版）

**旧叙事**：IGAR 是注意力问题，Anchor 是表征问题；比较两者谁更根本。

**新叙事**：

> 语言失明不是单纯的注意力问题，也不是单纯的表征问题。在 VLA 微调中，它首先是**数据因果识别**问题（指令在场景下冗余，$I(\ell;a\mid o)\approx0$），其次是**架构接口**问题（没有直接条件通道），最后才是**目标函数**问题（flow matching 不奖励使用语言）。

由此，本文的贡献可以写成四点：

1. 首次在双臂真机上系统测量 π0.5 在**双任务**设置下的语言失明，并给出「视觉捷径 + 低 loss + 极小参数变化」的机制证据；
2. 提出 **DIM**：不增加 token、不改变注意力结构，把 VLM 的语境化任务表征直接注入动作专家每一层的 adaRMS；
3. 提出 **CIR**：用正确/错误/空指令的配对排序损失，把「语言必须影响动作」变成可优化的目标；
4. 给出**反事实数据协议**（混合场景配对 + 拒绝示范 + 改写 + 颜色）和**修正后的评测协议**（同场景交换可执行指令，而不是单场景不可满足指令）。

IGAR 和 Anchor 的负结果不再是失败，而是机制证据：**只改注意力或只改输入表征，无法弥补数据里缺失的语言因果性和架构上缺失的直接通道。**

### 15.3 可以直接写进论文的「实现取舍」

1. DIM 只支持 π0.5（action expert 有 adaRMS）；π0 需要把语言向量拼到 action-time MLP 的输入里，本文未实现。
2. DIM 的任务池化使用 `task_token_len` 排除离散化 state；如果没有这个字段，退化为对整个文本流做 mean-pool。
3. 从随机初始化开始时，adaRMS Dense 为零会导致 gate 首步梯度为零；本文 Phase 1 从预训练 checkpoint 继续训练，因此不受影响。这一点应在实验设置里说明。
4. CIR 的 wrong 分支需要「另一条任务的指令」；两任务数据天然满足。更多任务时可以用随机负采样或 hardest-negative 采样。
5. CFG 会增加推理延迟；本文把它作为可选出厂旋钮，主表同时报告 w=1 与 w=1.5–3.0 的结果。
6. **首轮真机负面结果（DIM-only 2999）**：正确指令上的抓取精度下降；混合场景给杯指令时先执行笔任务、中途转向杯，最终放置失败。离线复核显示正确指令的 action shift 约 1.1–1.2%，而 `Lc` 从 0.0293 降到 0.0251，说明 CIR 的 hinge 只约束了相对 gap，DIM 学成了降低训练 loss 的全局偏置。这个结果应如实写进论文：**部分语言接地（partial grounding）如果与视觉先验冲突，可能比完全失明更危险**——它会制造犹豫/中途改向，反而降低任务成功率。修正方向是给 CIR 加 trust-region 正则 $\lambda_{\text{reg}}\lVert v_{\text{DIM}}-v_{\text{base}}\rVert^2$，先保证正确任务不被破坏，再推错误指令。

---

## 16. 一句话总结

**语言失明的根因不是「模型没看指令」这一件事，而是三层叠加：数据里指令是冗余变量（$I(\ell;a\mid o)\approx0$）、架构上语言只有一条可被绕过的 cross-attention 通路、目标函数只奖励拟合动作而不奖励使用语言。** 因此，IGAR（改注意力）和 Anchor（改输入表征）最多只能治标；DIM（直接条件通道）+ CIR（反事实排序损失）+ 反事实配对数据，才构成一个从数据、架构到目标的闭环。论文不需要证明某一个模块全面胜出，只需要在双臂真机上，用同场景交换指令的干净因果设计，回答：**语言失明到底是「没学到」「不会用」，还是「数据根本没要求它用」？**
