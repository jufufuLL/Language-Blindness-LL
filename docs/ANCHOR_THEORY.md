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

## 10. 一句话总结

**IGAR 是在推理的最后一刻"扳道岔"；Semantic Anchor 是在训练时把语言信号"搬到更靠近决策中心的位置"。** 你的论文不需要证明 Anchor 全面优于 IGAR，只需要在双臂真机上，用干净的因果设计和可复现的 LGS，回答一个 IGAR 没有回答的问题：**语言失明需要的究竟是"每次推理时提醒模型看指令"，还是"在表征层面让指令值得被看"？**
