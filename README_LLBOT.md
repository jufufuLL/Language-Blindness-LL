# LLbot π0.5 微调说明

本文档记录在 openpi 基础上为 **LLbot 机器人**接入 π0.5 微调所做的全部改动、当前训练配置、
SAM 算力中心（Slurm）的提交方式，以及实测结果与注意事项。

参考对象：旧项目 `VLA_old/openpi_cloud` 的 Haibot 接入方式；官方说明见 [README.md](README.md) 的 *Fine-tuning* 章节。

---

## 1. 机器人 / 数据集规格

| 项目 | 值 |
|------|-----|
| 机器人名称 | LLbot（旧机器人 Haibot 的升级款） |
| 状态维度 | 20 |
| 动作维度 | 20 |
| 相机 | `stereo_left_eye`、`stereo_right_eye`、`right_hand` |
| 数据帧率 | 15 FPS |
| 数据集格式 | LeRobot v2.1 |

**当前数据集 `datasets/bag1029`：**

| 项目 | 值 |
|------|-----|
| episodes / frames / tasks | 50 / 16 023 / 1 |
| 任务描述 | 把白色盒子上的黑色笔插入到左边的黑色笔筒里 |
| 图像分辨率 | 224×224（3 路视频，h264） |
| 单步 batch=16 时 1 epoch | ≈ 1000 步（batch=32 时 ≈ 500 步） |

**状态 / 动作 20 维布局（两臂关节从 0 开始编号）：**

| 索引 | 含义 |
|------|------|
| 0–7 | 左臂 `left_arm_joint_0` ~ `left_arm_joint_7` |
| 8–15 | 右臂 `right_arm_joint_0` ~ `right_arm_joint_7` |
| 16 | 左夹爪 `left_gripper` |
| 17 | 右夹爪 `right_gripper` |
| 18 | 头部 `head_pan` |
| 19 | 头部 `head_tilt` |

**图像 → 模型输入槽位映射**（π0.5 只支持 3 路图像）：

| 数据集相机 | 模型槽位 | 说明 |
|-----------|---------|------|
| `stereo_left_eye` | `base_0_rgb` | 双目左眼，第三人称主视角 |
| `stereo_right_eye` | `left_wrist_0_rgb` | 双目右眼 |
| `right_hand` | `right_wrist_0_rgb` | 右手相机 |

**动作 delta 掩码**：`make_bool_mask(8, 8, -1, -1, 2)`

- 左臂 8 关节、右臂 8 关节、头部 2 自由度 → **增量（delta）**
- 左夹爪、右夹爪 → **绝对值**

---

## 2. 代码改动

### 2.1 `src/openpi/policies/llbot_policy.py`（新增）

LLbot 的数据映射，训练与推理共用：

- `LLbotInputs`：把 LeRobot 数据（`images` / `state` / `actions` / `prompt`）转换成模型输入；
  - 校验相机集合只能是 `stereo_left_eye`、`stereo_right_eye`、`right_hand`；
  - 完成 3 路相机到 `base_0_rgb` / `left_wrist_0_rgb` / `right_wrist_0_rgb` 的映射；
  - 缺失相机时用零图填充，并在 `image_mask` 中置 `False`；
  - 图像统一转为 `HWC uint8`。
- `LLbotOutputs`：推理时把模型输出截断为前 20 维动作。
- `make_llbot_example()`：随机输入示例，可用于快速自测。

### 2.2 `src/openpi/training/config.py`

1. 新增导入 `import openpi.policies.llbot_policy as llbot_policy`。
2. 新增 `LeRobotLLbotDataConfig`（位于 `LeRobotAlohaDataConfig` 之后、`LeRobotLiberoDataConfig` 之前）：
   - `repack_transforms`：`observation.images.stereo_left_eye` / `stereo_right_eye` / `right_hand` →
     `images.stereo_left_eye` / `stereo_right_eye` / `right_hand`，`observation.state` → `state`，
     `action` → `actions`，`prompt` → `prompt`（配合 `prompt_from_task=True`）；
   - `action_sequence_keys = ("action",)`；
   - `data_transforms`：`LLbotInputs` / `LLbotOutputs` + `DeltaActions` / `AbsoluteActions`；
   - `delta_action_mask = make_bool_mask(8, 8, -1, -1, 2)`。
3. 新增两个训练配置，数据/统计量完全相同，只在"微调方式"上不同：

| 参数 | `pi05_llbot`（全量微调） | `pi05_llbot_lora`（LoRA 低显存） |
|------|------------------------|-------------------------------|
| `model` | `Pi0Config(pi05=True, action_horizon=10)` | 同上 + `paligemma_variant="gemma_2b_lora"`、`action_expert_variant="gemma_300m_lora"` |
| 可训练参数 | 全部（`freeze_filter` 默认 `nnx.Nothing`） | `freeze_filter` 由同款 LoRA `Pi0Config.get_freeze_filter()` 生成 |
| `data` | `LeRobotLLbotDataConfig(repo_id="bag1029", assets=AssetsConfig(asset_id="bag1029"))` | 同左 |
| `num_train_steps` | **10 000**（≈10 epoch） | **8 000**（batch 32 时 ≈16 epoch） |
| `batch_size` | **16**（单卡） | **32**（单卡） |
| `fsdp_devices` | **1** | **1**（要 2 卡则 `batch_size=64 + fsdp_devices=2`） |
| `lr_schedule` | warmup 1000，`peak_lr=5e-5`，`decay_lr=5e-5`（warmup 后恒定） | 同左 |
| `ema_decay` | `None`（关闭，见 §7.3 的主机内存限制） | `None`（LoRA 关闭 EMA） |
| `num_workers` | 4 | 4 |
| `log_interval` | 50 | 50 |
| `save_interval` / `keep_period` | **1000 / 2000** | **500 / 1000** |
| 预训练权重 | `gs://openpi-assets/checkpoints/pi05_base/params` | 同左 |

> `repo_id` 与 `asset_id` **必须一致**，否则训练时找不到归一化统计量。

**关于 LoRA 的语义（重要）**：openpi 的 `get_freeze_filter()` 只冻结 `llm.*` 中非 `*lora*` 的参数，
即 **SigLIP 视觉塔（~0.4B）和 action/time 投影层仍是全量更新**，因此：
- LoRA 配置并不是"纯 LoRA"，显存约 24–35GB，lr 不宜按纯 LoRA 放大很多（5e-5 → 最多 1e-4）；
- 若想连视觉塔一起冻结，需要额外加 `nnx_utils.PathRegex(".*img.*")`，但效果通常变差，不建议。

### 2.3 `src/openpi/training/data_loader.py`

官方实现只从 HuggingFace Hub 加载数据集。现在改为**优先读取本地** `openpi/datasets/<repo_id>`：

```python
local_path = pathlib.Path.cwd() / "datasets" / repo_id
root = str(local_path) if local_path.exists() else None
```

- 本地目录存在：直接离线加载，不发网络请求；
- 不存在：`root=None`，退回官方 HuggingFace Hub 逻辑。

> 该路径基于**当前工作目录**，因此训练/计算统计量时需在 `openpi/` 根目录执行（提交脚本里已 `cd` 到根目录）。

### 2.4 `src/openpi/shared/download.py`

基座权重与 assets 的默认下载位置从 `~/.cache/openpi` 改为**仓库内 `openpi/models/`**：

```python
_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
DEFAULT_CACHE_DIR = str(_REPO_ROOT / "models")
```

- 目录布局与 GCS 桶保持一致：`models/openpi-assets/checkpoints/...`
- 已存在的权重会被直接复用（`maybe_download` 命中即返回），**不会重复下载**；
- 仍可用环境变量 `OPENPI_DATA_HOME` 覆盖默认路径。

### 2.5 `.gitignore`

```gitignore
# 预训练权重缓存目录（openpi.shared.download 默认下载到此）
models/
datasets/
```

### 2.6 数据转换脚本 `data_collect/convert_bag_to_lerobot.py`

`CODEBASE_VERSION` 由 `"v1.0"` 修正为 `"v2.1"`（openpi 锁定的 LeRobot 要求 v2.x，否则抛
`BackwardCompatibilityError`）。

### 2.7 `jobs/train_llbot_1gpu.slurm`（新增）

单卡全量微调的 Slurm 提交脚本，用法见 §6.3。

---

## 3. 目录结构

```
LL_openpi_1014/
├── models/                                  # 预训练权重（已 gitignore）
│   └── openpi-assets/checkpoints/pi05_base/
│       ├── params/                          # π0.5 基座权重，约 12GB
│       └── assets/                          # 官方各机器人平台 stats（本任务不用）
├── datasets/                                # 本地数据集（已 gitignore）
│   └── bag1029/                             # 50 episodes / 16023 帧
├── assets/                                  # 归一化统计量（训练/算 stats 时生成）
│   ├── pi05_llbot/bag1029/norm_stats.json
│   └── pi05_llbot_lora/bag1029/norm_stats.json      # 与上一份内容相同
├── checkpoints/                             # 训练输出（已 gitignore）
│   └── pi05_llbot/llbot_ft_bag1029/<step>/
├── jobs/train_llbot_1gpu.slurm              # Slurm 提交脚本
├── logs/                                    # Slurm 日志（train_%j.out / .err）
└── src/openpi/
    ├── policies/llbot_policy.py             # 新增
    ├── shared/download.py                   # 修改：默认缓存目录
    └── training/
        ├── config.py                        # 修改：LLbot 数据配置 + 两个训练配置
        └── data_loader.py                   # 修改：本地数据集加载
```

---

## 4. 环境准备

### 4.1 Python 依赖

```bash
cd /public/home/samdingbc005/projects/LL_project/LL_openpi_1014
uv sync          # 或直接使用已建好的 .venv，以下命令都用 .venv/bin/python
```

> 国内网络提示：清华 PyPI 镜像对 uv 会返回 403，可用阿里云镜像：
> `UV_DEFAULT_INDEX="https://mirrors.aliyun.com/pypi/simple/" uv sync`

### 4.2 FFmpeg / torchcodec（必须做，否则读不了视频数据）

LeRobot 默认用 `torchcodec` 解码 mp4，而集群**没有 ffmpeg、也没有对应 module**
（`module avail` 只能看到 cuda、openmpi 等）。缺库时报：

```
RuntimeError: Could not load libtorchcodec.
FFmpeg version 7: libavutil.so.59: cannot open shared object file
```

解决：用 micromamba 装一份 ffmpeg 7（提供 `libavutil.so.59` 等共享库），训练时通过
`LD_LIBRARY_PATH` 指向它：

```bash
micromamba create -n ffmpeg7 -c conda-forge "ffmpeg=7" -y

# 每次运行前（或写进 sbatch 脚本里）：
export LD_LIBRARY_PATH=/public/home/samdingbc005/.local/share/mamba/envs/ffmpeg7/lib:$LD_LIBRARY_PATH
```

验证：

```bash
.venv/bin/python -c "
from torchcodec.decoders import VideoDecoder
d = VideoDecoder('datasets/bag1029/videos/chunk-000/observation.images.stereo_left_eye/episode_000000.mp4')
print(d.metadata.num_frames, d.metadata.average_fps)
"
# 期望：316 14.999...
```

---

## 5. 数据集与归一化统计量

### 5.1 准备数据集

1. 把采集的 bag 转成 LeRobot v2.1（输出在 `data_collect/bags/converted/<集合名>`）。
2. 放到（或软链到）`datasets/<集合名>`：

```bash
ln -sfn /path/to/converted/<集合名> datasets/<集合名>
```

3. `config.py` 里两个配置的 `repo_id` 与 `AssetsConfig.asset_id` 都改成同一个名字（当前是 `bag1029`）。

### 5.2 计算统计量（每个配置名一份）

```bash
cd /public/home/samdingbc005/projects/LL_project/LL_openpi_1014
export LD_LIBRARY_PATH=/public/home/samdingbc005/.local/share/mamba/envs/ffmpeg7/lib:$LD_LIBRARY_PATH
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python scripts/compute_norm_stats.py --config-name pi05_llbot_lora
```

输出：`assets/pi05_llbot/bag1029/norm_stats.json`（bag1029 数据实测耗时约 **11 分钟**，1001 个 batch）。

LoRA 配置的目录名不同（`assets/<config.name>/<repo_id>`），数据没变时**直接复制即可**，不必重算：

```bash
mkdir -p assets/pi05_llbot_lora && cp -r assets/pi05_llbot/bag1029 assets/pi05_llbot_lora/
```

### 5.3 什么时候需要重算统计量

统计量只与**数据本身**有关，改训练超参不需要重算：

| 改动 | 是否重算 |
|---|---|
| `num_train_steps` / `batch_size` / lr / `ema_decay` / `fsdp_devices` / 保存间隔 | ❌ 不用 |
| 数据集内容（增删 episode、重新转换、换 bag） | ✅ 必须 |
| `repo_id` / `asset_id` | ✅ 必须（路径跟随变化） |
| `use_delta_joint_actions`、delta 掩码、`action_sequence_keys` | ✅ 必须（会改变 actions 分布） |
| `action_horizon`（如 10→16） | ⚠️ 建议重算 |
| 只新建配置名 | ❌ 复制目录即可 |

> 每个 checkpoint 内也会保存一份 `assets/<asset_id>`，推理端从 ckpt 里读取，避免训练/推理口径不一致。

---

## 6. SAM 算力中心（Slurm）使用与训练

### 6.1 集群资源现状

- 登录节点：`mgt`（**没有 GPU**，`nvidia-smi` 不存在，只用于提交/看日志/改代码）。
- 分区：`cpup`（cn1，64 核）、`bignodep`（pan，1TB）、**`a800p`（gn1、gn2，GPU）**。
- `a800p`：2 节点 × 4 张 **NVIDIA A800 80GB PCIe** = 8 张，每节点 64 核 / 255GB 内存，不限时长。
- **账户配额（关键）**：`cpu=10`、`mem=100G`、`gres/gpu=1`。申请超过 10 核或 100G 会一直
  `PENDING (AssocGrpCpuLimit)`，永远不会被调度。

常用查询：

```bash
sinfo -o "%P|%n|%G|%m|%t|%C"                 # 分区/节点/GPU/内存/状态/CPU
squeue -o "%i|%u|%P|%T|%b|%M|%N"            # 作业与每作业 GPU 数
scontrol show node gn1 | tr ' ' '\n' | grep -E "^(State|CfgTRES|AllocTRES)="   # 空闲卡=配置-已分配
scontrol show partition a800p | tr ' ' '\n' | grep -E "^(TRES|MaxTime)"
squeue -u "$USER" -o "%i %T %M %L %N"       # 自己的作业 + 剩余时间
```

### 6.2 需要满足的约束（提交前自查）

| 约束 | 本仓库取值 |
|---|---|
| `batch_size` 必须能被卡数整除（`train.py` 校验） | 单卡：任意；2 卡需偶数 |
| `fsdp_devices` 必须与申请的卡数匹配（否则 `make_mesh` 抛错） | 单卡 = 1 |
| CPU ≤ 10、内存 ≤ 100G | 脚本用 10 / 90G |
| 必须在仓库根目录运行（`data_loader` 依赖 `cwd`） | 脚本内已 `cd` |
| 数据视频解码需要 FFmpeg 共享库 | 脚本内已导出 `LD_LIBRARY_PATH` |

### 6.3 提交训练作业

```bash
cd /public/home/samdingbc005/projects/LL_project/LL_openpi_1014
mkdir -p logs

# 先验证能不能排上（不占资源）
sbatch --test-only jobs/train_llbot_1gpu.slurm

# 正式提交
sbatch jobs/train_llbot_lora_1gpu.slurm
```

`jobs/train_llbot_1gpu.slurm` 摘要：

```bash
#SBATCH --partition=a800p
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10     # 账户上限
#SBATCH --mem=90G              # 账户上限 100G
#SBATCH --time=12:00:00
export LD_LIBRARY_PATH=~/.../envs/ffmpeg7/lib:$LD_LIBRARY_PATH
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95
.venv/bin/python scripts/train.py pi05_llbot --exp-name=llbot_ft_bag1029 --overwrite --no-wandb-enabled
```

LoRA 版本只需把最后一行换成：

```bash
.venv/bin/python scripts/train.py pi05_llbot_lora --exp-name=llbot_lora_bag1029 --overwrite --no-wandb-enabled
```

---

## 7. 训练监控与实测结果

### 7.1 日志分工

| 文件 | 内容 |
|---|---|
| `logs/train_<jobid>.out` | `nvidia-smi` 输出 + **每 `log_interval` 步的指标**：`Step N: grad_norm=..., loss=..., param_norm=...` |
| `logs/train_<jobid>.err` | 初始化日志、tqdm 进度（`Progress on: X/10000 rate:Y remaining:Z`）、JAX/orbax 提示 |

```bash
tail -f logs/train_<jobid>.out       # loss 曲线
tail -f logs/train_<jobid>.err       # 进度 + 预计剩余时间
ls -lt checkpoints/pi05_llbot/llbot_ft_bag1029/    # ckpt 出现情况
```

启动时正常会看到：`Loaded norm stats from ...`、`Loading local dataset: ...`、
`Initialized data loader: images (16,224,224,3)×3`、`Initialized train state`。

### 7.2 单卡全量微调实测（bag1029，2026-10-30，job 363）

| 项目 | 实测值 |
|---|---|
| GPU | NVIDIA A800 80GB PCIe（81920 MiB） |
| 显存 | XLA 按 0.95 预分配 ≈ 77.5GB；XLA 日志峰值临时显存 64.67GiB，**未 OOM** |
| GPU 利用率 / 功耗 | 100% / ~298W / 57℃ |
| 速度 | **2.1 s/step**（batch 16，含 3 路 224×224 视频解码） |
| 10000 步预计总时长 | **约 5h40m–6h**（含启动编译与 ckpt 落盘） |
| 每 epoch | 1 000 步 ≈ 35 分钟 |
| loss | 0.5080(0) → 0.3087(50) → 0.1959(100) → 0.0848(150) → 0.0451(800) → 0.0575(1000)，grad_norm 5.90 → 0.40 |
| 结果 | step 1000 存盘阶段被 `OUT_OF_MEMORY` 杀掉（**主机内存**，MaxRSS≈89.95GiB 打满 90G 配额），见 §7.3 |

> 注意：早先若申请 16 核 / 128G 会因账户配额一直 `PENDING (AssocGrpCpuLimit)`，
> 必须 ≤10 核、≤100G（脚本已改好）。

### 7.3 checkpoint 存盘会导致**主机内存** OOM（重要）

job 363 的实际死亡过程（`logs/train_363.err`）：

```
14:40:57  到达 step 1000，触发存盘
14:40:58  Started async saving checkpoint to .../1000
14:45:06  blocking_bytes_per_sec: 51.6 MiB/s (total 12.5 GiB)   ← params 12.5G
14:45:06  blocking_bytes_per_sec: 154.7 MiB/s (total 37.5 GiB)  ← train_state（Adam m/v + EMA 副本）
14:45:29  error: Detected 1 oom_kill event ...  (sacct: OUT_OF_ME+)
```

- orbax 存盘会先把参数/优化器状态**搬到主机内存**再写盘；这次一次性要搬 **≈50GiB**
  （`params 12.5G` + `Adam m/v 25G` + `EMA 12.5G`），加上 dataloader 与编译占用就打满 90G 配额；
- `/public` 写入带宽只有 51–155 MiB/s，单次存盘耗时 **4 分钟**，期间一直占着这块内存；
- 被 kill 后留下 `1000.orbax-checkpoint-tmp-0/`（12GB，**没有 `commit_success`，不可用于续训**），需要手动删除。

对应的修复（已生效并经过实测，见 §7.4）：

| 措施 | 效果 |
|---|---|
| `ema_decay=None`（全量配置） | 待写数组 50G → **37.5G**（省掉 EMA 的 12.5G 副本），这是决定 OOM 与否的关键项 |
| `#SBATCH --mem=100G`（账户上限） | 从 90G 提高到 100G（**注意：MaxRSS 卡在 90G 被杀，只说明"需求 ≥90G"，不是"刚好需要 90G"**） |
| 删除残缺的 `1000.orbax-checkpoint-tmp-0` | 避免误当可用 ckpt |

> 记录：`sacct` 的 `MaxRSS` 在"活着"和"被杀"的作业里都显示 ≈99.9 GiB
> （因为写 `/public` 的 **page cache 会被填到上限**，而 cache 是可回收的），所以
> **不能用 MaxRSS 判断余量**，唯一可靠信号是"作业完成 / 被 OOM kill"。

- 全量微调每份 ckpt ≈ **37GB**（params 12.5G + Adam m/v 25G；关闭 EMA 后不再有第三份 12.5G）；
  `save_interval=1000`、`keep_period=2000` → 保留 2000/4000/6000/8000/10000 共 5 份 ≈ 185GB。
- LoRA 每份 ≈ 15GB；`save_interval=500`、`keep_period=1000`。
- `/public` 有 171T 可用，空间不是问题；需要备份时打包后放 `/NAS_backup/<user>`。

### 7.4 存盘内存对照实验（2026-10-30，`--mem=100G`，60 步 + 50/59 两次存盘）

| 作业 | EMA | `num_workers` | 结果 | 说明 |
|---|---|---|---|---|
| 369 | **0.999** | 4 | ❌ `OUT_OF_ME+`（7 分 14 秒） | 第二次存盘后被杀；不可行 |
| 370 | `None` | 4 | ✅ `COMPLETED`（7 分 37 秒） | 两次存盘均通过，单步 2.1s |
| 371 | `None` | **2** | ✅ `COMPLETED`（6 分 48 秒） | 内存无改善，单步反而 2.3s |

结论（据此定案）：

1. **`ema_decay` 必须是 `None`** —— 开 EMA 在 100G 下必被杀（实测）；
2. **`num_workers` 保持 4** —— 降到 2 对主机内存没有帮助，只让训练变慢；
3. **`--mem=100G`** + `save_interval=1000` 的组合已验证可连续完成多次存盘；
4. 若未来仍遇到 `OUT_OF_ME+`，有效手段依次是：
   改 `save_state` 只存 `params`（不存 `train_state`，代价是失去 `--resume`）→
   找管理员提高 `mem` 配额 → 改用 LoRA（ckpt 只有约 15GB）。

补充实测（job 375，正式训练，存盘前）：主机 `MaxRSS ≈ 23.7 GiB` 是进程常驻基线；
存盘时再叠加待写数组 37.5G ≈ **61G 匿名内存**，离 100G 还有约 39G 余量，
与"370/371 能连续完成存盘"一致。上次"常驻 ~40G"的推测偏高，这里以实测为准。

---

## 8. 中断、续训与提前停止

```bash
scancel <jobid>            # 停止（已保存的 ckpt 保留）
```

续训：把脚本最后一行的 `--overwrite` 改成 `--resume` 再提交（`lr` 为恒定段，调大
`num_train_steps` 即可继续，不用改 `decay_steps`、不用重算统计量）：

```bash
sed -i 's/--overwrite/--resume/' jobs/train_llbot_1gpu.slurm
sbatch jobs/train_llbot_1gpu.slurm
```

> 若在第一个 ckpt（step 1000，约 35 分钟）之前挂掉，只能从头开始。
> LoRA 与全量配置的 ckpt **参数树不同，不能互相 resume / 混用**。

提前停止的判据：loss 在 1–2 个 epoch 内不再下降（例如 3000 步与 4000 步几乎相同），
就用已有 ckpt 做实机对比；50 条单任务数据 10 epoch 已偏多，**通常 4000–6000 的 ckpt 比 10000 更好**。

---

## 9. 推理与部署

推理**单卡即可**（约 8–10GB 显存）。训练用几张卡、是否 FSDP 都不影响推理：
checkpoint 里保存的是完整参数，`restore_params` 会按当前机器的可见卡重新复制。

### 9.1 WebSocket 常驻推理服务（与工控机联网推理，推荐）

服务端用 `jobs/serve_llbot.slurm`（常驻、监听 `0.0.0.0:8000`）：

```bash
cd /public/home/samdingbc005/projects/LL_project/LL_openpi_1014
mkdir -p logs
sbatch jobs/serve_llbot.slurm          # 脚本内可改 CKPT_DIR 选 2000/4000/6000/8000/9999
squeue -u "$USER" -o "%i %j %T %M %N"
tail -f logs/serve_<作业号>.out         # 开头会打印 Host 与节点 IP
tail -f logs/serve_<作业号>.err         # 就绪标志：Creating server ... / server listening on 0.0.0.0:8000
```

- 服务跑在**计算节点**（如 gn2 = `192.168.10.5`，gn1 = `192.168.10.4`），登录节点 `mgt`
  （172.25.4.115 / 192.168.10.1）只是跳板，**不能连 mgt:8000**；
- **参数顺序坑**：`serve_policy.py` 用 tyro，顶层参数作用域是"其前面的子命令"，所以

  ```bash
  # ✅ 正确：--port 在子命令之前
  serve_policy.py --port 8000 policy:checkpoint --policy.config=... --policy.dir=...
  # ❌ 错误：会报 Unrecognized options: --port
  serve_policy.py policy:checkpoint --policy.config=... --policy.dir=... --port 8000
  ```

客户端（工控机，系统 python + ROS）：

```bash
python3 llbot_client/llbot_offline_deploy.py \
  --prompt "把白色盒子上的黑色笔插入到左边的黑色笔筒里" \
  --ws-host 192.168.10.5 --ws-port 8000 \
  --frames 50 --control-hz 10        # 先 dry-run，确认后加 --move
```

工控机若连不通节点内网，用 SSH 隧道：`ssh -N -L 8000:192.168.10.5:8000 <user>@172.25.4.115`，
然后客户端 `--ws-host 127.0.0.1`。

实测（job 429，ckpt 9999，A800 80GB PCIe）：加载模型约 2.5 分钟（读 6.2GiB 参数 15 秒），
首次 `infer` 19.5 秒（JIT 编译），之后 **77–80 ms/次**，返回 `(10, 20)` 的动作块。

服务器侧自测（不用等工控机）：

```bash
.venv/bin/python - <<'PY'
import numpy as np
from openpi_client import websocket_client_policy as w
p = w.WebsocketClientPolicy(host="192.168.10.5", port=8000)   # 换成日志里的 IP
obs = {"state": np.zeros(20, np.float32),
       "images": {k: np.random.randint(0, 256, size=(224,224,3)).astype(np.uint8)
                  for k in ("stereo_left_eye","stereo_right_eye","right_hand")},
       "prompt": "把白色盒子上的黑色笔插入到左边的黑色笔筒里"}
print(np.asarray(p.infer(obs)["actions"]).shape)     # 期望 (10, 20)
PY
```

> 注意客户端方法是 `infer(obs) -> dict`（不是 `sample_actions`），图像要求 HWC uint8。

### 9.2 单次/临时推理

```bash
srun -p a800p --gres=gpu:1 --cpus-per-task=10 --mem=100G -t 04:00:00 --pty bash
cd /public/home/samdingbc005/projects/LL_project/LL_openpi_1014
CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/serve_policy.py --port 8000 policy:checkpoint \
    --policy.config=pi05_llbot \
    --policy.dir=checkpoints/pi05_llbot/llbot_ft_bag1029/<step>
```

### 9.3 停止服务（用完必做）

服务是 Slurm 作业的前台进程，**`scancel` 掉作业 = 进程终止 = 8000 端口释放**。

```bash
cd /public/home/samdingbc005/projects/LL_project/LL_openpi_1014

# ① 找作业号（服务作业名固定是 pi05_llbot_serve）
squeue -u "$USER" -o "%i %j %T %M %L %N"

# ② 关掉
scancel <作业号>            # 例如 scancel 429

# ③ 确认（队列应无输出；sacct 应为 CANCELLED）
squeue -u "$USER"
sacct -j <作业号> -o JobID,JobName,State,ExitCode,Elapsed
```

确认端口确实不再监听（从登录节点测，应报 `Connection refused`）：

```bash
.venv/bin/python - <<'PY'
import socket
s = socket.socket(); s.settimeout(3)
try:
    s.connect(("<节点IP，如 192.168.10.5>", 8000)); print("还在监听 ❌")
except Exception as e:
    print("已关闭 ✅", e)
PY
```

日志最后会停在最后一次 `Connection ... closed`，不再出现新的 `opened`（`tail -3 logs/serve_<作业号>.err`）。

**不同启动方式的关闭方法：**

| 场景 | 关闭方式 |
|---|---|
| `sbatch jobs/serve_llbot.slurm`（常驻，推荐） | `scancel <作业号>` |
| `srun ... --pty bash` 里手敲的 `serve_policy.py` | 该终端 `Ctrl+C` 后 `exit`；进程不退则 `scancel <srun 作业号>` |
| 换 checkpoint 重新服务 | `scancel` → 改脚本里的 `CKPT_DIR` → 重新 `sbatch` |
| 忘了作业号 | `squeue -u "$USER"` 或 `sacct -u "$USER" --starttime today -o JobID,JobName,State` |
| 完全不管 | `--time=24:00:00` 到点 Slurm 自动杀掉 |

注意事项：

- 关掉后 GPU 立即归还集群（本账户只有 1 卡配额，之后才能提交训练/其他 GPU 作业）；
- 正在连接的工控机会收到 WebSocket 断开（`ConnectionClosed`），`llbot_offline_deploy.py`
  会打印连接错误退出，不会卡死；重连需要服务端重新拉起；
- `scancel` 先 SIGTERM、超时再 SIGKILL；服务不写盘，直接杀不会损坏任何 checkpoint。

### 9.4 推理相关通用注意

- `--policy.config` 必须与训练时**同名**（模型结构/transforms 要一致）；
- 归一化统计量从 ckpt 内的 `assets/<asset_id>` 读取；
- 部署到机器人只需拷贝 `params/` + `assets/` 两个子目录（约 6GB），`train_state/` 是优化器状态，不用带；
- 若想用两张卡做并发服务，起两个进程、不同 `--port` + 不同 `CUDA_VISIBLE_DEVICES`，
  单次推理不会因为多卡变快；
- 推理端 `state` 需为 20 维，图像 key 用 `stereo_left_eye` / `stereo_right_eye` / `right_hand`，
  第 18/19 维（头部）喂 0 以与训练分布一致。

---

## 10. 注意事项 / 常见问题

1. **必须在仓库根目录运行**：`data_loader.py` 的本地查找基于 `Path.cwd()`。
2. **`repo_id` 与 `asset_id` 一致**：否则 `Normalization stats file not found`。
3. **头部状态**：采集中没有头部 state 话题，转换脚本将 `state[18:20]` 置 0；
   `std=0` 的维度经归一化（分母 `+1e-6`）后为常数，不会产生 NaN。
4. **`discrete_state_input`**：当前沿用默认值（True，与官方 `pi05_full_droid_finetune` 一致）。
   若训练异常，可尝试 `Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False)`
   （官方 `pi05_libero` 写法）。
5. **权重位置**：如需恢复官方默认缓存路径，设置 `OPENPI_DATA_HOME=~/.cache/openpi`。
6. **作业一直 PENDING**：
   - `Reason=AssocGrpCpuLimit` → CPU/内存超配额（≤10 核 / ≤100G）；
   - `Reason=Resources` → 节点暂时没空卡，看 `sinfo` 或等同事作业结束；
   - `scontrol show job <id>` 看 `Reason` 是唯一准确判断方式。
7. **OOM 有两种，先分清**：
   - **主机内存 OOM**（`sacct` 显示 `OUT_OF_ME+`、`.err` 末尾 `error: Detected 1 oom_kill event`）：
     发生在**存 checkpoint** 时，orbax 把参数/优化器状态搬到主机内存；对策见 §7.3
     （关 EMA、`--mem=100G`、放大 `save_interval`）。
   - **显存 OOM**（JAX 报 `RESOURCE_EXHAUSTED` / `Out of memory while trying to allocate`）：
     全量微调 80GB 卡 `batch_size=16` 正常；换成 40GB 卡需 `batch_size=8`；
     不要盲目把 batch 提到 24/32（当前 80GB 已用到约 65–77GB）；要更大 batch 只能上 2 卡
     （`fsdp_devices=2` + `batch_size=32/64`，且账户只给 1 卡，需向管理员申请）。
8. **`libtorchcodec` 加载失败** → 忘记 `LD_LIBRARY_PATH`（见 §4.2）。
9. **日志里 `rocm/tpu backend 无法初始化`**、`Failed to get flag value EXPERIMENTAL_ORBAX...`
   属正常提示，可忽略。
10. **`Step N:` 指标在 `.out`，进度条在 `.err`**，别只看一个文件。
11. **归一化统计量不必随超参变化重算**（详见 §5.3）。
12. **单任务小数据容易过拟合**：始终保留中间 ckpt 并按实机效果选，而不是只取最后一个。
