# LLbot 真机部署客户端

把训练好的 π0.5 模型部署到工控机（双臂 + 头部 + 双夹爪），支持**远程 WebSocket 推理**（推荐）与**本机本地推理**两种方式。

文件：[llbot_offline_deploy.py](./llbot_offline_deploy.py)

**当前部署配置（与 SAM 算力中心训练结果对齐）：**

| 项 | 值 |
|---|---|
| 训练配置名 `--config-name` | **`pi05_llbot`**（全量微调；低显存备选为 `pi05_llbot_lora`） |
| checkpoint | `checkpoints/pi05_llbot/llbot_ft_bag1029/{2000,4000,6000,8000,9999}`（JAX/Orbax 格式） |
| 数据集 / 任务 | `bag1029`（50 episodes / 16023 帧 / 单任务） |
| 任务指令 prompt | **`把白色盒子上的黑色笔插入到左边的黑色笔筒里`**（必须与训练时的 task 一致） |
| 推理服务 | `scripts/serve_policy.py`，监听 `0.0.0.0:8000`（Slurm 作业 `jobs/serve_llbot.slurm`） |
| 实测延迟 | 首次 `infer` 约 19.5s（JIT 编译），之后 **77–80 ms/次**，返回 `(10, 20)` 动作块 |

---

## 1. 与训练侧严格对齐

客户端完全按 `src/openpi/policies/llbot_policy.py` 与 `convert_bag_to_lerobot.py` 实现，接口定义如下：

### observation.state / action：20 维

| 维度 | 索引 | 来源 / 说明 |
|------|------|-------------|
| 左臂关节 | 0–7 | `/joint_states` 的 `joint_la0`~`joint_la7` |
| 右臂关节 | 8–15 | `/joint_states` 的 `joint_ra0`~`joint_ra7` |
| 左夹爪 | 16 | `/left_gripper/joint_states` 的 `joint_lf`，归一化 0~1（0=张开，1=闭合） |
| 右夹爪 | 17 | `/right_gripper/joint_states` 的 `joint_rf`，归一化 0~1 |
| head_pan | 18 | **无 state 话题 → 恒填 0**（与转换脚本一致） |
| head_tilt | 19 | **无 state 话题 → 恒填 0** |

- 动作 → 状态用**增量(delta)**：双臂 16 维 + 头部 2 维（`make_bool_mask(8,8,-1,-1,2)`）
- 左右夹爪用**绝对值**
- `/joint_states` 里的关节顺序是乱的，客户端按名字重排为 `la0..la7, ra0..ra7`（缺名会直接报错，避免静默出错）
- 归一化统计量（mean/std/q01/q99）由**服务端从 checkpoint 内的 `assets/bag1029` 读取**，客户端不需要也不应该自己算

### 图像：3 路（键名必须与 policy 一致）

| 键名 | 话题 | 说明 |
|------|------|------|
| `stereo_left_eye` | `/stereo/left_eye/image_raw` | 双目左目 → `base_0_rgb` |
| `stereo_right_eye` | `/stereo/right_eye/image_raw` | 双目右目 → `left_wrist_0_rgb` |
| `right_hand` | `/right_hand/right_hand/color/image_raw` | 右手相机 → `right_wrist_0_rgb` |

> **图像预处理**：按训练转换脚本，把图像**直接拉伸到 224×224 RGB**（不做 letterbox）。模型内部还会 `resize_with_pad`，输入已是 224 时为不变换，从而与训练分布一致。走 WebSocket 时发给服务端的是 **HWC uint8** 数组。

### 命令话题（下发）

| 话题 | 类型 | 内容 |
|------|------|------|
| `/dual_arm_forward_position_controller/commands` | `std_msgs/Float64MultiArray` | 双臂 16 维目标位置（弧度） |
| `/head_forward_position_controller/commands` | `std_msgs/Float64MultiArray` | 头部 2 维（裁剪到 `[-1.57,-0.2]~[1.57,0.35]`） |
| `/left_gripper/gripper_command` | `unix_msgs/GripperCommand` | `mode='parallel'`, `name=['gripper_left']`, `position∈[0,1]` |
| `/right_gripper/gripper_command` | `unix_msgs/GripperCommand` | `mode='parallel'`, `name=['gripper_right']`, `position∈[0,1]` |

夹爪消息的 `mode / name / velocity(1.0) / effort(0.5)` 与采集时遥操作下发的一致（已核对采集 bag 原始消息）。

---

## 2. 环境准备

### 2.1 工控机（客户端，aarch64 + ROS）

```bash
source /opt/ros/humble/setup.bash
source /home/unix_ai/work/controller/install/setup.bash
export ROS_DOMAIN_ID=53
export ROS_LOCALHOST_ONLY=0
export FASTRTPS_DEFAULT_PROFILES_FILE=/home/unix_ai/config/fastdds_no_shm.xml
```

工控机上**只装纯 Python 的 `openpi_client`**，不要装 openpi/jax/torch：

```bash
pip3 install --user "numpy>=1.22.4,<2" msgpack websockets pillow dm-tree
pip3 install --user /home/unix_ai/userdata/VLA/LL_openpi_1014/packages/openpi-client

# 验证：应打印 client env OK
python3 -c "import rclpy, cv_bridge, openpi_client; from unix_msgs.msg import GripperCommand; print('client env OK')"
```

> 运行客户端时**不要 activate 任何 venv**。rclpy/unix_msgs 按 Python 3.10 编译，3.11 venv 下会 ImportError。
> 若提示无 pip3：`sudo apt install python3-pip`。

### 2.2 服务器（推理服务端，x86_64 + NVIDIA GPU）

**先分清两个地址（最容易搞混）：**

| 地址 | 是什么 | 有 GPU？ | 跑推理服务？ |
|---|---|---|---|
| `172.25.4.115`（也写作 `samdingbc005@172.25.4.115`） | **登录节点 `mgt`**，你 SSH 进来看到的就是它 | ❌ 无 GPU | ❌ 规范禁止，`mgt:8000` 连不上 |
| `192.168.10.4` | 计算节点 `gn1`（集群内网） | ✅ 4×A800 | ✅ 服务实际跑在这里 |
| `192.168.10.5` | 计算节点 `gn2`（集群内网） | ✅ 4×A800 | ✅ 也可能跑在这里 |

推论：**"服务器 IP"指作业所在的计算节点内网 IP，不是 172.25.4.115**。每次提交后节点可能变化，用
`squeue -u "$USER" -o "%N"` 或服务日志第一行（`Job: ... Host: gn1 IP: 192.168.10.4`）确认。
`172.25.4.115` 只是 SSH 跳板，用于提交作业/看日志/做端口转发。

本仓库即服务端工程，已有 `.venv`（`uv sync`）。推理只需要 openpi 本体，不需要 ffmpeg 环境变量
（那是训练时 `torchcodec` 解码视频才要）：

```bash
cd /public/home/samdingbc005/projects/LL_project/LL_openpi_1014
ls checkpoints/pi05_llbot/llbot_ft_bag1029/               # 2000 4000 6000 8000 9999
```

---

## 3. 启动机器人（话题检查）

确保以下话题有数据（相机由操作者手动启动）：

```bash
ros2 topic hz /joint_states
ros2 topic hz /left_gripper/joint_states
ros2 topic hz /right_gripper/joint_states
ros2 topic hz /stereo/left_eye/image_raw
ros2 topic hz /stereo/right_eye/image_raw
ros2 topic hz /right_hand/right_hand/color/image_raw
```

---

## 4. 运行部署

> 强烈建议先 **dry-run**（不加 `--move`）确认观测/推理正常，再真机运动。

### 方式 A：远程 WebSocket 推理（推荐，模型在 SAM 集群）

#### A-1 服务端（SAM 算力中心，提交 Slurm 作业）

```bash
cd /public/home/samdingbc005/projects/LL_project/LL_openpi_1014
mkdir -p logs
sbatch jobs/serve_llbot.slurm          # 脚本内 CKPT_DIR 可选 2000/4000/6000/8000/9999
squeue -u "$USER" -o "%i %j %T %M %N"
```

脚本会打印节点与 IP，例如：

```
Job: 429  Host: gn2  IP: 192.168.10.5
Checkpoint: checkpoints/pi05_llbot/llbot_ft_bag1029/9999
```

就绪标志（`logs/serve_<作业号>.err`）：

```
Loaded norm stats from .../9999/assets/bag1029
Creating server (host: gn2, ip: 192.168.10.5)
server listening on 0.0.0.0:8000
```

> 服务跑在**计算节点**（gn1 = `192.168.10.4`，gn2 = `192.168.10.5`），
> 而 `172.25.4.115` 是登录节点 `mgt`（SSH 入口，无 GPU，也不允许跑推理）。
> 实测：只有作业所在节点上 8000 端口是通的，`172.25.4.115:8000` 和空闲节点都是 `Connection refused`。

服务端启动命令里的参数顺序有坑（`serve_policy.py` 用 tyro，顶层参数作用于其前面的子命令）：

```bash
# ✅ 正确
serve_policy.py --port 8000 policy:checkpoint --policy.config=pi05_llbot --policy.dir=...
# ❌ 会报 Unrecognized options: --port
serve_policy.py policy:checkpoint --policy.config=... --policy.dir=... --port 8000
```

#### A-2 客户端（工控机）

**第一步：确认服务在哪台机器上**（在服务器上执行）：

```bash
squeue -u "$USER" -o "%i %j %T %N"     # 例：438 pi05_llbot_serve RUNNING gn1
```

| `%N` | `--ws-host` 填 |
|---|---|
| `gn1` | `192.168.10.4` |
| `gn2` | `192.168.10.5` |

**第二步：在工控机上先测通再跑**（不要连 `172.25.4.115`，那是登录节点）：

```bash
# 直连测试；若报 Connection refused / 超时，说明工控机不在集群内网 → 走下面的 SSH 隧道
python3 -c "import socket,sys; s=socket.socket(); s.settimeout(3); \
print(s.connect_ex(('192.168.10.4',8000)))"      # 0 表示通
```

**第三步：运行客户端**

```bash
cd /home/unix_ai/userdata/VLA/LL_openpi_1014
source /opt/ros/humble/setup.bash
source /home/unix_ai/work/controller/install/setup.bash

# 1) 只推理不运动（dry-run）
python3 llbot_client/llbot_offline_deploy.py \
  --prompt "把白色盒子上的黑色笔插入到左边的黑色笔筒里" \
  --ws-host 192.168.10.4 --ws-port 8000 \
  --frames 50 --control-hz 10

# 2) 确认日志里 infer 延迟正常（约 80ms）、动作合理后，再真机运动
python3 llbot_client/llbot_offline_deploy.py \
  --prompt "把白色盒子上的黑色笔插入到左边的黑色笔筒里" \
  --ws-host 192.168.10.4 --ws-port 8000 \
  --replan-steps 10 --control-hz 10 --move
```

**工控机连不通 `192.168.10.x` 时用 SSH 隧道**（隧道在你已能 SSH 的那条路上开，不需要额外放行防火墙）：

```bash
# 在工控机（或任何能 ssh 到 172.25.4.115 的机器）上执行，保持这个终端不关：
ssh -N -L 8000:192.168.10.4:8000 samdingbc005@172.25.4.115
#                            ↑ 当前作业节点的 IP（gn1=.4 / gn2=.5）

# 然后客户端连本地端口即可：
python3 llbot_client/llbot_offline_deploy.py \
  --prompt "把白色盒子上的黑色笔插入到左边的黑色笔筒里" \
  --ws-host 127.0.0.1 --ws-port 8000 --frames 50 --control-hz 10
```

> 隧道里的目标要写**节点 IP**而不是 `gn1`/`gn2`：主机名是在**发起 ssh 的那台机器**上解析的，
> 工控机一般不认识集群内部的 `gn1` 名字。

#### A-3 服务端自测（不用等工控机）

```bash
cd /public/home/samdingbc005/projects/LL_project/LL_openpi_1014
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

> 底层客户端 API 是 `infer(obs) -> dict`（另外有 `get_server_metadata()` / `reset()`），
> **不是** `sample_actions`；`llbot_offline_deploy.py` 已经封装好，正常使用无需直接调用。

### 方式 B：本机本地推理（直连，备用；需 x86 GPU 服务器）

每次启动都要重新加载模型（约 2–3 分钟），适合临时验证：

```bash
cd /public/home/samdingbc005/projects/LL_project/LL_openpi_1014
.venv/bin/python llbot_client/llbot_offline_deploy.py \
  --prompt "把白色盒子上的黑色笔插入到左边的黑色笔筒里" \
  --checkpoint-dir checkpoints/pi05_llbot/llbot_ft_bag1029/9999 \
  --config-name pi05_llbot \
  --frames 200 --control-hz 10 --move
```

- `--checkpoint-dir` 要指向**某个 step 目录**（里面含 `params/` 与 `assets/`），不是 `llbot_ft_bag1029/` 根目录；
- `--config-name` 必须与训练配置同名（`pi05_llbot`；用 LoRA ckpt 时才是 `pi05_llbot_lora`）；
- 必须在该 GPU 服务器上跑（工控机 aarch64 不支持）。

### 方式 C：服务器上常驻（等价于方式 A 的服务端，可换用客户端脚本）

若不使用 `scripts/serve_policy.py`，也可以用客户端脚本自带的服务模式（默认端口 8001）：

```bash
# GPU 服务器上（同样要经 Slurm 申请 1 卡）
.venv/bin/python llbot_client/llbot_offline_deploy.py \
  --checkpoint-dir checkpoints/pi05_llbot/llbot_ft_bag1029/9999 \
  --config-name pi05_llbot --serve 8001
```

客户端连接时 `--ws-port 8001`。**与方式 A 二选一即可，推荐 A（openpi 官方服务脚本、端口 8000）。**

---

## 5. 参数说明

| 参数 | 默认 | 说明 |
|------|------|------|
| `--prompt` | 必填 | 语言指令（**须与训练时任务描述一致**；`--serve` 模式可省略） |
| `--ws-host` | 无 | WebSocket 推理服务器地址（**指定则走远程推理**，可用 IP 或主机名） |
| `--ws-port` | 8000 | WebSocket 端口（须与服务端 `--port` 一致） |
| `--checkpoint-dir` | `checkpoints/pi05_llbot_lora` | 本地模型目录（本地推理时用；须指向 step 目录，含 `params/`+`assets/`） |
| `--config-name` | `pi05_llbot_lora` | 训练配置名（本地推理时用；当前主模型请显式传 `pi05_llbot`） |
| `--device` | `cuda` | 本地推理设备 |
| `--frames` | 0 | 控制步数，0=无限循环（Ctrl+C 停止） |
| `--control-hz` | 10 | 下发频率 |
| `--replan-steps` | 1 | 每次推理取前 N 步动作再重推（异步+平滑建议 5~10） |
| `--move` | 关 | 真正下发指令；不加则只推理（dry-run） |
| `--sync` | 关 | 同步推理：队列耗尽才推理，推理期间停顿（默认异步） |
| `--wait-timeout` | 30 | 等待相机/关节超时秒 |
| `--serve [PORT]` | 关 | 常驻模式：加载模型后开启 WebSocket 服务（不带端口时默认 8001） |

防回抽平滑（默认启用）：

| 参数 | 默认 | 说明 |
|------|------|------|
| `--no-smooth` | 关 | 禁用平滑（用于对比测试） |
| `--max-vel` | 0.12 | 单关节每步最大变化 rad/step（跳变兜底） |
| `--blend-steps` | 5 | 新块接入的混合窗口步数，0=关闭混合 |
| `--back-damp` | 0.15 | 回抽方向保留比例，0=完全不许回抽，1=不做方向阻尼 |

> 走 WebSocket 时 `--checkpoint-dir` / `--config-name` / `--device` **都不生效**（模型在服务端），
> 不用为了对齐服务端去改这几个默认值。

---

## 6. 防回抽平滑

异步推理时，新动作块基于「触发时刻」的观测预测，推理不准时接入点可能落在上一次已下发指令的**后面**，直接接上去就是动作瞬间往回跳（肉眼看到的**回抽**）。平滑器做两层处理：

1. **混合过渡**（`splice_with_blend`）：新块接入时不硬切，用升余弦权重在 `blend-steps` 步内把「旧计划的延续」与「新块」加权过渡。
2. **速度门控**（`gate`）：把期望增量投影到近期运动方向上，只压负向（回抽）分量保留 `back-damp`，垂直分量（横向纠偏）完整保留；另有逐关节 `|Δ| ≤ max-vel` 作为跳变兜底。

平滑只作用于**双臂 16 维**；**夹爪/头部直通**（夹爪要果断开合，头部行程小）。

运行日志标记：`[SMOOTH-BLEND]`（混合）、`[SMOOTH-GATE]`（限速）、`[ASYNC] ... splice_lag=...`（接入点滞后量）。结束打印 `[SUMMARY] 平滑器统计`。

调参建议：回抽仍明显就降 `--back-damp`（0.1/0.05）；接入点跳变明显就加 `--blend-steps`（7/10）；运动迟钝则提高 `--back-damp`（0.25）。`--replan-steps 1` 时混合窗口会退化，异步+平滑建议 `--replan-steps 5~10`。

> 服务端实测单次推理 77–80 ms，`--control-hz 10` 时一轮 100 ms 内有充足余量；
> 若网络抖动导致队列跟不上，可先降到 `--control-hz 8` 或改用 `--sync`。

---

## 7. Checkpoint 位置与部署

- **常见情况：在 SAM 集群上**——用方式 A，工控机不需要任何权重文件，只要网络能到服务节点；
- 集群上的完整路径：`/public/home/samdingbc005/projects/LL_project/LL_openpi_1014/checkpoints/pi05_llbot/llbot_ft_bag1029/<step>`；
- 若要在**其他 x86 GPU 机器**上本地推理：只需拷贝该 step 目录下的 `params/` 与 `assets/`（约 6GB），
  `train_state/`（优化器状态）不用带；
- 换用不同 ckpt（如 4000/6000/8000）只需改 `CKPT_DIR` 后重启服务端，客户端不用动。

---

## 8. 服务端运维（启动 / 换模型 / 关闭）

| 操作 | 命令 |
|---|---|
| 启动 | `sbatch jobs/serve_llbot.slurm` |
| 看是否就绪 | `tail -f logs/serve_<作业号>.err`（出现 `server listening on 0.0.0.0:8000`） |
| 查作业 / 剩余时间 | `squeue -u "$USER" -o "%i %j %T %M %L %N"` |
| 换 checkpoint | `scancel <作业号>` → 改脚本里 `CKPT_DIR` → 重新 `sbatch` |
| **用完关闭** | `scancel <作业号>`；再 `squeue -u "$USER"` 确认队列为空，`sacct -j <作业号>` 显示 `CANCELLED` |
| 确认端口已释放 | 用 python socket 连 `<节点IP>:8000`，应抛 `Connection refused` |
| 忘了关 | `--time=24:00:00` 到点 Slurm 自动杀作业 |

注意事项：

- **本账户只有 1 张 GPU 配额**（cpu=10 / mem=100G / gpu=1）：服务在跑时**不能再提交训练**，
  要训练先 `scancel` 服务；反之亦然；
- 关闭服务后，正在连的工控机会收到 `ConnectionClosed`，`llbot_offline_deploy.py` 会打印错误退出，不会卡死；
- 服务不写盘，`scancel` 不会损坏任何 checkpoint。

---

## 9. 故障排查

| 现象 | 处理 |
|------|------|
| `Connection refused` / 连不上 | 服务端作业是否 RUNNING？`--ws-host` 是否是**计算节点** IP（不是 mgt）？8000 端口是否被防火墙拦（跨网段需管理员放行或用 SSH 隧道） |
| 连上后立即 `ConnectionClosed` | 服务端被杀（`scancel`/到时限/崩溃），看 `logs/serve_<作业号>.err` 末尾 |
| 服务端 `Unrecognized options: --port` | `--port` 必须写在子命令 `policy:checkpoint` **之前** |
| 服务端 `File not found at .../params` | `CKPT_DIR` 指错（要指到具体 step 目录，如 `.../9999`） |
| 首次 `infer` 很慢（~20s） | JIT 编译，正常；之后稳定在 ~80ms |
| `等待传感器超时` | 看日志末尾「缺少」列表：相机未启动→手动启动相机；关节/夹爪缺失→确认机器人 bringup 已起、`ROS_DOMAIN_ID=53` 一致 |
| `KeyError: /joint_states 缺少手臂关节` | 关节命名不是 `joint_la0-7/joint_ra0-7`，请核对机器人实际命名 |
| 夹爪不动作 | 确认 `/left_gripper/gripper_command` 类型为 `unix_msgs/GripperCommand`、`mode='parallel'`、`position∈[0,1]` |
| 推理后不动 | 未加 `--move`（dry-run）；或 `--prompt` 与训练任务描述不符（bag1029 用"把白色盒子上的黑色笔插入到左边的黑色笔筒里"） |
| 摄像头全黑/分布外 | 确认三路相机都有效（训练用了右手相机），光照与采集时一致 |

### 快速核对命令

```bash
ros2 topic list | grep -E "joint_states|gripper|stereo|right_hand"
ros2 topic info -v /left_gripper/gripper_command
ros2 topic echo /joint_states --once --field name
ros2 topic echo /left_gripper/joint_states --once --field position
```
