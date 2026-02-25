# RetinaFace + PFLD 实时关键点方案

这是一个独立的小项目，目标是把两个模型组合起来做实时摄像头关键点检测：

- `RetinaFace_mobile320.onnx`：做人脸检测（同时提供 5 点关键点）
- `PFLD checkpoint_best.pth.tar`：做人脸 98 点关键点回归

当前默认策略：

- 鼻尖 `N`：使用 RetinaFace 的鼻尖点（更稳定）
- 上唇顶点 `U`、下唇底点 `L`：使用 PFLD 指定索引点
- 对 `U/L` 增加时序稳定（轨迹匹配 + 平滑 + 跳变限幅）

## 目录说明

- `combo_camera.py`：主程序
- `run.sh`：一键启动脚本（支持环境变量调参）
- `requirements.txt`：运行依赖
- `models/RetinaFace_mobile320.onnx`：RetinaFace ONNX 模型（约 1.7MB）
- `models/checkpoint_best.pth.tar`：PFLD 权重（约 21MB）

## 运行方法

```bash
cd /home/everglow/retinaface_pfld_combo_realtime
./run.sh
```

按 `ESC` 退出。

## 默认模型路径

- RetinaFace：`./models/RetinaFace_mobile320.onnx`
- PFLD：`./models/checkpoint_best.pth.tar`

如果你要换模型路径，可用环境变量：

```bash
RETINA_MODEL=/path/to/RetinaFace_mobile320.onnx \
PFLD_MODEL=/path/to/checkpoint_best.pth.tar \
./run.sh
```

注意：当前脚本会从 `PFLD_REPO` 导入 `models/pfld.py`（默认 `/home/everglow/PFLD-pytorch`）。
如路径不同，可这样运行：

```bash
PFLD_REPO=/path/to/PFLD-pytorch ./run.sh
```

## 关键参数（常用）

- `NOSE_SOURCE`：鼻尖来源，`retina` 或 `pfld`（默认 `retina`）
- `KEYPOINT_MODE`：PFLD 取点模式，`fixed` 或 `extrema`（默认 `fixed`）
- `UPPER_LIP_INDEX`：上唇点索引（默认 `79`）
- `LOWER_LIP_INDEX`：下唇点索引（默认 `85`）
- `UL_STABILIZE`：是否启用唇点稳定，`1/0`（默认 `1`）
- `UL_SMOOTH_ALPHA`：平滑系数（默认 `0.25`，越小越稳但更滞后）
- `UL_MAX_JUMP_RATIO`：每帧最大跳变比例（默认 `0.08`）
- `TRACK_MATCH_RATIO`：轨迹匹配阈值比例（默认 `0.6`）
- `TRACK_TTL`：轨迹保留帧数（默认 `10`）

## 示例命令

1) 默认模式（推荐）

```bash
./run.sh
```

2) 更稳但略有延迟（适合展示）

```bash
UL_SMOOTH_ALPHA=0.18 UL_MAX_JUMP_RATIO=0.05 TRACK_MATCH_RATIO=0.6 TRACK_TTL=10 ./run.sh
```

3) 关闭唇点稳定（用于对比）

```bash
UL_STABILIZE=0 ./run.sh
```

4) 鼻尖改用 PFLD

```bash
NOSE_SOURCE=pfld NOSE_INDEX=57 ./run.sh
```

5) 切换摄像头与分辨率

```bash
CAMERA_ID=0 WIDTH=640 HEIGHT=480 ./run.sh
```

## conda 环境

默认运行环境是 `pfld`。如需切换环境：

```bash
COMBO_ENV=your_env_name ./run.sh
```
