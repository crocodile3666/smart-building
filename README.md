# Smart Buildings — HVAC 控制策略与可微物理训练

NeurIPS 2026 Smart Buildings 竞赛的本地工作区：规则/MPC 策略、可微三节点物理环境、SHAC 训练、Kaggle 提交与评测脚本。

## 目录

| 路径 | 内容 |
|---|---|
| `tools/` | 策略、仿真接口、训练与评测脚本（`smart_mpc*.py`、`hetero_policy.py`、`diff_building_env.py`、`train_hetero_shac.py`、`eval_hetero_real.py` …） |
| `notebooks/` | Kaggle 提交 notebook 与训练 notebook（由 `tools/make_kaggle_*.py` 生成） |
| `docs/` | 设计与流程文档（`kaggle.md`、`training.md`、`rules.md` …） |
| `analysis/` | 竞赛与仿真器分析笔记 |
| `results/` | 评测结果摘要（JSON） |
| `train_data/` | 场景清单与配置（`manifest.json`、`config.gin`、`config.yaml`）+ `diff_physics_lib.pt` |

## 不在仓库里的内容

为控制体积与许可，以下内容未提交，需要本地生成或另外获取：

| 内容 | 原因 | 如何获得 |
|---|---|---|
| `kit/` | 官方 starter kit（Apache-2.0），约 156 MB | 从竞赛 starter kit 仓库获取，放到 `kit/` |
| `train_data/**/*.npy` | 每个场景的 floor_plan/zone_map，约 6.9 MB/个 | `python tools/make_scenarios.py --split train --days 5 --windows 4` |
| `train_data/*.pt`（除 `diff_physics_lib.pt`） | 数据集/权重，最大 520 MB | `python tools/build_kaggle_val.py` 等采集脚本 |
| `checkpoints/` | 训练权重 | `python tools/train_hetero_shac.py` |
| `neurips-2026-smart-buildings.zip` | 竞赛数据，不宜再分发 | Kaggle 竞赛页下载 |

## 快速开始

```bash
# 1) 放好 kit/ 后，安装依赖
pip install -r analysis/requirements-core.txt

# 2) 生成训练切片（5 天窗口）
python tools/make_scenarios.py --split train --days 5 --windows 4

# 3) 从场景抽出可微物理库
python tools/diff_building_env.py --build-lib
python tools/diff_building_env.py --populate-baselines --days 3

# 4) 训练 / 评测
python tools/train_hetero_shac.py --iters 3000 --batch-size 512
python tools/eval_hetero_real.py --steps 1440
```

## 备注

- `tools/paths.py` 统一解析 `ROOT` / `KIT` / `TRAIN_DATA` / `CHECKPOINTS`，同时适配 Windows 与 Kaggle `/kaggle/working`。
- `kit/` 的仿真器为 Round 2 版本（含 PR #2 水箱能量平衡、PR #3 回风按风量混合）。
- 历史结果文件（如 `results/v11_3_30d_diag.json`）均在修正版仿真器上产生，不能与公开榜历史分数直接比较。
