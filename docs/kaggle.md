# 在 Kaggle 上跑 PPO（CPU）

> **已推送**（2026-11-21 11:47 / 11:58 CST）：
> https://www.kaggle.com/code/aweertw/smart-buildings-ppo
> - **version 1**：2 万步冒烟（1 个季节窗口，约 12–15 分钟）
> - **version 2**：**100 万步**（3 个季节窗口 = 75 切片，约 5 小时）
>
> ⚠️ **我无法读取运行状态**：这把 API key 能 push，但 `kernels.get` 权限被拒
> （`Permission 'kernels.get' was denied`），而 kernel 是私有的、未登录页面也抓不到。
> 所以**运行结果需要你在页面上看**。

---

## 0. 先纠正一个会带偏整个计划的前提

> "这个竞赛不是需要在 kaggle 上训练的吗"

**不是。** 这条必须说清楚，否则时间会花在错的地方。

竞赛要求的是**提交一个 notebook**，而不是"在 Kaggle 上训练"。官方规则原文：

> Submissions to this competition must be made through Notebooks.
> CPU / GPU Notebook **≤ 9 hours**, **Internet access disabled**,
> freely & publicly available external data is allowed, **including pre-trained models**.

拆开看：

| 阶段 | 必须在哪里 | 说明 |
|---|---|---|
| **训练** | **随便哪里** | 本机 / Colab / 集群都行。权重上传成 Kaggle Dataset 即可 |
| **提交** | Kaggle | 提交的是一个**推理** notebook |
| **评测** | Kaggle | Kaggle 用隐藏场景重跑你的 notebook 打分 |

两个直接后果：

1. **训练 notebook 永远不能当提交用。** 提交必须是
   `SmartBuildingsInferenceServer(Policy).run()` 那种形态——在隐藏建筑上跑策略拿分。
   我推的这个 trainer 是**开发工具**，不是提交物。
2. **在 Kaggle 上训练反而更慢。** Kaggle CPU4 是 4 vCPU（~55–60 steps/s），
   你的本机是 8C/16T（~100 steps/s）。同样 1M 步：本机 ~2.8 h，Kaggle **~5 h**，
   还要吃掉每周约 30 小时 CPU 配额的 1/6。

**所以真正非要在 Kaggle 上做的，是那个"加载权重 + 跑策略"的推理 notebook。**
训练在哪都行。如果你只是想要权重，本机更快；如果你想让机器空出来 / 无人值守，
Kaggle 这条路是通的，已经帮你挂上了。

---

## 1. 速度对比

| 环境 | 核心 | 吞吐 | 1M 步 |
|---|---|---|---|
| **本机**（Ryzen 7 9800X3D） | 8C/16T | **~100 steps/s**（8 worker） | ~2.8 h |
| **Kaggle CPU4** | 4 vCPU | ~55–60 steps/s | **~5 h** |

---

## 2. 已做的推送（工具：`tools/kaggle_push.py`）

不依赖 `kaggle` 包（本机 pip 直连不可靠），直接用 urllib 打
`POST /api/v1/kernels/push`：

```
pushing 56 KiB -> aweertw/smart-buildings-ppo (private, CPU, internet on)
status 200
  versionNumber: 1, error: "", invalidCompetitionSources: []
```

`invalidCompetitionSources: []` 说明**赛题数据源被接受**，`smart_buildings/` 会自动挂到
`/kaggle/input/...`。

```powershell
# 冒烟（先跑这个）
& $vpy tools\kaggle_push.py --title "Smart Buildings PPO" --steps 20000 --windows 1 --eval-every 5 --save-every 2

# 正式
& $vpy tools\kaggle_push.py --title "Smart Buildings PPO" --steps 1000000 --windows 3 --eval-every 25 --save-every 5
```

### 关于 API 权限

这把 key（`~/.kaggle/kaggle.json`）**只能写、不能读**：

| 操作 | 端点 | 结果 |
|---|---|---|
| 创建/更新 kernel | `POST /api/v1/kernels/push` | ✅ 200 |
| 读运行状态 | `GET /api/v1/kernels/status?kernelSlug=...` | ❌ `kernels.get` denied |
| 读日志/输出 | gRPC 风格端点 | ❌ denied |

要让我能自己盯进度，需要你在 Kaggle 账号设置里重新生成一把**带读权限**的 token。
否则请直接看页面。

---

## 3. Kaggle 上要看什么

这一步很关键——**我现在没法替你确认冒烟是否通过**。

按顺序检查 version 1 的日志：

1. `extracted: [...]` —— 嵌入的 `tools/` 解包成功（11 个模块）
2. `KIT=/kaggle/input/...` 且 `exists=True` —— 仿真器找到了。
   `tools/paths.py` 现在会自动 glob `/kaggle/input/*/smart_buildings`，不依赖猜挂载名
3. `===== train (1 window(s)) =====` → `generated 25 scenario(s)`
4. `zero-residual check (at init): {... 0.0, 0.0}`
5. `round  env steps  sum reward ...` 开始滚动
6. 收尾打印 `on/off head weights: ahu_run=... pump_run=...`（**必须非零**）

任何一步报错，把日志贴给我，我改。

**如果 version 1 绿了**，version 2 大概率也会绿（同样代码，只是参数不同）：

- 每 5 轮存 checkpoint 到 `/kaggle/working/sb/checkpoints/ppo.pt`
- 每 25 轮做一次留出探针，打印 `delta`
- 会话被杀就重跑训练 cell，会 `--resume`

---

## 4. 顺带修掉的一个我自己引入的 bug

我原来把 notebook 放在 `D:\smart-building\kaggle\`——**这个名字把真正的 `kaggle` 包遮蔽了**
（它是命名空间包，`importlib.util.find_spec` 假阳性返回真，直到 `import kaggle.api` 才炸）。

已改名为 `notebooks/`。如果你在别处也建立了 `kaggle/` 目录，注意同样的坑。

---

## 5. 还没做的：真正的提交物

这是现在唯一还缺的、且**确实必须在 Kaggle 上**的东西：**推理 notebook**。

形态：

```python
from kaggle_evaluation import smart_buildings_inference_server as sbs

class MyPolicy(sbs.Policy):
    def __init__(self, building_meta_data, action_spec):
        super().__init__(building_meta_data, action_spec)
        # 1) 从 Dataset 加载 residual 权重
        # 2) 构造 PIDWaterResetPolicy 底座
        # 3) 构造 ResidualPolicy(deterministic=True)

    def get_action(self, obs):
        return self.policy.act(obs)[0]

sbs.SmartBuildingsInferenceServer(MyPolicy).run()
```

三个必须注意的点：

1. **确定性**：提交时必须用 `deterministic=True`，不能采样。
2. **首步 15 分钟 / 之后 60 秒**：权重加载要放 `__init__`，不能放 `get_action`。
3. **权重走 Dataset**：提交 notebook 无网络，权重必须作为 Dataset 挂载。

要我把这个推理 notebook 做出来吗？那才是能提高榜分的东西。


---

## 2. 已经准备好的东西

| 文件 | 作用 |
|---|---|
| `kaggle/ppo_train.ipynb` | **自包含** notebook：把 `tools/` 以 base64 zip 嵌在里面，不需要你额外上传数据集 |
| `tools/make_kaggle_notebook.py` | 生成上面那个 notebook（改了 tools 之后重跑它即可同步） |
| `tools/paths.py` | 路径解析：`SMARTB_ROOT` / `SMARTB_KIT` 环境变量 → 让同一套代码在 Windows 和 `/kaggle/working` 都能跑 |

### notebook 的结构（5 个代码 cell）

| # | 内容 |
|---|---|
| 2 | 装 `gin-config` / `holidays`（Kaggle 镜像通常已有 torch/numpy/pandas/scipy/numba/opencv） |
| 4 | 解包嵌入的 `tools/` → `/kaggle/working/sb`，解析路径 |
| 6 | 生成切片：train 3 个季节窗口（75 切片）+ 两个留出集各 2 窗口 |
| 8 | 训练 1M 步，**子进程**运行，每 5 轮存 checkpoint |
| 10 | 打印训练曲线、留出探针结果、checkpoint 路径 |

---

## 3. 你要做的三步

### ① 上传 notebook

Kaggle → **Create → Notebook** → **File → Import Notebook** → 选 `kaggle/ppo_train.ipynb`。

### ② 配置 notebook（关键，两步都不能漏）

**Settings 面板：**

| 项 | 设为 | 原因 |
|---|---|---|
| Accelerator | **None (CPU)** | 仿真器是单线程的，GPU 在这里完全帮不上（见 `docs/rust-gpu-assessment.md`） |
| Internet | **On** | 万一镜像缺 `gin-config`/`holidays` 需要 pip |

**Data 面板 → Add Input → Competitions → `neurips-2026-smart-buildings`**

这一步提供了 `smart_buildings/`（仿真器本体），会挂到
`/kaggle/input/neurips-2026-smart-buildings/`，而 `tools/paths.py` 会自动去那里找。

### ③ Run All

大约 **5 小时**（含切片的几分钟）。训练 cell 会流式打印进度。

---

## 4. 我为此改的代码

### 4.1 去掉全部硬编码路径

原来所有工具都写死 `D:\smart-building`。新增 `tools/paths.py`：

```
ROOT        = $SMARTB_ROOT        或 tools/ 的父目录
KIT         = $SMARTB_KIT         或 ROOT/kit  或 /kaggle/input/neurips-2026-smart-buildings
TRAIN_DATA  = $SMARTB_TRAIN_DATA  或 ROOT/train_data
CHECKPOINTS = $SMARTB_CHECKPOINTS 或 ROOT/checkpoints
```

`subproc_env.py`、`make_scenarios.py`、`run_parallel.py`、`slice_smoke.py`、`train_ppo.py` 全部改为从这里导入。

### 4.2 断点续跑（Kaggle 上这是必须的）

```powershell
python tools/train_ppo.py --resume checkpoints/ppo.pt --steps 2000000
```

checkpoint 里存了网络权重、轮数、已用步数、**奖励归一的 EMA**、训练日志、评估日志、以及底座在留出集上的缓存分数。所以续跑不是"从零开始换个名字"，而是真正接着跑。

`--save-every 5` 意味着最多丢 5 轮（约 5120 步）的进度。

### 4.3 训练以子进程运行

这条在 notebook 里是**必须**的：`multiprocessing` 的 spawn 会在每个 worker 里重新 import `__main__`，而 notebook 里的 `__main__` 就是 notebook 本身——要么递归、要么直接崩。用真实脚本文件则完全绕开。

---

## 5. 我做的验证

不是"写完就交"，我用隔离目录把 notebook 的完整流程模拟了一遍
（`tmp/kag_sim.py`：从 notebook 里取出 base64 代码 → 解包到 `tmp/kagsim/` → 设 `SMARTB_ROOT` → 生成切片 → 子进程训练）：

```
extracted 11 tool modules to D:\smart-building\tmp\kagsim
--- paths ---
TRAIN_DATA=D:\smart-building\tmp\kagsim\train_data
CHECKPOINTS=D:\smart-building\tmp\kagsim\checkpoints
--- generate holdout_climate (1 window) ---  generated 5 scenario(s)
--- generate train (1 window) ---            generated 25 scenario(s)
--- train (subprocess, 800 steps) ---
zero-residual check: {'max_abs_diff_continuous': 0.0, 'max_abs_diff_discrete': 0.0}
rounds=4  env_steps=800
max |residual|: 0.2019 (0.0 at init)
on/off head weights: ahu_run=0.00153 pump_run=0.00171 (0.0 at init)
--- checkpoint written? --- ppo.pt True 307 KiB
KAGGLE-SIM OK
```

另外验证了：notebook 的 5 个代码 cell 全部通过 `ast.parse`；resume 能正确接续（第 5 轮 → 第 10 轮，2400 → 4800 步）。

---

## 6. 跑完之后看什么

按重要性排序，**不要只看 mean return**：

1. **`on/off head weights` 必须非零**。它们从精确的 0 初始化，非零证明离散头的梯度通路是通的（不是被静默冻结）。
2. **`max |residual|` 从 0 长起来**。停在 0 说明梯度没到策略头。
3. **留出探针的 `delta`**（policy − 底座，同一切片）。这是唯一能说"变好了"的数字。

⚠️ **`delta` 小于切片间波动就是噪声**。只有 2 个探针切片时，请用 `holdout_climate` 再投一票，别拿单一 split 的改善下结论。

---

## 7. 已知边界

1. **这不是榜分**。真榜分要在官方 30 场景 × 8640 步上算，用 `tools/run_parallel.py --steps 8640`，不是这个 notebook。
2. **`--refresh-every × --rollout` 必须 ≥ 2160**，否则切片还没跑完一个 episode 就被换掉。notebook 里是 10 × 256 = 2560，OK。
3. **Kaggle 会话可能被回收**（空闲超时 / 配额）。所以有 `--save-every` 和 `--resume`。
4. **改了 `tools/` 之后必须重新生成 notebook**，否则跑的还是旧代码：
   ```powershell
   python tools/make_kaggle_notebook.py
   ```
