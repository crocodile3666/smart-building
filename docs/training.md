# 训练协议：5 天切片 + 留出建筑/气候

> 目标：在不改评测口径的前提下，把 PPO 的训练环境成本降一个数量级，同时保证"是否泛化"这件事可测。
>
> 结论先说：**评测口径一个字都不改**（官方 30 场景 × 8640 步），切片只影响**训练**。

---

## 1. 为什么切 5 天（先把话说准）

**切片不会让每一步变便宜。** 单步成本（0.032–0.169 s，按建筑规模）与 episode 长度无关。所以"1M 步要多久"这个数**不会因为切片而改变**。

切片真正改变的是两件事：

**① 同样的步数预算，能看到多少种不同情形。** 一个 episode = 一种"建筑 × 气候 × 季节"组合。

| | 30 天整段 | 5 天切片 |
|---|---|---|
| 每 episode 步数 | 8,640 | **1,440** |
| 10 万步里能经历多少种组合 | ~12 种 | **~69 种（6×）** |
| 单 episode 环境时长 | 6.5–24.5 min | **1.1–4.1 min** |

**② 覆盖同样多的情形，要花多少环境时间。**

| 目标 | 30 天整段 | 5 天切片 |
|---|---|---|
| 覆盖 30 种(建筑, 站, 季节) | 30 × 6.9 min ≈ **3.5 h** | 30 × 1.15 min ≈ **35 min** |
| 覆盖 100 种 | ~11.5 h | **~2 h** |

所以正确的说法是：**切片让"泛化覆盖"这件事便宜 6 倍**，而不是让训练本身变快。真正让训练变快的是进程并行（11×，见 `docs/performance.md`）。两者叠加才是完整答案。

另外，5 天窗口保留了完整的工作日周期（含周末边界），不会把"周一到周五"截断成半截——那会让策略学不到周一早晨的预点火。

---

## 2. 划分（这是最关键的部分）

| split | 建筑 | 气象站 | 用途 |
|---|---|---|---|
| **train** | train_1, 2, 4, 5, 7 | atlanta / denver / fairbanks / phoenix / singapore | 训练 |
| **holdout_building** | **train_8** | 同上 5 站 | 测"没见过建筑" |
| **holdout_climate** | train_1, 2, 4, 5, 7 | **minneapolis** | 测"没见过气候" |
| **eval** | 官方 30 场景 | — | 真实指标，30 天，不变 |

两点理由：

1. **`building_train_8` 留出**。公开的残差 PPO 方案也是这么做的（train 1/2/4/5/7，把 8 留出）。它的 30 温区 / 3 AHU 是所有训练建筑里最小的，属于小幅外推。
2. **`minneapolis` 留出**。它随包发了 **8 条完整 strip，却一条都没进 30 个训练场景**（见分析报告第 10 节）——这是现成的"未见气候"。而官方评测正是用 **5 个训练集里没有的气候站**，所以这个划分模拟了真实测试条件。

> ⚠️ 注意：`holdout_building`/`holdout_climate` 的分数**不是**榜分，只是你自己判断泛化的探针。真实指标永远是 `eval` 那一套。

---

## 3. 生成切片

```powershell
$vpy = "D:\smart-building\venv\Scripts\python.exe"

# 训练集：5 建筑 × 5 站 × 4 个季节窗口 = 100 个 5 天切片
& $vpy D:\smart-building\tools\make_scenarios.py --split train --days 5 --windows 4

# 留出建筑：train_8 × 5 站 × 4 窗口 = 20
& $vpy D:\smart-building\tools\make_scenarios.py --split holdout_building --days 5 --windows 4

# 留出气候：5 建筑 × minneapolis × 2 窗口 = 10
& $vpy D:\smart-building\tools\make_scenarios.py --split holdout_climate --days 5 --windows 2
```

窗口的选取是**分层**的：一年被切成 `--windows` 段，每段起点加确定性抖动。所以 `--windows 4` 会让每个(建筑, 站)组合覆盖冬/春/夏/秋各一个窗口，而不是全挤在同一季节。

产物：

```
D:\smart-building\train_data\train\
  building_train_1__atlanta__doy019\config.gin   (+ floor_plan.npy, zone_map.npy)
  building_train_1__atlanta__doy103\
  ...
  manifest.json                                   ← 切片清单，训练时读它
```

### ⚠️ 一个已修掉的 Windows 陷阱

官方生成器把**绝对路径用反斜杠**写进 gin 字符串：

```gin
floor_plan_filepath = "D:\smart-building\train_data\train\building_train_4__...\floor_plan.npy"
```

`\b` 和 `\f` 会被 gin 当作转义，实际读到的路径变成
`...\train\x08uilding_train_4...\x0cloor_plan.npy`（退格符 + 换页符），报 `OSError: [Errno 22] Invalid argument`。

`tools/make_scenarios.py` 现在会在生成后把这些路径统一改成正斜杠（`normalize_paths_in_gin`）。**如果你自己用 `run_scenario_generator.py` 生成到绝对路径下，会踩同一个坑。**

---

## 4. 训练循环

```python
from tools.subproc_env import SampledEnvs, load_slices

pool = load_slices("train")                        # 100 个切片
envs = SampledEnvs(pool, workers=16, seed=0)       # 16 个 worker

obs = envs.reset()
for round in range(n_rounds):
    for step in range(2048):                       # PPO rollout
        actions = [policy.act(o, d) for o, d in zip(obs, envs.action_dims)]
        results = envs.step(actions)               # episode 结束自动 reset
        obs = [r["obs"] for r in results]
    policy.update(...)
    if round % 10 == 9:                            # 每 10 轮换一批切片
        envs.refresh()
```

要点：

- **每个 worker 一个切片**，episode 结束自动重置（同一个 5 天窗口重复）。
- **`refresh()` 会重建全部 worker**，成本约 `5.6 s × worker 并发`（实测 8 worker 共 44.6 s / 16 worker 约 48.9 s）。
- **不要每轮都 refresh**：一个 5 天 episode 只要 14 s，而重建要 45 s。按"每个切片跑 ~10 个 episode 再换"算，分摊后约 4%。
- 动作维度**逐建筑不同**（92/71/128…），所以策略必须是"按实体共享权重"的结构（每 zone / 每 AHU / 每 plant 各一个网），不能假设固定输入长度。

---

## 5. 实测性能

8 worker、混合建筑池（含 85 温区的 train_2）：

```
pool build          : 44.6 s   (8 worker 并行)
1441 步 × 8 worker  : 115.6 s
聚合吞吐            : 99.7 steps/s
8 个 episode 全部   : 恰好在 1440 步结束 ✓
refresh             : 48.9 s
```

按 16 worker 估 ~135 steps/s（16 进程对 8 进程的实测增益是 1.37×）：

| 目标 | 5 天切片 | 30 天整段 |
|---|---|---|
| 1M PPO 步（**步数相同时成本相同**） | ~2.1 h | ~2.1 h |
| 覆盖 100 种(建筑, 站, 季节)组合 | **~2 h** | ~11.5 h |
| 覆盖 30 种组合 | **~35 min** | ~3.5 h |

**关键**：第一行两者相同——切片不省"每步的钱"，省的是"每种情形的钱"。所以切片的价值取决于你把预算理解成"步数"还是"覆盖多少种情形"。对泛化而言，后者才是你真正在买的。

（吞吐差异主要来自建筑规模：30 温区 ~0.032 s/步，85 温区 ~0.169 s/步。**不要用单栋建筑外推整体成本。**）

---

## 6. 评测（口径不变）

```powershell
# 真实指标：官方 30 场景、8640 步、修复版仿真器
& $vpy D:\smart-building\tools\run_parallel.py `
    --policies <你的策略> --steps 8640 --jobs 16 `
    --out D:\smart-building\results\fixed_baselines --skip-existing --score

# 泛化探针：留出建筑 / 留出气候（5 天，便宜，只用于监控）
& $vpy D:\smart-building\tools\slice_smoke.py 8 1 holdout_building
& $vpy D:\smart-building\tools\slice_smoke.py 8 1 holdout_climate
```

三个纪律：

1. **真实分数必须 8640 步**。短 episode 更不亏，分数会虚高；`score_leaderboard.py` 会直接拒绝非 8640 的树。
2. **留出集只在最后看**，或只看趋势，不要拿它调超参——那会让它变成第二个训练集。
3. **`pid_water` 不能当基线**竞价目标（见分析报告 9.4：它在修复版上某些场景掉 40%+）。

---

## 7. 文件

| 文件 | 作用 |
|---|---|
| `tools/make_scenarios.py` | 生成 5 天切片与三个 split（含 Windows 路径修复） |
| `tools/subproc_env.py` | N 进程环境；`SampledEnvs` 支持切片池与 refresh |
| `tools/slice_smoke.py` | 切片循环的端到端自检 |
| `train_data/<split>/manifest.json` | 每个 split 的切片清单 |
