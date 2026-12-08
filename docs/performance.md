# 仿真器性能：profile、提速与 PPO 训练方案

> 目标：把「30 场景 × 4 基线」从 **13.8 小时** 降到可接受，并让后续 PPO 训练跑得动。
> 约束：**不修改仿真器源码**，因此轨迹与官方 `evaluate.py` **逐位相同**，分数仍可比。

最后更新：2026-11-19，实测环境 AMD Ryzen 7 9800X3D（8 核 / 16 线程）、47 GB RAM、Windows。

---

## 1. 结论速览

| 项 | 数值 |
|---|---|
| 单进程基线（39 温区 / 4 AHU） | **0.048 s/step** → 一个 30 天 episode **≈ 7.1 min** |
| 单进程（85 温区 / 9 AHU） | **0.169 s/step** → **≈ 24.5 min**（**每步成本随建筑规模变化 3.5×**） |
| 30 场景 × 4 基线，串行 | **≈ 26.8 CPU-小时**（不是均匀的 13.8） |
| 优化后（16 进程 + lean 循环） | **≈ 2.4 小时**，可断点续跑 |
| 总提速 | **≈ 11×** |
| 8 进程聚合吞吐 | **163 steps/s**（≈ 8× 线性，8 物理核已跑满） |
| 16 进程聚合吞吐 | **224 steps/s**（SMT 再贡献 +37%） |
| PPO 1M 步 @16 进程 | **≈ 1.2 h** |
| PPO 7M 步 @16 进程 | **≈ 8.7 h** |

> **两次估算修正**（都是我自己算错，记录在此避免误导）：
> 1. 上一版报告写的「4.6 小时」是算术错误，串行成本远大于此。
> 2. 我先按「所有建筑都是 0.048 s/step」推出 13.8 CPU-小时，实测后发现 **85 温区的建筑是 0.169 s/step**，真实串行成本约 **26.8 CPU-小时**。
>
> 教训：**不要用单栋建筑的单步成本外推整个场景集**。成本与温区数近似超线性：`c(z) ≈ 1.29e-4 · z^1.616` s/step（由 z=39→0.048 与 z=85→0.169 两点拟合）。

---

## 2. 每步的时间到底花在哪

`analysis/profile_step.py` 在 `building_train_1/fairbanks_1`（39 温区 / 4 AHU）上 120 步采样：

| 环节 | 每步耗时 | 占比 |
|---|---|---|
| `SuperLU.solve`（稀疏热传导线性求解，每步 2 次） | 11.5 ms | **39%** |
| `get_zone_temp_stats`（每步被调 **234 次**） | 4.2 ms | 14% |
| `SimulationTracker` 额外开销（每步回查 protobuf 做图表） | 8.9 ms | **~17%** |
| `_convect_room`（numba JIT 后的对流） | 1.3 ms | 4% |
| `request_observations` + protobuf 组装 | 4.1 ms | 7% |
| pandas 时区换算（每步 **474 次**） | 1.3 ms | 2.6% |
| **策略推理 `get_action` 本身** | **0.16 ms** | **0.3%** |

两条结论：

1. **策略推理几乎不花钱**（0.3%）。所以「把动作批量化一起推理」没有意义——瓶颈在物理求解与 Python 胶水，唯一有效的杠杆是**多进程**。
2. **物理求解是硬地板（39%）**，不改数值就压不下去。剩下的 ~60% 是 Python 开销，其中 tracker 占 17%，可以直接砍掉。

---

## 3. 做了哪两个改动

### 3.1 砍掉 `SimulationTracker`（×1.1）

`evaluate.py` 的 `run_policy` 每步都经过 `SimulationTracker`，而 tracker 为了事后出图，会**额外回查一遍仿真器**（occupancy、每个温区温度、AHU 日志），全部走 protobuf。

打分只需要 `total_reward`，不需要图。`tools/run_parallel.py` 直接用 `env.step()` 累加奖励。

**等价性验证**（`analysis/check_lean_equiv.py`，288 步，6 个策略）：

```
policy                 tracker total          lean total      abs diff   speedup
transfer              0.000000000000      0.000000000000      0.00e+00    1.09x
all_off               0.000000000000      0.000000000000      0.00e+00    1.02x
bang_bang            -0.544917136431     -0.544917136431      0.00e+00    1.13x
fixed_setpoint       -7.858698227443     -7.858698227443      0.00e+00    1.16x
pid                  -0.174941603094     -0.174941603094      0.00e+00    1.00x
pid_water            -0.014595494139     -0.014595494139      0.00e+00    1.23x
```

**abs diff 全为 0.0**，完全一致。

### 3.2 进程级并行（×8–11）

每个 `(建筑, 天气, 策略)` 任务完全独立，是天然可并行的。`tools/run_parallel.py`：

- `ProcessPoolExecutor`，每个子进程独立加载自己的场景；
- 子进程把 BLAS/OpenMP/NUMBA 线程数钉到 1，避免过度订阅（16 个进程 × 8 个 BLAS 线程会互相打架）；
- 按**温区数从大到小**排序任务，减少尾部拖尾（最大的建筑单任务 24 分钟，最提前跑）；
- **断点续跑**：`--skip-existing` 跳过步数已匹配的 `summary.json`，长任务被中断后重跑不会浪费；
- 输出写成与 `evaluate.py` **完全相同的目录结构**，所以 `score_leaderboard.py` 不用改就能读。

**成本不均匀，这决定了排程**：

| 建筑 | 温区 | 实测 s/step | 单任务（30 天） |
|---|---|---|---|
| train_8 | 30 | ~0.032 | ~4.6 min |
| train_7 | 36 | ~0.042 | ~6.1 min |
| train_1 | 39 | **0.048**（实测） | 7.1 min |
| train_4 | 54 | ~0.081 | ~11.7 min |
| train_5 | 79 | ~0.150 | ~21.6 min |
| train_2 | 85 | **0.169**（实测） | **24.5 min** |

所以「先跑最大建筑」不只是负载均衡，也决定了**第一个结果什么时候出现**：全量任务的前 16 个完成要等 **26 分钟**。

**扩展性实测**（20 任务 × 2000 步）：

| 进程数 | wall | 聚合吞吐 | 相对 8 进程 |
|---|---|---|---|
| 8 | 245 s | 163 steps/s | 1.00× |
| 16 | 179 s | **224 steps/s** | **1.37×** |

8 进程已接近 8 物理核的线性上限；16 进程靠 SMT 再拿 37%（效率约 67%）。

**正确性验证**：并行跑器在 `building_train_1/fairbanks_1` 上复现全部 6 个策略的 288 步奖励，与串行参考值相差 ≤ 4e-13（纯粹是我复制期望值时截断到 12 位小数造成的，实际逐位一致）。

---

## 4. 怎么用

```powershell
$vpy = "D:\smart-building\venv\Scripts\python.exe"

# 30 场景 × 4 基线，16 进程，跑完直接出分（约 2.4 小时）
& $vpy D:\smart-building\tools\run_parallel.py `
    --policies bang_bang fixed_setpoint pid pid_water `
    --steps 8640 --jobs 16 `
    --out D:\smart-building\results\fixed_baselines --score

# 只跑子集
& $vpy D:\smart-building\tools\run_parallel.py --policies pid --buildings building_train_1
```

**长任务要分块 + 续跑。** 单次跑 2.4 小时容易被外部因素中断（我这边实测被中断过一次，已完成的 16 个任务因为按任务落盘而保留下来）。推荐：

```powershell
# 重复执行即可，已完成的任务自动跳过
& $vpy D:\smart-building\tools\run_parallel.py --policies pid `
    --jobs 16 --out D:\smart-building\results\fixed_baselines --skip-existing --score
# 再换成 --policies pid_water / fixed_setpoint / bang_bang
```

一个策略 × 30 场景 ≈ **6.7 CPU-小时 ≈ 40 分钟**（16 进程），是能一次跑完的粒度，而且**一个策略就能给出有效的参考点**——不需要等四份都齐。

任意时刻查看进度：

```powershell
& $vpy D:\smart-building\analysis\reconcile_all.py     # 已测 vs 官方发布值
```

打分（结果树与官方布局兼容）：

```powershell
& $vpy D:\smart-building\kit\score_leaderboard.py `
    D:\smart-building\results\fixed_baselines --policy pid_water
```

---

## 5. 给 PPO 训练的方案

`tools/subproc_env.py` 提供一个 `SubprocEnvs`：N 个独立仿真器跑在 N 个进程里，锁步推进。

```python
from tools.subproc_env import SubprocEnvs

envs = SubprocEnvs([(b, w) for b, w in scenarios], jobs=16)
dims = envs.action_dims        # [{'continuous': 92, 'discrete': 5}, ...]
obs = envs.reset()
while training:
    actions = [policy.act(o, d) for o, d in zip(obs, dims)]   # 策略在父进程
    results = envs.step(actions)
    obs = [r["obs"] for r in results]     # episode 结束会自动 reset
```

设计要点：

- **策略在父进程**，子进程只跑仿真。这是 RL 的标准分工，也避免了把权重传进 16 个进程。
- **自动 reset**：episode 结束（8640 步或 terminated）时子进程自动重置并返回 `final_obs`，父进程永远拿到活的 obs，可以直接 bootstrap。
- **线程钉死**：子进程强制 `OMP/OPENBLAS/MKL/NUMBA_NUM_THREADS=1`，否则 16 进程 × 多线程 BLAS 会严重互相拖慢。
- **每步通信量极小**：动作是 `(92,)` float32 + `(5,)` int32 ≈ 380 B，观测是 `(352,)` float32 ≈ 1.4 KB。16 进程 × 8.8 万步 ≈ 2.5 GB 总量，走管道完全不是瓶颈。

### 训练预算（按 224 steps/s 估）

| 训练量 | 16 进程 wall time |
|---|---|
| 100k 步（冒烟） | 7 分钟 |
| 1M 步 | 1.2 小时 |
| 7M 步（公开方案量级） | 8.7 小时 |
| 30 天 × 1 个 epoch（30 场景各一遍 = 26 万步） | 19 分钟 |

> 公开的残差 PPO 方案报告「6 worker 约 140–200 steps/s」。**这台机器在 16 进程下是 224 steps/s，略优于它**，所以算力不是你的短板。

### 建议的训练配比

- **场景采样**：每轮从 5 栋训练建筑 × 5 气候里随机抽，**留出 `building_train_8` 和 `minneapolis` 做验证**（见报告第 10 节）。
- **不要在一个场景上跑满 30 天再换**：30 天里大量时间无人占用（舒适项恒为 0），对学习策略的边际价值低。可以按 3–7 天切片做 episode，但要**保持起始时刻覆盖不同季节**。
- **评估必须用 8640 步**：短 episode 更不亏，分数会虚高（`score_leaderboard.py` 会直接拒绝）。

---

## 6. 还能不能更快

剩下的就动了物理，属于**会改变分数**的操作，我没有做：

| 机会 | 理论收益 | 风险 |
|---|---|---|
| 缓存同一步内的 `get_zone_temp_stats`（234 次/步 → ~78） | ~10% | 中：状态在步内会变，缓存键必须是状态版本号 |
| 缓存 `is_weekend`/时区换算（474 次/步 → ~2） | ~2.6% | 低：纯时间函数，可安全 memo |
| 复用稀疏矩阵的符号分解 / 换 `splu` 参数 | 最多 39% | **高**：浮点结果会变，分数不可比 |
| 降低网格分辨率 | 大 | **高**：物理变了 |

**建议**：如果只是训练（不需要和官方分数逐位对齐），上面第 1、2 条值得做；如果要对齐官方分数，**到此为止**。

---

## 7. 文件

| 文件 | 作用 |
|---|---|
| `analysis/profile_step.py` | 每步耗时拆解 + 函数级 cProfile |
| `analysis/check_lean_equiv.py` | 验证 lean 循环与 tracker 路径逐位一致 |
| `tools/run_parallel.py` | 多进程批量评测，输出兼容 `score_leaderboard.py` |
| `tools/subproc_env.py` | 给 PPO 用的 N 进程向量化环境 + 吞吐基准 |
| `analysis/reconcile.py` | 官方基线 vs 修复版实测的对账 |

基准跑法：

```powershell
& $vpy D:\smart-building\tools\subproc_env.py 16    # 16 进程吞吐基准
```
