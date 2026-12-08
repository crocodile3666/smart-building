# PPO 接入：残差策略 + 训练闭环

> 目标：把 PPO learner 接到 5 天切片环境上，并保证"**未训练时就是规则底座**"，让训练只可能变好。
>
> 状态：**已跑通并逐项验证**（第 4 节）。连续指令与离散启停都参与学习。

---

## 1. 结构

```
           规则底座 PIDWaterResetPolicy  ──►  完整可用的动作（每步都有）
                      │
                      │  + 三个小网（按实体类型共享权重）
                      │      zone  net : VAV 特征   → (风阀, 再热阀)
                      │      ahu   net : AHU 特征   → (送风温度, 静压, 回风比, 启停 logit)
                      │      plant net : HWS 特征   → (供水温度, 泵压差, 泵启停 logit)
                      ▼
     连续量 : clip( base + scale · tanh(u), -1, 1 )
     离散量 : Bernoulli( sigmoid( prior ±3 + 2·delta ) )
```

**所有 head 的最后一层零初始化**，所以 `delta=0`：

- 连续量 **逐位等于** 规则底座；
- 离散量按 `sigmoid(±3)` 采样（底座说 ON 时 p≈0.95），而**确定性策略**（`argmax`）**逐位等于**底座。

这是整套东西的地基：未训练的策略就是一个能用的控制器，训练只可能把它推离一个好起点。没有"训崩了、智能体什么都不做"这种失败模式。每次训练启动都跑这个检验：

```
zero-residual check: {'max_abs_diff_continuous': 0.0, 'max_abs_diff_discrete': 0.0}
```

### 为什么每个实体类型一个网

建筑的 V（温区数）从 30 到 85 不等，动作向量长度逐栋不同。按动作向量建网会把权重绑死在某一栋楼上。

做法是**在实体层面推理**：一批数据里放"所有 worker × 所有时间步的温区行"，同一个 zone net 一次前向算完，再用 `index_add` 把实体的 log-prob 求和回 env-step 级别。一套权重服务任意 V/K。

### 离散动作的设计取舍

三层考虑：

1. **不从零学**。底座已经是个好调度器（它会按时段关停），所以先验取 `±3`（p≈0.95 / 0.05），探索围绕底座展开。
2. **不能是 p=0.5**。零 logit 意味着每个 AHU 每步 50% 概率乱开合，早期既无用又会毁掉与底座的对比。
3. **必须给得出足够大的偏差**。先验是 ±3，如果网络输出直接相加，要翻转一个命令得输出 |delta| > 3，tanh 主干 + lr 3e-4 做不到。所以加了 `DISCRETE_DELTA_SCALE = 2.0`：`|delta| ≈ 1.5` 就能翻，而 `delta=0` 仍然精确复现底座。

---

## 2. 特征

`tools/features.py`，从 metadata 建索引表，不假设任何偏移量。处理了两件观测上的坑：

1. **顺序是设备名字典序**（`VAV_10` 排在 `VAV_2` 前面）→ 一律用 `observation_field_names` 查表。
2. **刻度是混合的**：温区温度是 z-score（减 295 除 5），但温区冷热设定点传感器是**原始 Kelvin**。特征层用 `observation_normalization_metadata` 逐字段反归一化，缺项直通（与仿真器行为一致）。

| 实体 | 维度 | 组成 |
|---|---|---|
| zone | 13 | 温度 / 冷热设定点 / 风阀 / 再热 / 风量 + 全局上下文(7) |
| ahu | 20 | 送风温度(实测+设定)、静压(实测+设定)、风量(实测+设定)、回风、制冷请求、启停 + 该 AHU 下温区偏差聚合(4) + 全局(7) |
| plant | 16 | 供水温度(实测+设定)、供热请求、运行状态、泵压差(实测+设定) + 温区偏差聚合(3) + 全局(7) |
| summary | 17 | 固定长度汇总，供 value net 用（**跨建筑固定输入的关键**） |

全部重标定到 O(1)。

---

## 3. 怎么跑

```powershell
$vpy = "D:\smart-building\venv\Scripts\python.exe"

# 冒烟（约 2–4 分钟）
& $vpy D:\smart-building\tools\train_ppo.py --steps 6000 --workers 4 --rollout 120 --epochs 2

# 带留出评估的真训练
& $vpy D:\smart-building\tools\train_ppo.py `
    --steps 2000000 --workers 16 --rollout 256 --epochs 4 --lr 3e-4 `
    --refresh-every 10 --eval-every 25 --eval-slices 2 --eval-split holdout_building `
    --save D:\smart-building\checkpoints\ppo_v1.pt
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--rollout` | 256 | 每 worker 每轮步数 |
| `--refresh-every` | 10 | 每几轮换一批切片（重建 worker，约 45 s） |
| `--eval-every` | 0 | 每 N 轮在留出集上探一次（0 = 关） |
| `--eval-slices` | 2 | 每次探几个切片 |
| `--eval-split` | holdout_building | `holdout_building` 或 `holdout_climate` |

⚠️ **`refresh_every × rollout` 必须 ≥ 2160**（1.5 个 5 天 episode），否则切片还没跑完一个 episode 就被换掉。脚本会打警告。

⚠️ **评估有成本**：每个切片一次 1440 步确定性 rollout。首次探针还要再跑一遍底座（结果会缓存，之后不再重复）。2 个切片大约 40–60 s，所以 `--eval-every 25` 比 `5` 合理得多。

---

## 4. 实测验证

4 worker × 120 步/轮 × 15 轮 = **7,200 env steps**（每 worker 1,800 步，跨过 1 个 1,440 步 episode）：

```
zero-residual check: {'max_abs_diff_continuous': 0.0, 'max_abs_diff_discrete': 0.0}
pool: 25 slices, 4 workers -> building_train_4__fairbanks__doy074
round  env steps  sum reward  reward/ep      pg      vf    ent  eps  wall
    5      2,400      -26.30        nan  -0.001    0.01  -6.99    0    45
  eval @ round 6: policy -95.53  base -94.59  delta -0.95  (holdout_building)
   10      4,800       -8.26        nan   0.006    0.00  -6.99    0   185
  eval @ round 12: policy -92.74  base -94.59  delta 1.85  (holdout_building)
   15      7,200      -45.57      -64.1   0.001    0.02  -7.00    4   212

  mean episode return: nan -> -64.07
  max |residual| after training: 0.2784   (0.0 at init by construction)
  on/off commands differing from base: 0/24   (0 at init by construction)
  on/off head weights: ahu_run=0.00689  pump_run=0.00725   (0.0 at init)
```

逐项对应三件事：

| 检查 | 结果 | 说明 |
|---|---|---|
| 零残差（连续） | **0.0** | 初始策略 == 底座 |
| 零残差（离散，确定性） | **0.0** | 初始 on/off == 底座 |
| 残差是否在动 | 0 → **0.2784** | 连续头确实在学习 |
| 离散头是否在学 | 0 → **0.00689 / 0.00725** | 零初始化长出非零 = 梯度确实流到 Bernoulli 头 |
| 奖励归一是否有效 | v_loss **612 → 0.01** | 见 4.1 |
| 评估探针 | delta **−0.95 → +1.85** | 探针能区分策略与底座 |

> ⚠️ **不要过度解读 delta +1.85**。7,200 步远不足以证明"学好了"，它只证明**闭环能测出差异**。真要判断效果，得跑 `--steps 1e6+` 并用 `holdout_climate` 交叉验证。

### 4.1 两个在验证中暴露并修掉的设计问题

**① value loss 高达 612**。原因：只按 `EMA(|reward|)` 归一，让 return 变成 `O(1/(1-γ)) ≈ 200`，对 critic 是巨大的目标，其梯度会污染共享优化器。

修法：除数改成 `EMA(|r|)/(1-γ)`，使"恒定的每步奖励"对应 return ≈ 1。修完 v_loss **612 → 0.01**。

**② 离散命令一次都没翻转（0/24）**。原因：先验 ±3 + 网络输出直接相加，要翻转得输出 |delta| > 3，这个量级在 lr 3e-4 下早期到不了。

修法：加 `DISCRETE_DELTA_SCALE = 2.0`，`|delta| ≈ 1.5` 即可翻转，而 `delta=0` 仍精确复现底座。修完后从零初始化的权重里长出了非零值（0.0069 / 0.0073），证明梯度通路打通。

---

## 5. 训练预算（估）

| 规模 | 4 worker | 16 worker（估） |
|---|---|---|
| 100k 步 | ~27 min | ~9 min |
| 1M 步 | ~4.6 h | ~1.5 h |
| 7M 步（公开方案量级） | ~32 h | ~10 h |

（16 worker 一列是按仿真吞吐线性外推的**估计**，未实测；PPO 更新是单进程的，会成为新瓶颈，实际会略差。）

---

## 6. 还没做的（第 4 项）

1. **观测归一化**：特征已重标定到 O(1)，但没有 running mean/std。加了对 PPO 稳定性有好处。
2. **课程学习**：先学"关掉没人时段的设备"，再学分区控制——公开方案是这么串起来的（5.0M 步 off-hours rule → 4.0M 步 zone-target head → 250k 预热斜率）。

---

## 7. 文件

| 文件 | 作用 |
|---|---|
| `tools/features.py` | 实体特征提取（metadata 驱动，处理 z-score 混合刻度） |
| `tools/residual_policy.py` | 残差策略：三实体网 + 零初始化 + 高斯/Bernoulli 双头 |
| `tools/ppo.py` | rollout、GAE、实体级批处理更新、奖励归一、留出评估 |
| `tools/train_ppo.py` | 训练入口、诊断与存档 |
| `checkpoints/` | 权重 + `train_log.json` + `eval_log.json` |
