# NeurIPS 2026 Smart Buildings 竞赛分析

> 分析对象：`neurips-2026-smart-buildings.zip`（Kaggle 竞赛数据资产，327 文件 / 120.03 MB）+ Kaggle 竞赛页 + 官方 starter kit 仓库 + 论文 arXiv:2610.18511 + 社区讨论/PR。
>
> 证据标记：**✅** = 已在代码/数据中核实，或**在真实仿真器上实跑验证**；**🔶** = 外部来源（官网/论文/PR/讨论）；**⚠️** = 提示/风险。
>
> **2026-11-19 更新**：已在 `D:\smart-building\venv` 装好官方依赖（清华源），仿真器可运行。附录 C 列出验证状态，附录 D 是可用的一键搭建步骤。
>
> 所有历史排行榜分数均在官方 buggy 仿真器上产生，见第 9 节。

---

## 0. 结论速览

| # | 结论 |
|---|---|
| 1 | **这不是"预测标签"的竞赛。** 没有测试集 CSV，你提交的是一个 Python 控制器类，Kaggle 在隐藏建筑上把它跑完 30 天仿真再打分。 |
| 2 | **指标是"离理想的距离"**：`score = mean(|每步奖励|)`，越低越好，0 = 完美舒适且零能耗（不可达）。基线区间 **0.054 – 0.225**，公开榜首约 **0.011**。 |
| 3 | **舒适项（权重 0.6）是分数的绝对主导**，而且惩罚**无上界**（超出舒适带 5 K 后二次增长）。一个被放弃的温区可以单独决定整个 episode。 |
| 4 | **最大的工程陷阱是动作/观测布局**：连续动作是**交错的**（`[温度,静压,回风, 温度,静压,回风, …]`），归一化 0 是量程**中点**而不是"关"，水泵压差被归到 `pressure_indices` 里。硬编码索引的策略会"看起来能跑"却驱动错的执行器。 |
| 5 | **最大风险不在算法而在评测基准**：官方确认的仿真器能量核算 bug（PR #2 水箱、PR #3 回风混合）会让公开榜失真；官方目标是**最终私有评测使用修正版**。你 zip 里的仿真器**已经包含修正**，但公开榜的历史分数不是。 |
| 5b | **官方参考基线也已过期**：`baseline_returns.json` 生成于 2026-10-13，三个物理修复在 2026-11-16 才合并，从未重算。我在修复版上复现最冷场景，`pid_water` 差了 **−42.6%**，且在该场景从"第二好"掉到**最差**（连 `bang_bang` 都不如）。见 9.4。 |
| 6 | **可复现的最优路径**：手写规则底座（夜间停机 + 分区 PI + 送风温度调制）+ 小残差网络微调，实体共享权重（每 zone / 每 AHU / 每 plant 各一个网）。公开最强方案走的就是这条路，且在**笔记本 CPU** 上训练。 |
| 7 | **建筑数远小于想象**：训练 6 栋（30–85 个温区）+ 30 个场景；隐藏集 6 栋 × 5 个**新气候站**。可无限程序化生成新建筑——这是这个竞赛最被低估的杠杆。 |

---

## 1. 竞赛档案（🔶 官网）

| 项目 | 内容 |
|---|---|
| 名称 | Smart Buildings Competition（NeurIPS 2026 Competition Track） |
| 主题 | 可迁移的 HVAC 控制策略 / 建筑基础模型（building foundation model） |
| 主办 | University of Washington；与 NSF AI Institute in Dynamic Systems、Harvard、Columbia、Kajima Corporation 合办 |
| 平台 | Kaggle，**Community Code Competition** |
| 奖金 | **$40,000** 总额：主榜 $25,000（1st $5,750 / 2nd $3,750 / 3rd $3,000 / 4th–8th 各 $2,500）+ 论文奖 $15,000 |
| 合办奖励 | 获胜方案有机会在**三栋真实建筑**上测试 |
| 规模（11-19 采样） | 2,227 报名 / 907 参与者 / 834 队伍 / 9,417 次提交 |
| 数据 | 327 文件，120.03 MB，114 列，类型 py/yaml/npy 等 |
| 公开榜 | 用约 **33%** 测试数据；最终用其余 67% |

### 时间线

| 日期 | 事件 |
|---|---|
| 2026-10-13 | 开赛 |
| 2026-11-13 | 第一轮论文提交（NeurIPS poster 轮） |
| 2026-12-13 | NeurIPS Workshop（巴黎） |
| 2027-01-03 | 报名/组队合并截止（须在此前接受规则） |
| 2027-01-15 | **最终提交截止（主榜 + 最终论文奖）** |

### 运行约束（🔶 submission 页，非常关键）

- CPU / GPU notebook **各 ≤ 9 小时**，**无网络**，允许公开外部数据与预训练权重。
- 每个场景**第一步 15 分钟**（加载模型），之后**每步 60 秒**。
- 整次提交必须在**一个 Kaggle session** 内跑完。
- 每个场景都**重新构造** policy → 跨场景无法携带状态（设计如此）。
- 动作必须落在 action space 边界内；**NaN 不会被边界检查拦住，会污染整个 episode**。
- 引用留出配置或天气 = **取消资格**。

---

## 2. 任务定义：你究竟在优化什么

```
Policy.__init__(building_meta_data, action_spec)   # 每栋楼调用一次
Policy.get_action(obs) -> {continuous_action, discrete_action}   # 每 5 分钟调用一次
```

- 每个场景 = 1 栋建筑 × 1 段天气 × **30 天 × 300 s = 8,640 步**，**每一步都计分**，无预热期。
- 隐藏评测 = **6 栋未见建筑 × 5 个未见气候站 = 30 个场景**，等权平均。
- 泛化是**双维度**的：既要换建筑（尺寸、层数、布局、围护结构、AHU 拓扑），也要换气候（5 个训练站以外的新站）。
- 仿真器**确定性**（同策略同场景逐 bit 可复现），所以每个 (建筑, 天气) 只跑一次，不重复采样。

这与常规 Kaggle 表格/NLP 赛的根本区别：**没有过拟合点**。你无法记住测试集，只能写出一个"可迁移的控制律"。

---

## 3. zip 里到底有什么（✅ 全量核对）

```
kit/
├── kaggle_evaluation/          # Kaggle 推理网关（gRPC relay，20+ 文件）
│   ├── smart_buildings_inference_server.py   # ← 提交物入口
│   ├── gateway.py                            # ← 本地重放/仿真驱动
│   └── remote_game_drivers/                   # gymnasium/pettingzoo/shimmy 桥
└── smart_buildings/
    ├── smart_control/
    │   ├── environment/        # Gym 环境（environment.py 65 KB）
    │   ├── simulator/          # 物理仿真器（30+ 文件，含 building/ahu/vav/boiler/pump）
    │   ├── reward/             # 奖励与电价/气价/碳模型
    │   ├── models/             # 基类
    │   ├── proto/              # protobuf 定义
    │   └── utils/              # floor_generator 72 KB、scenario_generator 87 KB、能耗工具
    ├── baselines/              # 6 个参考控制器（transfer/bang_bang/fixed_setpoint/pid/pid_plus/all_off）
    ├── buildings/              # 6 个建筑定义 yaml
    ├── weather/                # 48 条气象 strip + 6 个站点的 8760 小时 CSV
    ├── training_scenarios/     # 30 个场景（config.gin + config.yaml + floor_plan.npy + zone_map.npy）
    ├── evaluation_scenarios/   # 1 个样例场景
    ├── evaluate.py             # 本地评测器（含 POLICY_MAP）
    ├── run_environment.py      # 单场景冒烟测试
    ├── run_floor_generator.py  # 程序化生成新建筑
    ├── run_scenario_generator.py
    └── check_return_air.py     # 审计仿真器能量平衡（PR #3 附带）
```

### 与 GitHub 仓库的差异（✅ 已用 `starter-kit-main.zip` 全量比对）

Kaggle 数据资产（327 文件）与 GitHub 仓库（355 文件）的差异**只有两处方向**：

| 方向 | 内容 | 说明 |
|---|---|---|
| Kaggle 侧**多出** | `kaggle_evaluation/`（35 个文件） | 提交用的推理网关，只有 Kaggle 需要 |
| Kaggle 侧**多出** | `evaluation_scenarios/`（1 个场景） | 公开自检场景 |
| GitHub 侧**多出** | 根目录 12 个文件 + `images/` | 见下表 |

GitHub 根目录多出的文件（我已全部复制进 `D:\smart-building\kit`）：

| 文件 | 影响 |
|---|---|
| `baseline_returns.json` | 四个基线在 30 个场景上的官方分数（**但已过期，见 9.4**） |
| `score_leaderboard.py` | 本地榜分计算器（含 `BASELINES` 定义与步数守卫） |
| `pyproject.toml` / `environment.yml` / `uv.lock` / `Dockerfile` | 依赖清单 → 本地跑仿真器必需 |
| `check_scales.py` | 校验每个场景的奖励分母是否等于 `c·K` |
| `README.md` / `LICENSE` / `NOTICE` / `images/` | 文档与许可 |

**关键结论（✅ SHA-256 逐文件核对）**：`smart_buildings/` 与 `kaggle_evaluation/` 下**所有同名文件字节完全相同，零差异**。
→ **不存在"GitHub 版比 Kaggle 版新"的情况**：Kaggle 数据里的仿真器**已经**包含 PR #2 / #3 / #5 的修复。

### zip 里的仿真器已是"修正后"版本（✅）

我 grep 到了 PR #2 和 PR #3 合并后的代码痕迹：

- `boiler.py` 有 `energy_balance: bool = True` 参数与 `apply_heat_draw()`
- `hot_water_system.py` 有 `energy_balance` 属性与 `apply_heat_draw()`
- `simulator_flexible_floor_plan.py` 有 `_recirculation_temps()`（回风按**风量**而非面积混合）
- 附带测试文件 `boiler_energy_balance_test.py`、`return_air_mixing_test.py`、`run_floor_generator_test.py`（PR #5）

详见第 9 节。

---

## 4. 动作空间（✅ 代码 + gin 核实）

### 4.1 形状

设 `K` = AHU 数量，`V` = 温区（VAV box）数量：

| 动作 | 类型 | 形状 | 范围 |
|---|---|---|---|
| `discrete_action` | int32 | `(K+1,)` | `{0,1}`，K 个 AHU 启停 + 1 个热水泵 |
| `continuous_action` | float32 | `(3K+2+2V,)` | `[-1,1]` |

例：`building_train_1`（K=4，V=39）→ 离散 5，连续 **92**；`building_train_8`（K=3，V=30）→ 离散 4，连续 **71**。
> 🔶 公开 notebook 独立报道 `building_train_8` 为 `continuous (71,)`、`on/off (4,)`、`zones 30`、`air handlers 3` — 与公式完全吻合，**可作为公式正确性的交叉验证**。

### 4.2 交错布局（最大的坑之一）

`device_action_tuples` 在 gin 里的顺序（✅ `config.gin` L517–537）：

```
('ahs', 'ahu_1_supervisor_run_command'),          ← 离散
('ahs', 'ahu_1_supply_air_temperature_setpoint'), ← 连续 0
('ahs', 'ahu_1_supply_air_static_pressure_setpoint'), ← 连续 1
('ahs', 'ahu_1_recirculation_percentage_command'),    ← 连续 2
('ahs', 'ahu_2_...'), ... ('ahs', 'ahu_K_...'),
('hws', 'supervisor_run_command'),                ← 离散
('hws', 'supply_water_temperature_setpoint'),     ← 连续 3K
('hws', 'differential_pressure_setpoint'),        ← 连续 3K+1
```

然后 `zone_action_fields = ['supply_air_damper_percentage_command', 'reheat_valve_percentage_command']` 被**追加**到末尾（`environment.py:518-524`），每个 VAV 两个。

所以连续向量是：

```
[temp_0, press_0, recirc_0, temp_1, press_1, recirc_1, …, temp_{K-1}, …, 
 water_temp, water_dpress,                      ← 3K, 3K+1
 damper_VAV1, reheat_VAV1, damper_VAV2, …, damper_VAVV, reheat_VAVV]
```

**必须**通过 metadata 的索引表散写，不能按偏移量猜：

| metadata 键 | 类型 | 含义 |
|---|---|---|
| `temp_indices` | `list[int]` | 各 AHU 的送风温度槽位（长度 K，按 AHU 序） |
| `pressure_indices` | `list[int]` | **长度 K+1**：各 AHU 静压 + **最后一个是水泵压差** |
| `recirculation_indices` | `list[int]` | 各 AHU 回风比例（长度 K） |
| `water_indices` | `list[int]` | 供水温度（长度 1） |
| `zone_action_indices` | `dict[str, dict[str, int]]` | `"VAV_7" -> {"supply_air_damper_percentage_command": idx, "reheat_valve_percentage_command": idx}` |

> ⚠️ **`pressure_indices` 藏了水泵压差**。`get_action_indices()`（`evaluate.py:301-341`）按 `"pressure" in action_name` 归类，而水泵的动作叫 `differential_pressure_setpoint`，于是它落进 `pressure_indices` 的**最后一位**，而不是 `water_indices`。基线 `pid_plus.py` 就是靠 `pressure_indices[-1] if len(pressure_indices) > n_ahu` 拿到它。你若按"water_indices 有两个"的直觉写，就会把水泵压差写到 AHU 静压槽里。

**实测确认**（`building_train_1`，K=4，连续动作 92）：

```
temp_indices          = [0, 3, 6, 9]
pressure_indices      = [1, 4, 7, 10, 13]      ← len 5 = K+1，末位 13 是水泵压差
water_indices         = [12]                   ← 只有供水温度
recirculation_indices = [2, 5, 8, 11]
zone_action_indices   = 39 个设备，VAV_1 -> {damper: 14, reheat: 15}
```

（`building_train_8`，K=3：`pressure_indices = [1,4,7,10]`、`water_indices = [9]`、zone 从 11 开始。）

### 4.3 `[-1,1]` → 物理量映射（✅ `config.gin` L318–350）

映射公式：`native = (a + 1)/2 · (max − min) + min`（`bounded_action_normalizer.py:78-84`）

| 动作 | min | max | 单位 | `a=0`（零点） |
|---|---|---|---|---|
| 送风温度 `supply_air_temperature_setpoint` | **285** | **305** | K | 295 K (21.9 °C) |
| AHU 静压 `static_pressure_setpoint` | **0** | **2000** | Pa | 1000 Pa |
| 回风比例 `percentage_command` | 0.0 | 1.0 | 比例 | **0.5（半回风）** |
| 供水温度 `supply_water_temperature` | **310** | **350** | K | 330 K (56.9 °C) |
| 水泵压差 `differential_pressure_setpoint` | 0 | 20 | （相对单位） | 10 |
| VAV 风阀 `percentage_command` | 0.0 | 1.0 | 比例 | **0.5（半开）** |
| VAV 再热阀 `percentage_command` | 0.0 | 1.0 | 比例 | **0.5（半开）** |
| 离散 `run_command` | 0 | 1 | 0=OFF / 1=ON | — |

> ⚠️ **零动作 ≠ 关停**（`transfer_policy.py:142-145` 明确警告）。出厂模板返回全 0，实际含义是"每个风阀半开、每个再热阀半开、静压 1000 Pa、送风 295 K"——既费能又不保舒适。
>
> ⚠️ **另一处不显眼的不一致**：`floor_generator.py` 里的模板把 AHU 静压上限定为 **20000 Pa**，而 `scenario_generator.py`（生成这 30 个场景所用的）用 **2000 Pa**。以 `config.gin` 为准是 **2000**。自己生成建筑时若走不同模板，归一化刻度会差 10 倍。

### 4.4 仿真器强制执行的物理下限（✅ `config.gin` L155–164）

```gin
min_damper_setting  = 0.1     # 每个 VAV 风阀至少 10% 开
min_static_pressure = 200.0   # 运行中的 AHU 静压不低于 200 Pa
max_recirculation   = 0.7     # 回风比例上限 70%
```

三者在代码里同时生效，注释解释得很清楚：**"关掉一切"不是省能策略**。指挥低于下限不报错，你只会拿到下限值。

> ⚠️ 注意 `config.yaml` 里的 `recirculation_ratio: 0.3` 是**初始设定值**，不是上限；上限是 `max_recirculation = 0.7`。这两个数字很容易被读反。

### 4.5 物理事实：AHU 只会制冷（✅ `transfer_policy.py:75-103`）

```
supply_air = min(mixed_air, 你设的送风温度)
mixed_air  = r·return_air + (1−r)·outside_air,   r ≤ 0.70
```

因为最冷可命令 285 K、回风约 293 K、`r ≤ 0.7`，所以当 **室外 < −6.8 °C** 时，混合风本身就比你能命令的最冷值更冷 → **送风温度这个动作彻底失效**。

| 站 | 室外范围 | 送风设定"失效"占比 |
|---|---|---|
| singapore | 22.9 – 34.0 °C | 0.0% |
| phoenix | 0.4 – 46.1 °C | 0.0% |
| atlanta | −3.9 – 35.0 °C | 0.0% |
| denver | −21.1 – 37.2 °C | ~3% |
| fairbanks | −42.0 – 28.9 °C | ~30% |

（✅ 我用 `weather/csv/*.csv` 复算：fairbanks 全年 36.0% 小时 < −6.8 °C；文档给 31.5% 是"评分窗口"口径。）

**全部热量来自 VAV 再热盘管 + 燃气锅炉。** 所以：**冷天真正的杠杆是供水温度 + 再热阀；热天送风温度是最强杠杆。**

---

## 5. 观测空间（✅ 代码核实 + 交叉验证）

### 5.1 长度公式（我推导并用两个独立数据点验证）

```
obs_len = 6·V + 15·K + 7 + 51  =  6·V + 15·K + 58
```

| 组成部分 | 每单元字段数 | 说明 |
|---|---|---|
| VAV box × V | **6** | 见下表 |
| AHU × K | **15**（含被控气候控制器的室外气温） | 见下表 |
| HWS（热水系统）× 1 | **7** | 见下表 |
| 辅助特征 | **51** | 24 (hod sin/cos ×12) + 24 (dow sin/cos ×12) + 3 |

验证（✅ **已在装好依赖的真实仿真器上实跑确认**）：
- `building_train_1`：6×39 + 15×4 + 7 + 51 = **352** ✅ 实测输出 `observation size : 352`
- `building_train_8`：6×30 + 15×3 + 7 + 51 = **283** ✅ 实测输出 `observation size : 283`

> ⚠️ **文档 bug（已实测确认）**：`transfer_policy.py:114` 写"271 for building_train_8"，真实值是 **283**。又一个"kit 文档有陈旧数字"的实例（对照第 12 节）。

### 5.2 字段清单

**每 VAV box（6）**
```
reheat_valve_percentage_command              # 再热阀实际开度
supply_air_damper_percentage_command         # 风阀实际开度
supply_air_flowrate_setpoint                 # 该 zone 风量设定
zone_air_cooling_temperature_setpoint_sensor # 制冷设定点
zone_air_heating_temperature_setpoint_sensor # 制热设定点
zone_air_temperature_sensor                  # 温区气温
```

**每 AHU（15）**
```
cooling_request_count                        # 该 AHU 下请求制冷的 zone 数
supply_air_static_pressure_setpoint / _sensor
supply_air_flowrate_setpoint / _sensor
supply_air_temperature_setpoint / _sensor
supply_fan_run_command / exhaust_fan_run_command
supply_fan_speed_percentage_command / discharge_fan_speed_percentage_command
outside_air_flowrate_sensor
outside_air_temperature_sensor
supervisor_run_command
recirculation_percentage_command
```

**HWS（7）**
```
supply_water_temperature_setpoint / _sensor
heating_request_count
supervisor_run_command / run_status
differential_pressure_setpoint / _sensor
```

**辅助（51）**：`hod_sin_000..hod_cos_011`（12 组 sin/cos）、`dow_sin_000..dow_cos_011`、`comfort_mode_now`、`comfort_mode_soon`、`num_occupants`。

> 注意 `num_hod_features = 12`、`num_dow_features = 12`（✅ gin L489–490），比通常的 1 组 sin/cos 多得多——一天被编码成 12 个谐波。

### 5.3 顺序规则（也解释了为什么不能按位置切片）

`_get_observation_spec_single_timeseries()`（`environment.py:1153-1183`）：
1. 设备按 **`device_id` 字符串排序**
2. 每个设备内字段按**字母序**排列
3. 最后追加辅助特征

因为 `device_id` 是字符串排序：`"VAV_1", "VAV_10", "VAV_11", …, "VAV_2", …`（字典序，不是数字序）会排在 `"ahu_1"` 之前（大写 `V` < 小写 `a`）。**所以温区编号在观测里的位置顺序不是 1..V**。唯一安全的做法：`observation_field_names` 建索引表。

### 5.4 ⚠️ 观测是"Z-score + 原始值"的混合物（**已实测确认**）

机制（✅ 代码核实 + 实跑确认）：`StandardScoreObservationNormalizer._get_normalization_constants()` 用**裸测量名**（不带设备前缀，如 `zone_air_temperature_sensor`）做查表，命中不到就回退到 `mean=0, variance=1`（**等于原值直通**）。注意查表的 key 是**裸名**，而扁平向量里的标签是带设备前缀的 `VAV_1_zone_air_temperature_sensor` —— 两者不是一回事。

**真正被标准化的字段（查表命中的，共 10 个）**：

| 字段 | mean | std | 含义 |
|---|---|---|---|
| `zone_air_temperature_sensor` | 295.0 | 5.0 | 温区温度 |
| `supply_air_temperature_sensor` | 290.0 | 5.0 | 送风温度 |
| `supply_air_temperature_setpoint` | 290.0 | 5.0 | 送风设定 |
| `outside_air_temperature_sensor` | 295.0 | 10.0 | 室外气温 |
| `cooling_request_count` | 50.0 | 50.0 | 制冷请求数 |
| `differential_pressure_setpoint` | 10.0 | 6.0 | 泵压差 |
| `run_status` | 0.5 | 0.5 | 运行状态 |
| `supervisor_run_command` | 0.5 | 0.5 | 启停命令 |
| `supply_air_damper_percentage_command` | 0.5 | 0.5 | 风阀 |
| `reheat_valve_percentage_command` | 0.5 | 0.5 | 再热阀 |

**原值直通（未标准化）**：温区制热/制冷设定点传感（**原始 Kelvin**）、所有静压（Pa）、所有风量、`recirculation_percentage_command`（0–1）、`supply_water_temperature_setpoint` / `_sensor`（原始 K）、`heating_request_count`、风扇命令与转速、`num_occupants`（原始人数）。

**实跑证据**（`building_train_1/fairbanks_1`，reset 后立即读观测）：

| 字段 | 观测值 | 判定 |
|---|---|---|
| `zone_air_temperature_sensor` | **−0.200** | 已标准化：`(294−295)/5 = −0.2` ✓ |
| `zone_air_heating_temperature_setpoint_sensor` | **294.000** | **原始 Kelvin** |
| `zone_air_cooling_temperature_setpoint_sensor` | **297.000** | **原始 Kelvin** |
| `supply_air_damper_percentage_command` | **−0.800** | 已标准化：`(0.1−0.5)/0.5 = −0.8`（0.1 是通风下限） |
| `supply_air_flowrate_setpoint` | **2.000** | 原始（= `vav_max_air_flowrate`） |
| `hws_supply_water_temperature_setpoint` | **340.000** | **原始 Kelvin** |
| `hws_supply_water_temperature_sensor` | **340.000** | **原始 Kelvin** |

**为什么重要**：温区温度是 `(T−295)/5`，而同一个 zone 的制热/制冷设定点是原始 K。把两者当同一尺度直接比较，舒适带会被误判 **5 倍**。
**正确做法**：用 `building_meta_data["observation_normalization_metadata"]` 逐字段反归一化，**缺项按 1:1 直通**（metadata 里只有那 10 个有值）。

> ✅ 附带确认：gin 里有 **3 个死条目**从不命中，永远是直通——`supply_water_setpoint`（真实测量名是 `supply_water_temperature_setpoint`）、`supply_air_heating_temperature_setpoint`、`supply_air_cooling_temperature_setpoint`（后两个名字在 AHU/VAV 的可观测量里都不存在）。上面 `340.000` 原值就是 `supply_water_setpoint` 死掉的直接证据。

### 5.5 没有的东西

❌ 没有天气标签、月份、站点名、建筑 ID、季节指示。
气候只能从 `outside_air_temperature_sensor` + 建筑状态 + 时刻推断。这是**故意的**，也是"可迁移"的核心要求。

---

## 6. 奖励与评分（✅ 代码逐行核实）

### 6.1 每步奖励

```python
r_t = (0.6·N_p − 0.2·N_e − 0.2·N_c) / (0.6 + 0.2 + 0.2)     # 分母 = 1.0
```

| 项 | 定义 | 范围 |
|---|---|---|
| `N_p` 舒适 regret | `(P_actual − P_min)/(P_max − P_min) − 1` | `(−∞, 0]`，**无下界**；占用为 0 时**强制 0** |
| `N_e` 能耗成本 | `(C_elec + C_gas)/(C_elec_max + C_gas_max)` | `[0, +∞)`，**不截断** |
| `N_c` 碳排 | `(E_elec + E_gas)/(E_elec_max + E_gas_max)` | `[0, +∞)`，**不截断** |

`N_p` 的物理含义非常干净：**它就是占用人数加权的平均舒适缺口**（因为 `P_max` 的分子分母都与 `300 $/人·h · 人数 · Δt` 成正比，被约掉了）。

### 6.2 舒适项的三段式惩罚（`w = productivity_deviation_ref = 5.0 K`）

```
d = max(0, T − T_cool, T_heat − T)          # 只取一条边界的越界量

shortfall = 0                                    d = 0        （带内）
          = d / 5                                0 < d ≤ 5 K  （线性）
          = 1 + ((d − 5)/5)²                     d > 5 K      （二次，无上界）
```

| 越界 d | 生产力因子 `1−shortfall` | 备注 |
|---|---|---|
| 0 K | **+1.000** | 满分 |
| 1 K | +0.800 | **1 K 出界 = 掉 20%**（线性，不是平方） |
| 3 K | +0.400 | |
| **5 K** | **0.000** | 拐点，生产力归零 |
| 8 K | −0.360 | 开始二次 |
| 15 K | −4.000 | |
| 25 K | −16.000 | |
| 42 K | **−54.76** | 单个温区就能毁掉整个 episode |

**设计意图**（代码注释原文）：有界曲线无法区分"不舒服"与"不可用"，旧的有界形式让"5 K 越界"和"34 K 越界"同分，于是**"干脆不控温"能拿高分**。改成无上界就是为了堵死这条路。

### 6.3 舒适带与时段（✅ 30 个场景完全一致）

| 状态 | 时段（US/Pacific 本地时间） | 制热设定 | 制冷设定 | **带宽** |
|---|---|---|---|---|
| comfort（白天） | 周一–周五 **06:00–19:00** | 294.0 K (20.85 °C) | 297.0 K (23.85 °C) | **3 K** |
| eco（夜间/周末） | 19:00–06:00 及周六日全天 | 289.0 K (15.85 °C) | 298.0 K (24.85 °C) | **9 K** |

三条战术含义：
1. **夜间把温度压到 289 K 不损失任何舒适分**（只要 06:00 前回到 294–297 K）。
2. **占用为 0 时 `N_p ≡ 0`** → 夜间省能是**纯赚**。
3. **冷天最大的失分点在早晨升温**：fairbanks 1 月室外 −21 °C，从 289 K 升到 294 K 很慢，必须在 06:00 前提前数小时点火。

> ⚠️ **日历不一致**（可被利用也可踩坑）：`SetpointSchedule` 的 `holidays` 为空 → 节假日仍按**工作日舒适带**；但占用模型与电价用 `holidays.US()` → 节假日**无人**却维持 3 K 窄带，且享周末电价。结果是节假日白天"白维持一个空楼"。
>
> ✅ **实测印证**：`building_train_1/fairbanks_1` 的起始日是 **2023-01-01（元旦，联邦假日）**，跑 1 天 288 步得到的总奖励是 `all_off 0.00 / pid_water −0.01 / pid −0.17 / bang_bang −0.54 / fixed_setpoint −7.86`。因为当天 `num_occupants` 恒为 0，**舒适项恒等于 0**，剩下的只有能耗账单——`fixed_setpoint`（全天不放宽、7×24 供暖）因此最亏，而 `all_off` 反而是 0。这说明在"无人日"上，节能是**唯一**的得分手段。

### 6.4 占用

- 模型：`RandomizedArrivalDepartureOccupancy`，每温区 `zone_assignment = 2` 人独立马尔可夫链（AWAY↔WORK）。
- 期望到达 09:00、期望离开 16:00（几何分布，p = 1/36 每步）。
- 仅在 `is_work_day`（工作日且非联邦假日）可能上班。
- 加权：**按各温区自己的人数**，不按面积/体积/风量。
  - `building_train_1`：39 温区 × 2 人 = **78 人**，满员舒适价值 **$23,400/h**
  - `building_train_8`：30 × 2 = **60 人**，**$18,000/h**

> ⚠️ 反向陷阱：`N_p` 的分母随 `total_occupancy` 缩放。若只剩 1 个滞留者，**一个人的舒适度等于整栋楼的舒适度**。

### 6.5 电价 / 气价 / 碳排（✅ `reward/` 下核实）

**分时电价**（PG&E 商业，¢/kWh）：

| 时段（本地） | 周一–周五 | 周末 |
|---|---|---|
| 00–05 | 16 | 16 |
| 06–11 | 18 | 16 |
| **12–18** | **20（峰）** | 16 |
| 19–23 | 16 | 16 |

**天然气**：EIA 2020 加州月价，6.76–9.02 \$/Mcf → **0.0231–0.0308 \$/kWh_th**（1 月最贵、8 月最便宜）。

**碳强度**：

| 能源 | kg CO₂ / kWh | 说明 |
|---|---|---|
| 电 | **0.0878 – 0.1047** | Google CFE 24 小时曲线，峰值 15 时，谷值 2 时 |
| 气 | **0.18125**（常数） | 53.12 kg/MMBtu |

**燃料对比（同样 1 kWh 能量）**：

| 指标 | 电 | 天然气 | 比值 |
|---|---|---|---|
| 价格 | 0.16–0.20 \$/kWh | 0.023–0.031 \$/kWh_th | 电贵 **6.5–8.8×** |
| 碳 | 0.088–0.105 kg | 0.181 kg | 气高 **1.9×** |

### 6.6 归一化分母（决定"分数刻度"）

```python
max_electricity_rate   = 80_000 W   × K      # c_electricity_per_ahu
max_natural_gas_rate   = 205_000 W  × K      # c_natural_gas_per_ahu
```

| K | 电分母 | 气分母 | 典型建筑 |
|---|---|---|---|
| 3 | 240 kW | 615 kW | building_train_8 |
| 4 | 320 kW | 820 kW | building_train_1, 7 |
| 6 | 480 kW | 1230 kW | building_train_4 |
| 8 | 640 kW | 1640 kW | building_train_5 |
| 9 | 720 kW | 1845 kW | building_train_2 |

**只随建筑规模缩放，不随气候变化**——所以 cold（燃气供暖）与 hot（电制冷）被强行放进同一把尺子。

**边际交换率**（fairbanks_1、1 月、14 时）：

| 舒适损失 | Δr | 等值电量 | 等值气量 |
|---|---|---|---|
| 1 个温区、2 人、越界 1 K、1 步 | **−0.0031** | 0.57 kWh | 3.7 kWh_th |
| **全楼 39 温区各 1 K、1 步** | **−0.12** | 13.4 kWh | 87 kWh_th |

→ **为省几度电让任何有人的温区掉出 band，都是净亏。**

### 6.7 冷/热气候的主导项不同（✅ 定量）

| | 冷气候（fairbanks/denver 冬） | 热气候（phoenix/singapore 夏） |
|---|---|---|
| 主要执行机构 | 供水温度、再热阀、风阀 | **送风温度**、风阀、静压 |
| 主要燃料 | **天然气**（锅炉） | **电**（冷机 COP 3.5 + 风机） |
| 碳分母构成 | 82% 来自燃气 | 主要来自电 |
| 能源侧主导惩罚 | **碳项（燃气）**，是成本项的 **2.89×** | **成本项（电）**，是碳项的 **3.9×** |
| 舒适失败模式 | 供暖不足 / 早晨升不回来 | 过冷过度制冷 |
| 基线中最差者 | **`bang_bang`** | **`fixed_setpoint`** |

换算成"实际权重"：冷场景 ≈ 0.6 舒适 / 0.06 电费 / **0.34 燃气碳**；热场景 ≈ 0.6 舒适 / **0.31 电费** / 0.09 电碳。

### 6.8 局部最优的陷阱

`energy_scale.py` 的注释给出一条硬边界：**若把分母降到现值的约 1/3 以下，最优策略会重新变成"不控温"**。也就是说当前刻度是刻意调过的，不要试图从奖励函数里找"免费午餐"。

---

## 7. 分数标尺（我复算的基线，可作为你的进度条）

> ⚠️ **前提警告（✅ 已实测，见 9.4）**：本章所有数字来自官方 `baseline_returns.json`，而该文件是 **2026-10-13** 生成的，**早于 2026-11-16 合并的三个物理修复**，从未重算。我在修复版仿真器上复现了最冷场景，`pid_water` 偏差 **−42.6%**、`fixed_setpoint` −8.4%、`pid` −4.3%、`bang_bang` +0.06%。
> **所以本章的绝对值应视为"修复前口径"**，读它的时候要知道真实基线在修复版上更差；相对次序在冷场景也可能被颠倒。

用官方 `baseline_returns.json`（4 个基线 × 30 场景 × 8640 步）按 `mean(|return|/8640)` 复算：

### 7.1 基线总分

| 策略 | 榜分（越低越好） | 相对最优 |
|---|---|---|
| **`pid_water`** | **0.05414** | 1.00× |
| `fixed_setpoint` | 0.06592 | 1.22× |
| `pid` | 0.06736 | 1.24× |
| `bang_bang` | **0.22520** | 4.16× |

> 注意 `bang_bang` 差了一个量级：它在冷天既费气又不准（满功率冲击 + 送风设定失效时仍钉满静压）。

### 7.2 按天气的分布（诊断用，非指标）

| 天气 | `bang_bang` | `fixed_setpoint` | `pid` | `pid_water` | 该场景最优 |
|---|---|---|---|---|---|
| fairbanks_5 | 0.2009 | **0.0170** | 0.0169 | **0.0168** | pid_water |
| atlanta_3 | 0.2544 | 0.0201 | 0.0202 | **0.0200** | pid_water |
| denver_6 | 0.2411 | 0.0202 | 0.0202 | **0.0202** | pid_water |
| atlanta_2 | 0.1761 | 0.0262 | 0.0257 | **0.0241** | pid_water |
| singapore_1 | 0.2763 | **0.0225** | 0.0440 | 0.0256 | fixed_setpoint |
| … | | | | | |
| fairbanks_1 | 0.2871 | **0.1475** | 0.1513 | 0.2117 | fixed_setpoint |
| phoenix_4 | 0.3078 | 0.1997 | 0.1858 | **0.1580** | pid_water |
| singapore_4 | 0.3026 | **0.0238** | 0.1855 | 0.1085 | fixed_setpoint |

**三个关键读数**：
1. **最好场景 ≈ 0.017，最差场景 ≈ 0.31** —— 场景间差 **18 倍**，说明"平均分"会被少数坏场景拖累。
2. **同一策略在不同场景可差 10 倍**（`fixed_setpoint`：fairbanks_5 的 0.017 vs phoenix_4 的 0.200）。
3. **没有单一基线在所有气候都最好**：`pid_water` 赢 17/30 个场景，`fixed_setpoint` 赢 13/30（集中在热气候）。这正是主办方刻意设计的"最强基线也不最强"。

### 7.3 分档（把榜分翻译成"你有多强"）

| 榜分 | 水平 |
|---|---|
| > 0.15 | 不如 `bang_bang` |
| 0.054 – 0.067 | 与手写最优基线持平 |
| 0.02 – 0.03 | 明显超基线（需要真控制逻辑） |
| 0.010 – 0.015 | 公开榜前列 |
| ≈ 0.0074 | 🔶 公开方案在 60 个自生成建筑上的"诚实分数" |
| 0 | 物理不可达（理想） |

---

## 8. 竞争态势（🔶 社区情报）

### 8.1 公开分数

| 来源 | 分数 | 备注 |
|---|---|---|
| 公开 notebook v11（m3r @750k） | **0.01128**（公开榜） | 同一模型在 60 个自生成建筑上是 **0.008607** |
| 同方案 v23 权重 | **0.007405**（自建 60 场景，honest bill） | 公开榜待定 |
| 社区说法 | "低于 0.009（诚实）很难" | 但也有"低于 0.01 是可以做到的" |
| 某队 6 场景开发集 | 0.00931 → 0.00934（修 bug 后） | 修正仿真器对诚实策略≈no-op（0.3%） |

**关键观察**：公开榜比自建测试集**系统性差 30% 左右**（0.01128 vs 0.008607）。原因可能是公开榜的隐藏建筑更难，或历史分数含 bug 红利。

### 8.2 主流方案形态

公开最强方案（拿到了 0.0074 的残差 PPO）结构值得直接借鉴：

```
手写规则底座                          ← 全场表现的下限保障
 ├─ 分区 PI 控制器（zt，"per-zone PI"）
 └─ 非工作时段全停规则
        +
小残差网络（逐实体修正）              ← 只学"往哪偏一点"
 ├─ 每 zone 一个共享网  → 风阀 / 再热阀 / zone 目标温度
 ├─ 每 AHU 一个共享网   → 送风温度 / 静压 / 回风
 └─ 每 plant 一个共享网 → 供水温度 / 泵压差
        ↓
   最后一层零初始化 ⇒ 未训练时 ≡ 规则底座
```

- 网络宽 128、2 层/实体；**权重按实体类型共享**，所以同一套权重能跑任意 K、V 的建筑。
- PPO，6 个仿真 worker，**完整 30 天场景首尾相接**，γ=0.995、GAE λ=0.95、lr 8e-5、clip 0.2。
- 训练量 ~7M 步，**在 CPU 上跑**（约 140–200 步/s，6 worker）。
- 用 2,700 个程序化生成的建筑做泛化。

### 8.3 这个赛道的"元策略"

从上面可以读出这场比赛的真实结构：

1. **规则底座决定下限，学习只做增量**。零初始化残差是个非常聪明的设计——不训练就等于一个能用的控制器，训练只会更好，**不会有"训崩了"的失败模式**。
2. **训练成本意外地低**。不需要 GPU、不需要 9 小时预算，因为环境是轻量解析仿真器而非 EnergyPlus。
3. **泛化的真正来源是"随机生成建筑"**，不是训练那 6 栋。

---

## 9. 最大的风险：仿真器能量核算 bug（必读）

### 9.1 两个已合并的修复

**PR #2 — 热水箱能量平衡**

- 问题：水箱温度按**设定点**以固定速率跟随，而燃气账单也按**设定点**计费，与实际取热无关。于是策略可以"把水箱充热 → 立刻把设定点降到 310 K → 整整几小时免费取热"（账单只有实际供热量的 **0.38×**）。
- 修复：`C·dT/dt = Q_burner − Q_coils − Q_loss`，燃气按 `Q_burner` 计费。
- 效果（fairbanks_1，7 天）：锯齿策略 **−36.0 → −85.5**（即分数恶化 2.4 倍）；物理一致的控制器 −81.9 → −81.6（≈no-op）。

**PR #3 — 回风按风量混合**

- 问题：每个 AHU 按**面积加权**均温回风，但每个 zone 按**自己的风量**换热。风量/面积不均时，回风不携带实际离场空气的焓 → 混合箱**凭空产热/产冷**（负熵）。
- 实测（building_0538/fairbanks_1）：脚本化"给最冷 zone 高风量"的策略在 2 天内**凭空产生 5.6 MWh 热**，而账单只计了 46 kWh；kit 的 PID 基线也有 **+42.75 kW 均值**的凭空热量。
- 修复后两者均为 **0.00 kW**。代价：PID 基线账单锅炉 +15%、风机 +18%。

两处都**已合并**，且你 zip 里的代码**已包含**。

### 9.2 官方口径（🔶 讨论区 749531）

> "**我们的目标是让最终验证跑在修正后的仿真器上。** 在此之前建议保持控制器物理一致，不要依赖这个不一致。实时比赛中更换仿真器并不简单，Kaggle 团队仍在处理。这个问题只影响 1 月结束时的最终排行榜，不影响 11 月的论文轮。"

→ **没有明确承诺** commit 与日期。社区多次要求公开"私有重跑用哪个 commit"，尚未得到确定答复。

### 9.3 对你的三个实际影响

1. **公开榜不可全信**。有队伍报告："一个改动在修正版上提升 0.4%，在公开榜上却差了 4.4%"——凡是触及能量核算的改动，公开榜的运动方向可能是反的。
2. **别用 bug 赚分**。官方明确"目标是修正版"，靠锯齿取热的方案在最终评测有被清零的风险。
3. **建议双仿真器工作流**（社区公认做法）：维护一份原版 + 一份打了 #2/#3 的版本，候选策略两边都跑。诚实策略在两者之间通常只差 0.3–0.5%。

### 9.4 参考基线已经过期（✅ 实测对账，2026-11-19）

这是本节最重要的一条，也是我在装好仿真器后做的一个决定性实验。

**证据链**：

| 事实 | 证据 |
|---|---|
| GitHub main 与 Kaggle 数据 zip 的 `smart_buildings/` **逐文件 SHA-256 完全相同** | 355 vs 327 文件全量对比，零差异（差异只有 Kaggle 侧多出的 `kaggle_evaluation/`、`evaluation_scenarios/`） |
| `baseline_returns.json` **只有一个提交**，2026-10-13 17:41 | GitHub API `commits?path=baseline_returns.json` |
| 三个物理修复的合并提交都在 **2026-11-16** | `a01e18c` PR#5 08:04、`1a2ec6b` PR#2 08:09、`1fb7560` PR#3 08:10 |
| `energy_balance` **未被 gin 覆盖**，默认 `True` | `boiler.py:52` vs gin 里搜不到该键 |

→ **结论：随代码发布的参考基线是在修复前的仿真器上跑的，之后 34 天从未重算。** kit 自带的"参考区间"与 kit 自带的仿真器已经不是同一套东西。

**实测复现 #1**（`building_train_1/fairbanks_1`，8640 步 = 30 天，当前修复版仿真器）：

| 策略 | 官方发布值 | 实测复现值 | 偏差 | 榜分（发布 → 实测） |
|---|---|---|---|---|
| `bang_bang` | −2480.67 | −2479.08 | **+0.06%** | 0.28711 → 0.28693 |
| `fixed_setpoint` | −1274.34 | −1381.65 | **−8.42%** | 0.14749 → 0.15991 |
| `pid` | −1307.06 | −1362.92 | **−4.27%** | 0.15128 → 0.15775 |
| `pid_water` | −1828.90 | **−2607.41** | **−42.57%** | 0.21168 → **0.30178** |

这个场景上的基线排名被完全颠倒：

```
发布值      ： fixed_setpoint < pid < pid_water < bang_bang
实测(修复版) ： pid < fixed_setpoint < bang_bang < pid_water
```

`pid_water` 从"该场景第二好"掉到**最差，连 `bang_bang` 都不如**。

**实测复现 #2**（`building_train_2`，85 温区 / 9 AHU，5 个场景 × 4 策略，已完成 16/20）：

| 策略 | 发布分 | 修复版分 | 4 场景平均偏差 | 最差场景偏差 |
|---|---|---|---|---|
| `bang_bang` | 0.23495 | 0.24210 | **−2.89%** | −4.78% |
| `fixed_setpoint` | 0.09486 | 0.10520 | **−5.34%** | **−28.08%**（phoenix_6） |
| `pid` | 0.07181 | 0.07259 | **−7.32%** | **−30.00%**（atlanta_3） |
| `pid_water` | 0.05260 | 0.05491 | **−3.25%** | −13.23%（fairbanks_2） |

**这一批修正了我在单场景上的过度概括**。偏差**不是单向的**：`fixed_setpoint` 在 atlanta_3 / denver_8 / fairbanks_2 上分别**变好** 1.67% / 1.70% / 3.34%，`pid` 在 fairbanks_2 与 phoenix_6 上也变好；但少数场景出现 **−28% / −30%** 的大幅恶化。

所以准确的结论是：

- **典型偏差是个位数百分比**，但**单场景可以偏离 15–40%**；
- 方向**逐场景不定**，因此"平均分"可能只动几个百分点，而某个建筑的排名会翻；
- 修正方向与物理一致（修复后要真付燃气与回风焓），但修复同时改变了**能耗账单的组成**，在某些场景反而少算了风机/冷机，所以个别场景变好。

**因果解释（自洽，不是噪声）**：

- `bang_bang` 几乎不动水侧与回风 → 复现误差 0.06%（single-scenario 案例），这同时**证明我的环境是忠实的**（不是配置错了）。
- `pid_water` 的全部创新就是**供水温度按需重置**——恰好是 PR #2 重建的那个子系统。修复前"调制水温"近乎免费（水箱按设定点计费），修复后每一焦耳都要付燃气。fairbanks 是最冷的 strip，供暖主导，所以影响最大（−42.6%）。
- 方向与 PR 作者自己的观测一致：PR #3 报告 PID 基线在修复后锅炉燃气 **+15%**、风机 **+18%**。

**对参赛者的四个直接影响**：

1. **发布区间 0.054–0.225 不可直接当标尺**。修复版上 `pid_water` 从 0.0526 → 0.0549（−4.4% 的榜分），`fixed_setpoint` 从 0.0949 → 0.1052（+10.9%）。单场景可差 40%。
2. **`score_leaderboard.py` 打印的参考区间会误导你**——它读的是那份陈旧 JSON。要么用 `--baselines self`（自己跑基线），要么在心里加这么大的折扣。
3. **不要以"打败 `pid_water`"为优化目标**。它在某些场景已不是最强基线（fairbanks_1 上连 `bang_bang` 都不如）。
4. **⚠️ 公开最强方案的底座是 `PIDWaterResetPolicy`**（见 8.2）。它依赖的正是被修复的那个机制。这不代表该方案会在私有重跑上崩掉（残差网络能学回去），但**"抄底座"的策略在修复版上的起点需要重新评估**。

> 结论的边界：目前覆盖 2 栋建筑（train_1 的 1 个场景 + train_2 的 4 个场景），共 20/120 个 (场景, 策略) 对。全量重跑见 `docs/performance.md`（并行化后约 2.4 小时，可断点续跑）。

### 9.5 还有已知但未修的问题

- **无湿度模型 / 无防冻保护**（论坛提出）。`weather_controller` 能读 `Humidity` 列但仿真不用它。
- **时间离散误差**：回风用步**初**的 zone 温度混合，而 zone 用步**末**温度换热（PR #3 明确说明保留未改）。
- **关闭的 VAV 仍有 1e-5 最小流量**；被跳过 VAV 的下限需求仍计入 AHU 总风量。
- **假日日历不一致**（见 6.3）。

---

## 10. 数据集的隐藏结构（✅ 我统计的）

### 10.1 六栋训练建筑

| 建筑 | seed | 尺寸 (w×h) | 层数 | AHU | **温区数** | 人/区 | 围护导热 |
|---|---|---|---|---|---|---|---|
| train_1 | 0 | 373×188 | 3 | 4 | **39** | 2 | 0.2119 |
| train_2 | 1 | 420×301 | 2 | 9 | **85** | 2 | 0.3385 |
| train_4 | 3001 | 430×211 | 3 | 6 | **54** | 1 | **0.1820**（最保温） |
| train_5 | 4007 | 340×199 | 4 | 8 | **79** | 2 | 0.3041 |
| train_7 | 8 | 325×218 | 2 | 4 | **36** | 1 | **0.5479**（最不保温） |
| train_8 | 9008 | 318×198 | 2 | 3 | **30** | 2 | 0.2703 |

- 全部 `building_shape: composite`、`max_zones_per_ahu: 10`、`num_days_in_episode: 30`。
- **AHU 基本被填满到每台上限**（train_8 正好 30 = 3×10；train_1 39/40、train_5 79/80 都差一格）。
- 围护导热跨度 **3.0×**（0.182 → 0.548），密度跨度 4.7× → **同一气候下不同建筑的负荷差异很大**。

### 10.2 气象

- 6 个站点 CSV：**各 8760 行、2023 全年逐时、零缺失零重复**。
- 列：`Time, StationName, Location, TempC, DewPointC, WindspeedKmph, Humidity, TempF`。
- ❌ **没有**降雪、降水、太阳辐射、风向、云量、气压。

| 站点 | T min / max / mean | <0 °C 小时 | <−6.8 °C 小时 | >29 °C 小时 | 对流系数 |
|---|---|---|---|---|---|
| fairbanks | **−42.0 / 28.9 / −0.9** | **4115** | **3158** | 0 | 8.8 |
| denver | −21.1 / 37.2 / 11.4 | 1213 | 323 | 511 | **26.7** |
| minneapolis | −24.4 / 35.0 / 8.9 | 2220 | 1077 | 237 | 21.5 |
| atlanta | −10.0 / 35.0 / 17.9 | 150 | 23 | 726 | 19.1 |
| phoenix | 0.4 / **46.1** / 24.6 | 0 | 0 | **3195** | 19.5 |
| singapore | 22.9 / 34.0 / **28.0** | 0 | 0 | 2489 | 17.6 |

- **48 条 strip**（每站 8 条），全部 06:00 起，同站相邻间隔 **42 天**，每条 30 天 → 覆盖全年约 66%。
- `convection_coefficient` 与站点绑定（fairbanks 8.8 最低、denver 26.7 最高），是唯一随站点变化的物理参数。

### 10.3 ⚠️ 三个"隐藏但高价值"的发现

**发现 1：气候 × 季节被耦合了。** 每个站点只用了 1 条 strip，所以"气候"这一维固定绑着某个季节相位：

| 建筑 | fairbanks 场景 | 该 strip 的送风失效占比 |
|---|---|---|
| train_1 | fairbanks_1（1/1 起，**隆冬**） | **88.2%** |
| train_2 | fairbanks_2（2/12，隆冬） | 55.4% |
| train_4 | fairbanks_4（5/7，**晚春**） | **0%** |
| train_5 | fairbanks_5（6/18，夏） | 0% |
| train_7 | fairbanks_7（9/10，初秋） | 0% |
| train_8 | fairbanks_8（10/22，入冬） | 73.9% |

→ **不能把"fairbanks 比 singapore 难"读成气候效应**：train_4 的 fairbanks 是个温和的晚春场景。评估泛化时这是主要混淆项。

**发现 2：minneapolis 是一个完全留出的气候。** 它有 8 条完整 strip，却**一条也没进 30 个训练场景**。很可能是隐藏测试站点的候选。同理，**每个站点至少 3 条 strip 未被使用**（共 18 条）——这是免费的额外验证集。

**发现 3：代理奖励刻度与场景难度不相关。** 7.2 节显示场景间可差 18 倍；用 30 个场景的**平均**做决策会被少数坏场景主导，建议同时监控最差分位。

---

## 11. 策略路线建议

### 11.1 路线 A：纯规则（1–3 天，目标 0.03–0.05）

按投入产出排序的规则清单：

1. **夜间/周末全停或深度 setback**（19:00–06:00 压到 289 K）。这是最大的一笔免费收益，因为 `N_p ≡ 0`。
2. **预点火**：06:00 前 2–4 小时开始升供水温度，保证 06:00 时回到 294–297 K。冷天必须做，否则整个上午都在二次惩罚段。
3. **送风温度按 `outside_air_temperature` 调度**：热天用低送风温度省风机；室外 < −6.8 °C 时**放弃**这个动作（它无效），把预算全给热水侧。
4. **供水温度按需重置**：不要恒 340 K。按各 AHU 的"加热努力"分位数加需求驱动，深冬顶满、过渡季压低。
5. **比例再热阀**（而不是开关）：`opening = clamp(zone_error, 0, 2)/2`。
6. **经济器**：室外比室内冷且 `u<0`（需要制冷）时，用回风比例换免费冷，且做成比例避免冷天灌冷风。
7. **按住最差的温区**：AHU 环用"最远 zone 的有符号误差"而不是均值。因为惩罚无上界，**保住最差的那个比把平均调好更值钱**。

> 官方 5 个基线已经把这条路线走到头了（`pid_water` 是它的终点，0.054）。纯规则很难突破 0.03。

### 11.2 路线 B：规则 + 残差 RL（推荐，1–2 周，目标 0.010–0.015）

```
规则底座（路线 A 的第 1+3+4+5 条）
    + 逐实体共享的小网络（zone/AHU/plant 各一个，d128×2，最后一层零初始化）
    + PPO，γ≈0.995，lr 8e-5，6–12 个异步 worker，完整 30 天场景
    + 训练集：5 栋建筑 × 5 气候 + 程序化生成 1000–3000 栋
    + 留出建筑 train_8 + 留出气候 minneapolis 做验证
```

要点：
- **零初始化**是关键工程选择——保证"没训好也不会比规则差"。
- **按实体类型共享权重**，才能跨 K/V 泛化。
- **CPU 就够**（社区实测 140–200 步/s，6 worker）。
- 训练目标用**修正后仿真器**的账单（见第 9 节）。

### 11.3 路线 C：解析控制 / MPC（高风险高回报）

仿真器是解析式热模型（`finite_difference_solver.py`、`building.py`），理论上可以：
- 系统辨识出每个 building 的热容量/传导参数（`metadata` 给了 floor_plan + zone_map + materials），
- 做短时域 MPC（预测 1–2 小时，优化供暖提前量）。
- 优势：冷天"预点火"这种有时滞的决策，MPC 天然优于反应式 PI。
- 风险：60 s/步的推理预算（K=9、V=85 时动作维度 71+10，状态 857 维）要小心；且实现复杂度高。

### 11.4 无论走哪条路，先做这 4 件事

1. **搭好本地闭环**：装依赖（`pyproject.toml` 里的 pinned 版本），跑 `run_environment.py` 看一个场景的 action/obs spec。
2. **拿 `baseline_returns.json` + `score_leaderboard.py`**（zip 里没有，必须从 GitHub 取），否则无法和官方刻度对齐。
3. **建"诚实账单"的第二个仿真器**（打上 PR #2/#3 的版本即是；zip 里已经是了）——但**确认你的本地副本与 zip 一致**，别用了旧代码。
4. **建自建验证集**：`run_floor_generator --start-seed 500 --count 50`（注意 ≥20 m² 的通过率，seed 500–599 里 28 个不合格），配 minneapolis + 未使用的 18 条 strip。

---

## 12. 陷阱清单（可直接当 checklist）

### 动作侧

- [ ] **连续动作是交错的**，用 `temp_indices` / `pressure_indices` / `recirculation_indices` / `water_indices` / `zone_action_indices` 散写，绝不按偏移量猜。
- [ ] **`pressure_indices` 长度是 K+1**，最后一位是水泵压差，不是 AHU 静压。
- [ ] **0 是量程中点，不是"关"**。要关就得显式写 −1（连续）或 0（离散）。
- [ ] 每个槽位都要写。没写的槽位不是你想要的"不变"，而是中点。
- [ ] 动作必须在 `[-1,1]` / `{0,1}` 内，否则网关拒绝提交；**NaN 检查不到，会毁掉整个 episode**。
- [ ] `zone_action_indices` 的 key 是 `"VAV_7"` 形式，而 `ahu_zone_assignments` 给的是 `"room_7"` 形式 —— 需要 `.replace("room_", "VAV_")` 做映射。

### 观测侧

- [ ] 用 `observation_field_names` 建索引表，**不要假设长度或顺序**。
- [ ] 长度 = `6V + 15K + 58`（V=温区数，K=AHU 数）。**不要相信文档里写的 271**。
- [ ] 设备按**字符串**排序（`VAV_10` 在 `VAV_2` 之前），温区位置顺序 ≠ 编号顺序。
- [ ] **温区温度是 Z-score（减 295 除 5），但制热/制冷设定点是原始 Kelvin**。混用会错 5 倍。
- [ ] `num_occupants` 是**原始人数**（0–78），不是归一化值。
- [ ] `recirculation_percentage_command` 是原始 0–1，没被标准化。
- [ ] 用 `observation_normalization_metadata` 逐字段反归一化，缺项按**直通**处理。
- [ ] 没有天气标签/站点/建筑 ID —— 气候要从室外气温推断，且**禁止**引用留出配置（取消资格）。

### 奖励侧

- [ ] 舒适项**无下界**：一个温区越界 42 K 的因子是 −54.76，能单点毁掉 episode。**优先保最差温区**。
- [ ] 越界 1 K = 掉 20% 生产力（线性，比平方狠）。目标应该比 3 K 带宽更紧。
- [ ] 夜间（占用=0）舒适项恒为 0 → 夜间省能是纯赚。
- [ ] 06:00 前必须回到 294–297 K，冷天要预点火。
- [ ] 燃气碳强度是电的 1.9 倍 → 冷天"碳"实际上是"燃气量"的代理。
- [ ] 节假日：舒适带按工作日但无人占用 → 别在节假日维持窄带。

### 工程侧

- [ ] 首步 15 分钟（加载模型），之后 **60 s/步**，全程一个 session。K=9/V=85 的大楼要测推理时延。
- [ ] 每个场景重建 policy，**不能跨场景传状态**。
- [ ] 无网络：权重必须打进 Kaggle Dataset。
- [ ] `get_action` 每场景跑 8640 次，**不要在 `get_action` 里建索引表**（放 `__init__`）。
- [ ] 用**修正后**仿真器做决策；公开榜的运动方向可能是反的（见 9.3）。
- [ ] 用 `--steps 8640` 评测。短 episode 更"不亏"，会虚高分数，`score_leaderboard.py` 会直接拒绝打分。

---

## 13. 这个竞赛值不值得打

**值得，但要认清它的形状。**

| 优点 | 缺点 |
|---|---|
| 真实、重要的问题（HVAC 占全球能耗 15%） | 评测基准正在变动（bug 修复未定 commit） |
| 训练成本极低（CPU 可训，无需 GPU 9 小时） | 公开榜不可全信，反馈信号被污染 |
| 环境确定性、可无限生成数据 | 分数刻度极不直观（0.01 意味着什么？） |
| 有官方物理说明书（`transfer_policy` 的 152 行 docstring 质量很高） | 文档有若干陈旧/错误数字（271、20000 Pa、USE_SENSOR_BAND） |
| 规则/RL 混合有明确的技术含量 | 纯规则已把路走到头（0.054），纯 RL 从零学很难 |

**给你的建议**：如果目标只是"参与并获得一个体面的分数"，路线 A + 一个好的夜间调度规则就能进中上（0.03–0.05）。如果想进前列，路线 B 是唯一现实路径，且**第一周就应该把本地闭环和双仿真器搭好**——否则后面所有实验都建立在错误的刻度上。

---

## 附录 A：命令速查

```bash
# 本地安装（依赖以 GitHub 的 pyproject.toml 为准，pin 到 Kaggle 镜像版本）
pip install -e .

# 看一个场景的 action/observation spec + 短 rollout
python -m smart_buildings.run_environment --building building_train_1 --weather fairbanks_1

# 全 30 场景评测（8640 步，默认）
python -m smart_buildings.evaluate --policies transfer
python -m smart_buildings.evaluate --policies pid bang_bang

# 单场景（快速迭代）
python -m smart_buildings.evaluate --policies transfer \
    --buildings building_train_1 --weathers fairbanks_1

# 打分（需要从 GitHub 取 score_leaderboard.py + baseline_returns.json）
python score_leaderboard.py smart_buildings/results --policy transfer --expect 30

# 生成新建筑（注意会跳过 <20 m² 的 seed）
python -m smart_buildings.run_floor_generator --start-seed 500 --count 50

# 生成场景（交叉积）
python -m smart_buildings.run_scenario_generator \
    --buildings building_0001 building_0002 --weathers minneapolis_1 phoenix_5
```

**冒烟测试**：`--steps 288`（一天）跑得快，但**绝不可与基线比较**（短 episode 更不亏）。

## 附录 B：参考资料

| 内容 | 链接 |
|---|---|
| 竞赛页（Overview / Data / Evaluation / 时间线 / 奖金） | https://www.kaggle.com/competitions/neurips-2026-smart-buildings/overview |
| 数据页（327 文件 / 120 MB / 观测动作说明） | https://www.kaggle.com/competitions/neurips-2026-smart-buildings/data |
| Starter kit（含 `baseline_returns.json`、`score_leaderboard.py`、`pyproject.toml`） | https://github.com/smart-buildings-2026/starter-kit |
| 提交格式说明（时间限制、NaN 警告、metadata 组成） | https://smart-buildings-2026.github.io/competition/submission.html |
| 论文 arXiv:2610.18511（挑战描述、泄露防护、基线设计） | https://arxiv.org/html/2610.18511v1 |
| PR #2 热水箱能量平衡 | https://github.com/smart-buildings-2026/starter-kit/pull/2 |
| PR #3 回风按风量混合 | https://github.com/smart-buildings-2026/starter-kit/pull/3 |
| PR #5 楼层生成器跳过无效 seed | https://github.com/smart-buildings-2026/starter-kit/pull/5 |
| 官方对能量核算问题的口径 | https://www.kaggle.com/competitions/neurips-2026-smart-buildings/discussion/749531 |
| 社区对"公开榜是否可信"的讨论 | https://www.kaggle.com/competitions/neurips-2026-smart-buildings/discussion/755748 |
| 公开残差 PPO 方案（含全部失败清单） | https://www.kaggle.com/datasets/alexchilton/smart-buildings-residual-rl/data |

## 附录 C：验证状态

**已实跑验证（2026-11-19，venv + 官方仿真器）**：

1. ✅ 动作形状：K=4/V=39 → 离散 5、连续 92；K=3/V=30 → 离散 4、连续 71。
2. ✅ 索引分组：`pressure_indices` 长度 K+1 且末位是水泵压差；`water_indices` 只有供水温度；zone 从 `3K+2` 开始。
3. ✅ 观测长度：352（train_1）、283（train_8）→ 公式 `6V+15K+58` 成立，**文档的 271 是错的**。
4. ✅ 观测刻度混合：zone 温度 −0.200（已标准化）、zone 制热/制冷设定点 294/297（原始 K）、HWS 供水温度 340（原始 K）。
5. ✅ 端到端：6 个策略在 `building_train_1/fairbanks_1` 上跑 288 步（1 天）无报错。
6. ✅ **GitHub main 与 Kaggle 数据 zip 逐文件比对**：`smart_buildings/` 下 SHA-256 完全一致，无版本漂移。
7. ✅ **基线对账**：4 个基线在 `building_train_1/fairbanks_1` 上跑满 8640 步，与官方 `baseline_returns.json` 对比得出 `pid_water` −42.6%、`fixed_setpoint` −8.4%、`pid` −4.3%、`bang_bang` +0.06%，证明参考基线是在修复前仿真器上产生的（9.4 节）。
8. ✅ `score_leaderboard.py` 的步数守卫按文档工作（288 步的树会被拒绝打分）。
9. ✅ 假日效应：`2023-01-01` 起始日全天 `avg_occupancy = 0.0`，舒适项恒为 0。

**仍未验证**：

1. **公开榜的具体分数**：Kaggle 排行榜是 JS 渲染，`web_fetch` 只拿到队名不拿分数。0.0074–0.0113 来自公开方案的文字说明。
2. **修正后仿真器是否会在最终评测启用**：官方只说"目标"，未承诺 commit 与日期。
3. **完整 30 场景 × 8640 步的本地复现**：只做了 1 个场景（`building_train_1/fairbanks_1`）的 4 基线全长复现。其余 29 个场景与总分位移幅度未测；按 0.048 s/步估算，全量 4 基线 × 30 场景约需 4.6 小时。

## 附录 D：环境搭建（本次实测可用的步骤）

依赖清单直接来自 GitHub 仓库的 `pyproject.toml`（已复制到 `kit\` 根目录）。以下是在本机跑通的完整流程：

```powershell
# 1) 独立 venv（不要装进系统/自带 Python，kit 需要 numpy 2.0.2 而自带环境是 2.3.5）
$base = "C:\Users\ADMIN\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe"
& $base -m venv D:\smart-building\venv
$vpy = "D:\smart-building\venv\Scripts\python.exe"

# 2) 走清华源安装（清单见 analysis/requirements-full.txt）
#    注意：本机 HTTP_PROXY 指向一个本地代理，pip 走它会卡死；必须绕过代理
$env:HTTP_PROXY=''; $env:HTTPS_PROXY=''; $env:http_proxy=''; $env:https_proxy=''
& $vpy -m pip install -r D:\smart-building\analysis\requirements-full.txt `
    -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn

# 3) 冒烟测试（工作目录必须是 kit 根，即含 smart_buildings/ 的那一层）
cd D:\smart-building\kit
& $vpy -m smart_buildings.run_environment --building building_train_1 --weather fairbanks_1
```

**两个关键坑（都实测过）**：

- **代理**：`pip` 经本地代理会长时间无输出（`urllib` 同一个 URL 只要 3 秒）——**直接清空 proxy 环境变量**最快。清空后小包秒下。
- **输出缓冲**：`pip ... | Select-Object -Last N` 会缓冲到命令结束才显示，看起来像"卡死"。用后台任务 + 直接流式读输出。
- **headless 画图**：`evaluate.py` 会 import matplotlib，服务器上设 `MPLBACKEND=Agg`、`MPLCONFIGDIR=<可写目录>`。

**装完的依赖清单**（`analysis/requirements-full.txt`，与官方 `pyproject.toml` 对齐，去掉未使用的 google-genai/google-auth）：

```
numpy==2.0.2  numba==0.60.0  pandas==2.3.3  matplotlib==3.10.0  gymnasium==1.2.0
gin-config==0.5.0  opencv-python==4.13.0.92  protobuf==5.29.5  pillow==11.3.0
pytz==2025.2  holidays==0.95  plotly==5.24.1  seaborn==0.13.2  scipy==1.16.3
scikit-learn==1.6.1  pyyaml==6.0.3  absl-py==1.4.0  importlib_resources==7.1.0
imageio==2.37.3  tqdm==4.67.3
```

> `opencv-python` / `scipy` / `numba` / `seaborn` **不是可选项**：`evaluate.py` 的导入链会经过 `building_utils`(cv2, scipy)、`finite_difference_solver`(scipy.sparse)、`stochastic_convection_simulator`(numba)、`building_renderer`(PIL, seaborn)。

**校验脚本**：`analysis/verify_env.py` 会打印索引分组、观测长度、归一化命中情况与观测样本值。
