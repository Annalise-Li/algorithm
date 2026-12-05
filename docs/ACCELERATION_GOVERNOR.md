# 闭环加速度控制复用说明

本文说明项目中的 `SafetySupervisor` 闭环加速度控制，供后续场景算法、
控制器和适配器复用。

核心代码：

- `src/aic_drive/control/safety.py`
- `configs/default.json`
- `tests/test_safety.py`
- `src/aic_drive/runtime/loop.py`

## 1. 设计目标

固定油门上限无法稳定约束 MetaCar 的低速加速度。相同或更低的油门曾产生
明显不同的加速度：

- 油门 `0.015` 曾产生 `6.15 m/s²`
- 油门 `0.01` 曾产生 `8.91 m/s²`
- 油门 `0.059` 曾产生 `15.15 m/s²`

因此控制层不能再假设“油门越小就一定能线性得到更小加速度”。当前方案使用
实时加速度反馈、一步趋势预测、保持时间和油门爬升限制，将加速度控制从
场景参数问题收口到公共安全层。

场景策略仍负责目标速度和转向；加速度稳定层负责修改最终执行命令。

## 2. 数据流

```text
scene policy / path follower
        |
        | raw ControlCommand
        v
SafetySupervisor.apply(command, observation, actual_dt_s)
        |
        | safe ControlCommand + reasons
        v
MetacarAdapter / simulator adapter
```

调用约束：

1. 每次控制周期只调用一次 `SafetySupervisor.apply()`。
2. 每个 episode 开始时调用 `reset()`。
3. 传入算法生成的原始命令，不要先手工做另一套油门限幅。
4. 使用观测时间差或运行时配置的 `dt_s`，不要固定假设真实仿真帧率。
5. 必须使用适配器提供的实时 `observation.ego.acceleration_mps2`。
6. `SafetySupervisor` 是有状态的，不能在不同 episode 间复用而未重置。

## 3. 默认配置

`configs/default.json` 中的 `safety` 字段：

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `max_acceleration_mps2` | `5.0` | 平台加速度警告观察阈值 |
| `acceleration_soft_limit_mps2` | `3.0` | 实测加速度触发零油门的阈值 |
| `acceleration_preempt_limit_mps2` | `2.5` | 一步趋势预测触发提前断油的阈值 |
| `acceleration_target_mps2` | `2.5` | 在线响应模型允许的目标加速度 |
| `acceleration_response_learning_rate` | `0.25` | 油门—加速度增益的在线学习率 |
| `acceleration_response_safety_factor` | `1.1` | 观测增益的保守放大系数 |
| `acceleration_hold_s` | `0.5` | 最近一次触发后的最短零油门时间 |
| `throttle_rise_rate_per_s` | `0.2` | 正常前进时油门恢复的最大爬升率 |

`acceleration_preempt_limit_mps2` 应不大于
`acceleration_soft_limit_mps2`。代码会使用两者中的较小值作为预测阈值。

## 4. 控制算法

每一步计算：

```python
predicted = acceleration + max(
    0.0,
    acceleration - previous_acceleration,
)
```

触发规则：

1. `acceleration > acceleration_soft_limit_mps2`
   - 立即将油门设为 `0`
   - 记录 `acceleration_hold`
2. `predicted > min(soft_limit, preempt_limit)`
   - 立即将油门设为 `0`
   - 记录 `acceleration_preemptive_hold`
3. 保持时间未结束
   - 油门持续为 `0`
   - 保持时间从最近一次触发时重新计算
4. 保持时间结束后
   - 使用在线响应模型限制请求油门
   - 允许恢复油门
   - 每次上升不超过 `throttle_rise_rate_per_s * dt_s`
   - 发生限制时记录 `throttle_rate_limited`

### 4.1 在线油门—加速度响应模型

固定阈值只能判断“是否超限”，不能描述不同速度、坡度和转弯状态下相同的
油门为何产生不同加速度。因此安全层同时维护一个跨场景在线模型：

```text
observed_gain =
    measured_acceleration / previous_executed_throttle
    * acceleration_response_safety_factor

model_gain =
    (1 - learning_rate) * model_gain
    + learning_rate * observed_gain

allowed_throttle =
    acceleration_target_mps2 / model_gain
```

模型只在前进、低中速、上一帧无制动且确实执行过油门时更新。它不读取场景
名称，也不为不同题号保存独立参数。`SafetySupervisor.reset()` 只重置当前
episode 的转向、油门和保持计时，不清空已学习的响应增益。显式调用
`clear_acceleration_model()` 才会重新学习。

若上一帧没有制动、仍在使用油门但实测加速度接近零，模型会把观测增益下调，
从而允许更多油门维持速度，避免一次高加速度样本永久导致低速或坡道动力不足。

模型限制触发时记录 `acceleration_response_limited`。它位于实测阈值和趋势
预测之后、油门爬升限制之前执行，因此最终命令仍满足硬限幅和保持时间。

模型默认持久化到：

```text
records/acceleration_model.json
```

可通过 `--acceleration-model <path>` 指定其他路径。每局结束后保存，下一次
启动或下一道连续场景开始时先加载历史模型，再继续在线更新。

一步趋势预测来自 S17 的真实遥测：加速度已经由 `1.44` 升到 `2.79 m/s²`
时，如果等待实测值超过 `3.0`，下一帧会达到 `5.46–8.91 m/s²`。提前预测
可在峰值前将油门归零。

## 5. 事件含义

| 事件 | 含义 | 是否修改命令 |
|---|---|---|
| `acceleration_limit` | 实测绝对加速度超过平台警告阈值 | 仅作为诊断；通常同时触发其他动作 |
| `acceleration_hold` | 实测加速度超过软阈值，进入零油门保持 | 是 |
| `acceleration_preemptive_hold` | 一步趋势预测超过阈值，提前进入零油门保持 | 是 |
| `throttle_rate_limited` | 油门恢复速度受到限制 | 是 |
| `acceleration_response_limited` | 在线模型按实测响应反算允许油门 | 是 |
| `overspeed` | 超速，强制制动 | 是 |
| `obstacle_stop_distance` | 障碍物进入急停距离 | 是 |
| `obstacle_slowdown` | 障碍物较近且车速过高 | 是 |
| `steering_rate_limited` | 转向变化率过大 | 是 |

所有事件都会写入 `records/<run_id>/steps.jsonl` 的 `safety_reasons`，
并按次数汇总到 `summary.json` 的 `safety_event_counts`。

## 6. Python 接入方式

使用现有 `run_episode()` 时无需额外接入：

```python
from aic_drive.config import load_config
from aic_drive.control.safety import SafetySupervisor
from aic_drive.runtime.loop import run_episode

config = load_config("configs/default.json")
safety = SafetySupervisor(config.safety)

summary = run_episode(
    adapter=adapter,
    algorithm=algorithm,
    safety=safety,
    max_steps=config.runtime.max_steps,
    dt_s=config.runtime.dt_s,
)
```

自定义运行时：

```python
observation = adapter.reset()
algorithm.reset(observation)
safety.reset()

raw_command = algorithm.step(observation)
decision = safety.apply(raw_command, observation, actual_dt_s)
result = adapter.step(decision.command)
```

不要绕过 `decision.command` 重新发原始命令。

### 6.1 下一批 20–27 题接入要求

下一批实验全部使用同一个 `run_episode()` 安全链，不允许场景策略直接向适配器
发送原始命令：

```text
SceneAwareController / Post19SceneController
        -> raw ControlCommand
        -> SafetySupervisor.apply()
        -> ControlCommand sent to MetaCar
```

已增加运行时集成测试，使用“绿灯禁行”的新场景名验证：

- 初始加速度从 `0` 上升到 `2.79 m/s²` 时，一步预测值为 `5.58 m/s²`。
- 第二帧立即将油门从 `0.01` 降为 `0`。
- 记录 `acceleration_preemptive_hold`。
- 保持期间持续零油门。

21–24 题旧实验发生在闭环加速度提交 `c8a27c2` 之前，因此旧记录中的高加速度
警告只作为问题数据保留，不能代表接入闭环控制后的结果。

## 7. 新场景复用检查表

接入新场景时检查：

- 适配器是否提供合理的时间戳和加速度。
- 是否在 episode 开始时调用了 `safety.reset()`。
- 是否把安全层放在算法之后、执行器之前。
- 场景策略是否还可能生成瞬时很大的油门阶跃。
- 低速起步是否存在单独的控制包络。
- 停车、倒车和坡度场景是否需要独立处理。
- 新场景是否记录了原始命令、安全命令和安全事件。

当前十字路口还使用场景层的低速起步包络：

- 速度低于 `2.5 m/s` 时，油门上限为 `0.005`
- 达到 `2.5 m/s` 后，恢复十字路口正常上限 `0.02`

这属于“场景控制族参数”，不是公共安全层默认值。其他场景应基于自己的
遥测决定是否复用。

## 8. 调参流程

禁止仅凭现象连续修改油门数值。按以下顺序处理：

1. 找到最新 `run_id`。
2. 在 `steps.jsonl` 中定位所有 `acceleration_limit`。
3. 查看超限前一帧和后一帧：
   - 原始油门
   - 安全油门
   - 刹车
   - 速度
   - 转向
4. 分类根因：
   - 超限前油门仍大于零：检查爬升率和场景油门阶跃。
   - 超限前油门已经为零：检查物理响应滞后、趋势预测和低速起步包络。
   - 只在低速出现：优先检查低速控制包络。
   - 只在大转角出现：检查转弯油门和转向变化。
5. 每次只修改一个逻辑因素。
6. 离线回放只能验证命令整形，不能替代真实车辆动力学实验。
7. UI 一次只测一个场景。
8. 将成功、失败、截图、`run_id` 和配置哈希写回训练清单。
9. 检查 `records/acceleration_model.json` 是否持续更新；如要从零训练，应显式
   删除或清空该文件并记录原因。

## 9. 已验证案例

| 场景 | 运行 | 结果 | 关键事实 |
|---|---|---|---|
| S17 | `20261205T130021Z-12824` | 200 分，2 次警告 | 峰值前油门已为零，预测断油晚一帧 |
| S18 | `20261205T130529Z-15992` | 200 分，1 次警告 | `0.02` 油门在低于 `1.4 m/s` 时产生 `7.89 m/s²` |
| S17 | `20261205T130441Z-15992` | 210 分 | 最大加速度 `4.68 m/s²`，无超限事件 |
| S18 | `20261205T131117Z-3720` | 210 分 | 最大加速度 `3.99 m/s²`，无超限事件 |

满分确认时的提交：

- S17：`1300cd3`
- S18：`e7bad4c`

对应配置哈希：

- S17 修正后：`28DA27AF499A47A129CB348C24B6113D2E3D5E9535DCDFFC6C8C02F33A0C6212`
- S18 满分实验：同一配置哈希

## 10. 已知限制

- 单步预测不能消除所有残余物理惯性；它只能提前修改命令。
- 加速度差分可能受仿真采样抖动影响，必要时可增加滤波，但必须保留原始值用于诊断。
- 当前控制主要处理正向加速度，不负责完整限制急减速。
- 零油门不等于立即零加速度，坡度、碰撞和低速静摩擦仍可能产生异常值。
- 公共安全层不能替代场景层的停车距离、红绿灯、转向和路径逻辑。
- 修改配置或控制代码后，所有场景的确认计数都会失效，需要重新做代表性回归。

## 11. 测试

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m unittest tests.test_safety -v
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m compileall -q src tests
```

关键测试位于 `tests/test_safety.py`，覆盖实测阈值、趋势预测、保持时间、
油门恢复、负加速度和障碍物逻辑。
