# ULA 在 RoboTwin 上的评测结果与问题汇总

> 覆盖 13 个任务 × {demo_clean, demo_randomized}，每单元目标 100 集。
> 所有数字为**实测**，剔除 `UnStableError`（场景生成失败）后单独标注。

---

## 一、结论速览

| # | 任务 | clean | random | 主要问题 |
|---|---|---|---|---|
| 1 | click_bell | **99%** | 87% | — |
| 2 | dump_bin_bigbin | 87% | **69%** | 倾倒目标用固定槽位，random 下没对准大桶 |
| 3 | grab_roller | **97%** | 85% | — |
| 4 | handover_mic | **100%** | 85% | — |
| 5 | hanging_mug | **0%** | **0%** | 开环回放做毫米级插入，必然失败 |
| 6 | lift_pot | **20%** | **6%** | 抓取/放置系统性失败，待查 |
| 7 | move_can_pot | 89% | **55%** | 位置随机后抓取不闭合 + 放置超差 |
| 8 | move_pillbottle_pad | 0%（规则选错）| 未测 | 批处理自动选规则选到右臂骨架版 |
| 9 | move_stapler_pad | 未测 | 未测 | — |
| 10 | open_laptop | 0%（角度不足）| 未测 | 只掀开 10–36%，环境要求 40% |
| 11 | open_microwave | 60%（5 集）| 未测 | 同类：开度不足 |
| 12 | pick_diverse_bottles | 78% | 35% | 20 种瓶型，宽瓶夹不住 |
| 13 | pick_dual_bottles | 71% | 63% | — |

补充（其它批次测得）：

| 任务 | clean | random |
|---|---|---|
| adjust_bottle | 96% | 95% |
| place_container_plate | 77% | 63%（剔除不稳 75%）|
| blocks_ranking_rgb | 84.7% | 63% |
| blocks_ranking_size | **86%** | 54.5% |
| beat_block_hammer | 49% | 36% |

---

## 二、五类系统性原因

### ① 目标位姿来自"固定偏移"，不是"实时感知"（影响最大）

规则里的目标关系是**示范中的相对位姿**，运行时叠加到物体位姿上：

```
T_target = T_物体_当前 × T_相对_示范
```

- clean 布局固定 → 偏移对得上 → 分数高
- random 布局变化 → 同一个固定偏移失效 → 分数低

**典型**：`dump_bin_bigbin` 的 `place` 目标是 `middle_slot`（固定槽位）而非大桶；
random 下大桶位置每集都变，桶被举在原地 30–40 cm 外，球倒不进去 → `None` 失败 17 次（clean 仅 4 次）。

**注意**：这不是控制精度问题。CuRobo 的到位误差实测只有 **2.4–2.7 mm**，它只是被送到了错误的目标。

### ② VLA 抓取阶段不闭合 / 空合

| 现象 | 含义 | 占比样例 |
|---|---|---|
| `cmd=1.000, open=0.944` | 全程张开，200 步不动作 | move_can_pot random 6 次 |
| `cmd=0.00x, open=0.000` | 闭合到底但指间为空 | move_pillbottle_pad clean 36 次 |
| `empty_close_aborted` | 检测到空合，提前中止 | 多任务可见 |

原因多为**接近位姿偏移**导致策略"认为没到位"，一直等待。

### ③ 任务精度超出当前流程能力

`hanging_mug` 需要把**杯把手套进挂杆**（毫米级），而我们用开环回放示范位姿：

```
末端到位误差   2.4 mm   ✅
杯子在夹爪系   6 mm 内稳定（插入时没被拨开）
最终结果       杯子倒在挂架旁   ❌ → 环境判定 0/100
```

误差发生在**建模**（抓握关系 + 示范位姿），不在执行。

### ④ 场景生成不稳定（应剔除，不应计入失败）

```
UnStableError: Objects is unstable in seed(N), unstable objects: ...
```

在 `check_stable`（2000+500 步物理静置）后物体自行倒下。
各任务占比 1%–40% 不等（瓶型/积木类最高），**与策略无关**。

### ⑤ 我们的验证与环境判定不一致

多个任务出现 `failure_reason = None`（阶段全过但最终失败）。原因是我们用了近似指标：

| 任务 | 我们的判据 | 官方判据 |
|---|---|---|
| hanging_mug | 架子附近高处点数增加 ≥350 | 杯子功能点距架子中点 <2 cm 且 z>0.86 |
| dump_bin_bigbin | 不验证倒空 | 每个球 z ∈ [0.13, 0.25] |
| open_laptop | 不验证开度 | 门轴角 ≥ 40% 行程 |

---

## 三、评测基础设施的两个致命问题（已修）

### ① 感知 worker 崩溃后不重启

```
RuntimeError: No CUDA GPUs are available        ← worker 启动失败
RuntimeError: Vision worker is closed (automatic reload is disabled)
```

一旦崩溃，**后续所有集连带失败**，例如 `grab_roller` clean 曾 100/100 全崩。

**原因**：policy（PyTorch）与感知 worker（PyTorch）挤在同一张卡，显存碎片导致 CUDA 上下文创建失败。

### ② 渲染缓冲耗尽

```
RuntimeError: cannot create buffer
  at envs/camera/camera.py:291  self.left_camera.take_picture()
```

跑到 15–42 集后必然出现，`XLA_PYTHON_CLIENT_MEM_FRACTION=0.45` 只能推迟。

### 修复方式（实测有效）

```bash
# 1) policy 与感知分到两张卡
export CUDA_VISIBLE_DEVICES=1,0     # 逻辑0=物理1(policy), 逻辑1=物理0(感知)
export GPU=0 ULA_GPU=1
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.55

# 2) 每 25 集换一个新进程（渲染器重置）
```

效果：

| 任务 | 同卡（旧） | 分卡+分段（新） |
|---|---|---|
| blocks_ranking_size clean | 69.7% | **86.0%** |
| blocks_ranking_size random | 16% | **54.5%** |
| grab_roller clean | 0%（全崩） | **97%** |

---

## 四、代码质量：当日发现并修复的未定义变量

| 文件 | 问题 | 症状 |
|---|---|---|
| `place_container_plate_compiled_runner.py` | `derived/...` 缺引号 | 启动即崩 |
| 同上 | 漏 `estimate_template_first` | 感知 ambiguous，19%→77% |
| `blocks_ranking_rgb_compiled_runner.py` | `row[elapsed_s]` 缺引号 | 每集结束崩溃 |
| 同上 | `res.get(stop_reason)` 缺引号 | 抓取失败时崩溃 |
| `hanging_mug_compiled_runner.py` | `row[mug_id]` 缺引号 | 写日志时崩溃 |
| `cup_known_model.py` | 缺 `import os` | 调用即崩 |
| `scripts/run_compiled_rule.py` | `calibration` 变量名错 | dump_bin_bigbin 分支从未跑通 |
| `primitive_executors.py` | `strike` 里 return 后死代码 | 静态检查报错 |

**建议**：每次新增 runner 后先跑一遍静态检查（见附录），避免"跑到一半才崩"。

---

## 五、改进优先级

| 优先级 | 事项 | 预期收益 |
|---|---|---|
| P0 | 目标位姿改为"实时感知目标物"（如倾倒对准大桶）| dump_bin_bigbin、move_can_pot、blocks 的 random 分数 |
| P0 | 验证逻辑对齐官方 `check_success` | 消除 `None` 类误判，得到真实分数 |
| P1 | 感知 worker 崩溃自动重启 | 长跑不再整批失效 |
| P1 | 抓取失败后按"接近位姿偏移"重试 | 减少 `cmd=1.0` 不闭合 |
| P2 | hanging_mug 改闭环插入（视觉伺服把手→挂杆）| 0% → 可收敛 |
| P2 | 每 25 集自动换进程写进标准流程 | 避免渲染缓冲耗尽 |

---

## 六、复现命令

```bash
cd /root/autodl-tmp/workspace/ULA

# 单任务（示例）
CUDA_VISIBLE_DEVICES=1,0 GPU=0 ULA_GPU=1 \
XLA_PYTHON_CLIENT_MEM_FRACTION=0.55 \
/root/autodl-tmp/workspace/ULA/external/pi05/.venv/bin/python \
  scripts/run_compiled_rule.py \
  --rule rule_snapshots/<task>/<task>_rgbd_left_v1.yaml \
  --calibration configs/robot_frames/aloha_agilex_frames_20261121_v2.json \
  --task-config demo_randomized \
  --policy-backend worldla \
  --episodes 25 --seed 0 \
  --output results/<name>
```

批量（13 任务 × 2 配置，分段自动续跑）：

```bash
/tmp/batch_13tasks.sh 100
cat /tmp/b13_status.txt
```

---

## 七、附录：静态检查

```bash
# 未定义变量扫描（f-string 拼写错误最容易漏）
/root/autodl-tmp/workspace/ULA/external/pi05/.venv/bin/python /tmp/undefined_check2.py

# 全量编译检查
for f in adapters/*.py scripts/run_compiled_rule.py; do
  /root/autodl-tmp/workspace/ULA/external/pi05/.venv/bin/python \
    -c "import py_compile;py_compile.compile('$f',doraise=True)" || echo "FAIL $f"
done

# 一键停止所有评测
/tmp/stopall2.sh
```
