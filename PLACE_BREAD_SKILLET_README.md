# `place_bread_skillet` Plan A 问题排查与进展汇总

## 接管排查记录（2026-12-12，优先阅读）

### 最新结果：按物体型号匹配示范（已设为任务 CLI 默认）

用户已明确要求“先不用管额度”，原 50% 暂停限制已解除。本轮已完成五种面包 `[0,1,3,5,6]`、四种锅 `[0,1,2,3]` 的左右配置示范覆盖，共 18/18 个角色。采集/复用了 15 条官方成功且规划关节合法的完整轨迹；在线对每种物体、每个左右配置固定使用一条对应角色示范。

**同一批 15 个有效随机场景（demo_clean，seed 0–15，跳过不稳定的 seed 8）：**

| 方案 | 官方任务成功 | 完整执行且成功 | 控制流程完成 |
| --- | ---: | ---: | ---: |
| 原共享示范（v3 对照） | 5/15（33.3%） | 5/15（33.3%） | 10/15 |
| 按型号示范，仅局部配准选型 | 6/15（40.0%） | 6/15（40.0%） | 以对应 summary 为准 |
| 按型号示范，整体尺寸 + 平面配准（当前） | **11/15（73.3%）** | **9/15（60.0%）** | 10/15 |

当前方案的 seed 6、12 在尚未释放时满足官方条件，因此不能把 11/15 表述为完整放入锅中的比例。完整执行且成功的结果由 5/15 增至 9/15；这是本轮小样本结果，不代表已解决所有失败。此前固定型号/初始场景（面包 0、锅 0、seed 3，每组重复五次）的对照为：型号匹配 3/5，共享示范 2/5，成功案例均完整执行。

**型号选择与剩余问题：** 当前实际评测中，面包型号选择正确 14/15、锅型号选择正确 13/15。全部真实模板检查为 30/30 正确，113 种同侧规则组合的阶段依赖检查通过；模板检查不能代替新场景识别准确率。剩余四次官方失败为 seed 1 搬锅未到位、seed 3 流程完成但任务失败、seed 5 放置未到位、seed 10 面包空夹。另有上述两次未释放。seed 11、12 的锅型号和 seed 15 的面包型号选错，仍有视觉选型改进空间。

**实现与数据口径：**

- `adapters/unified_plan_a/bread_demo_bank.py` 仅接收当前 RGB-D 点云、视觉对象坐标系和左右配置，按模板几何选型。整体宽度、长度、厚度用于防止局部表面误匹配；初始桌面配准只允许平面旋转和平移，避免错误倾斜拟合。运行时不以仿真型号编号选择规则。
- 组合时保留锅示范的调度及跨臂依赖，替换面包相关阶段，并通过锅心坐标系转换放置关系，避免把另一型号的锅把长度带入目标。
- 离线专家可读取仿真状态生成示范；补采时针对不可达/未充分举锅的情况调整了专家悬停和放置距离，具体设置写入逐条元数据。基准资产和官方成功条件未改动。在线继续使用原预训练 VLA，不包含策略微调；从示范学习的是任务结构与几何目标。
- 当前代码回归：**63 passed、2 skipped**。型号匹配器、坐标系、恢复与另一臂保护、规则调度、示范提取均包含在检查中。

**最终产物：**

- 示范与来源清单：`results/bread_skillet_model_demos_20261212/manifest.json`
- 完整型号库：`results/bread_skillet_model_bank_complete_v4_20261212/bank.json`（`complete_model_coverage=true`）
- 当前 15 集结果：`results/bread_skillet_model_shape_matched_s0_ep15_20261212/summary.json`
- 汇总对照：`results/bread_skillet_model_demo_comparison_20261212.json`
- 模板验证：`results/bread_skillet_model_bank_upright_validation_20261212.json`
- 规则组合验证：`results/bread_skillet_model_bank_validation_20261212.json`

`run_plan_a_pilot.py` 的该任务默认使用完整型号库。`--shared-demo` 可显式运行旧共享示范；`--model-demo-bank` 可指定另一型号库；显式 `--rule/--right-rule` 保留自定义规则行为。固定型号实验可用 `--scene-models BREAD SKILLET --repeat-scene-seed`，这些参数仅设置初始化场景，不向选择器提供物体编号。

```bash
CUDA_VISIBLE_DEVICES=0,1 GPU=0 ULA_GPU=1 \
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.55 \
PYTHONDONTWRITEBYTECODE=1 external/pi05/.venv/bin/python scripts/run_plan_a_pilot.py \
  --task place_bread_skillet --task-config demo_clean --episodes 15 --seed 0 \
  --output results/bread_skillet_per_model_new_run
```

采集与编译入口分别为 `scripts/collect_bread_skillet_models.py` 和 `scripts/build_bread_skillet_demo_bank.py`。此前 complete/v2/v3 名称的目录为中间构建产物，须以文件中的覆盖字段为准。

下面暂停和 v3–v7 记录是此前阶段的历史状态，后续实验结论将在本节更新。

**当前仍未解决。** 下文 v18 是历史记录；其中“锅相关根因全部解决”和若干失败归因不能作为已验证结论。接管后的修复、评测和剩余问题记录如下，后续以本节及实际 `result.json` 为准。

**已按用户额度要求暂停：** 2026-12-12 五小时额度已用 50%、剩余 50% 时停止工作，额度监控器已终止当前 v7 评测。v7 保存了 10 个有效 seed（0–7、9、10）的结果，官方成功 1/10、流程完成 5/10、同时完成且成功 1/10，属于中止实验。暂停后不再继续修改控制逻辑或启动实验。

**此前默认 v3 行为（历史对照）：** 世界对齐面包坐标系、短轴夹爪对齐、独立恢复、另一臂保护、8 mm / 6° 到位检查及无真值执行保护。对应完整评测为 5/15 官方成功，且这 5 集均完整执行。后续放置试验尚未证明更好，默认关闭；需设置 `ULA_BREAD_SKILLET_VISUAL_PLACE=1` 才启用观测锅心目标、面包在手重定位、2.5 cm 预放置抬升和绕物体目标旋转的备用动作。

### 已核实的问题与改动

1. **面包坐标系不一致。** v2 示范构建器为面包使用世界对齐坐标系，运行时此前却引入另一模板的 yaw 并做 ±60° 折叠。这会同时旋转接近点偏移与手腕。现在统一世界对齐坐标系；仅对有明确长轴的面包，根据观测点云将夹爪闭合轴对准短轴，保持接近点不变。圆形面包不强行估计朝向。
2. **双臂抓取失败后的恢复。** 当锅臂已确认抓持而面包空夹时，面包臂独立打开、抬升、重新视觉定位、居中接近并重试。单臂 VLA 动作会屏蔽另一臂的关节与夹爪命令，避免放开已抓住的锅。仍保留物理抓取确认，未放宽空夹判定。
3. **放置未到位仍释放。** 原 3 cm / 20° 容差会接受约 2 cm、15° 的实际末端误差。任务现使用 8 mm / 6° 容差，未到位时继续收敛；失败则不释放。
4. **锅心检测存在倾斜失效。** 小的 XY 圆拟合残差不能证明锅心正确：阶段 RGB-D 显示部分锅大幅倾斜，旧二维拟合会把高侧锅沿当成中心。离线三维诊断在 seed 0 观察到约 77° 锅面倾角。该诊断尚不能稳定处理所有遮挡，因此未直接替换生产检测器。
5. **抓持姿态与功能目标分离（评测中）。** 通过可选 `RuntimeContext.object_goal_fn`，锅搬运可保持当前抓持姿态，同时保持示范中的锅心目的地；面包放置使用当前观测锅心与面包厚度。此接口默认关闭，不改变其他任务的目标生成。
6. **备用倾斜动作旋转中心错误。** 使用几何目标回调时，放置倾斜动作改为绕面包目标中心旋转；原先绕锅把坐标系旋转，会使面包落点一起偏移。此任务预放置抬升改为 2.5 cm，减少超出可达范围的情况。
7. **放置前面包中心重定位（v6，评测中）。** 在放置前用现有 DINO/SAM + 模板校验重定位面包中心，仅在与预测位置相差不超过 6 cm 时更新抓持平移关系，并保持原旋转估计。定位失败或观测无效时记录拒绝原因，保留原估计。放置执行器在回调后重新取得抓持关系，避免轨迹仍使用旧值。此方案还不能修正面包在手中的旋转误差。

**当前代码的搬锅默认行为：** 保留示范搬运目标。v4–v6 中的“保持当前锅抓持姿态”尚未证明改善完整放置成功率，已转为显式可选试验，需同时设置 `ULA_BREAD_SKILLET_VISUAL_PLACE=1 ULA_BREAD_SKILLET_PRESERVE_GRASP=1` 才启用。v7 评测启用了放置试验、关闭了保持锅姿态；未来复现 v7 需设置 `ULA_BREAD_SKILLET_VISUAL_PLACE=1 ULA_BREAD_SKILLET_PRESERVE_GRASP=0`。各表格记录的是对应实验运行时行为，并非当前默认配置。

控制执行已加入 `ObjectTruthTerminationGuard`；策略与控制分支不读取模拟器物体真值。末尾 `final_evaluation` 中的真值仅用于独立评估。阶段截图、末端位姿和搬运后的 RGB-D 保存在每集 `stages/` 中。

### 评测口径与已完成实验

官方成功条件是 `|dx| < 0.035` **且** `|dy| < 0.035`，并要求面包及锅功能点高度均大于 `0.76 + table_z_bias`；不能仅凭欧氏 `xy_error_m > 0.035` 判失败。新增评测记录分别输出 x/y 误差和高度阈值。

| 版本 | 有效集数 | 官方成功 | 结果目录 |
| --- | ---: | ---: | --- |
| 历史 v18 | 15 | 4/15 | 下文历史目录 |
| 接管原版复现 | 2 | 0/2 | `results/plan_a_bread_takeover_baseline_s0_ep2_20261212` |
| 面包几何 v1 | 5 | 1/5 | `results/plan_a_bread_takeover_geometry_v1_s0_ep5_20261212` |
| 到位精度 v2 | 5 | 2/5 | `results/plan_a_bread_takeover_precision_v2_s0_ep5_20261212` |
| 独立恢复 v3 | 15 | 5/15 | `results/plan_a_bread_takeover_recovery_v3_s0_ep15_20261212` |
| 姿态/功能目标分离 v4 | 9（中止） | 1/9 | `results/plan_a_bread_takeover_anchor_v4_s0_ep15_20261212` |
| 旋转中心与预放置高度 v5 | 15 | 6/15 | `results/plan_a_bread_takeover_pivot_v5_s0_ep15_20261212` |
| 放置前面包视觉校正 v6 | 15 | 5/15 | `results/plan_a_bread_takeover_inhand_v6_s0_ep15_20261212` |
| 恢复示范搬锅姿态 v7 | 10（额度暂停） | 1/10 | `results/plan_a_bread_takeover_demo_transport_v7_s0_ep15_20261212` |

v4 仅完成 seed 0–7、9；已主动停止，不将它当作完整 15 集结果。不同轮次的策略采样可能有变化，小样本改善不能视为稳定成功率提升。v3 中部分案例虽控制流程完成，面包仍掉落，因此必须以 `task_success` 为准。

另需同时报告完成状态：官方条件不要求夹爪已经释放，v5 的 seed 2、12 在控制器中止但面包仍握持时也满足官方成功条件。因此 v5 的 **6/15 官方成功中，仅 4/15 同时完整执行且成功**；控制器完整执行为 8/15。不能将 6/15 表述为成功放入锅中的比例。v3 则有 5/15 同时完整执行且成功。

v6：官方成功 5/15，流程完成 9/15，同时完成且成功 4/15；seed 2 为未释放的官方成功。最终独立评估中，失败 seed 0、1、3、4 的锅面倾角分别约 77°、149°、45°、85°，再次表明只修正面包中心不足以解决锅的抓持稳定性。v7 另修正了在手目标定位的自身夹爪排斥：不因目标靠近其持有夹爪而拒绝，但保留另一臂排斥、语义/模板校验、局部范围与 6 cm 校正上限。

抓取阶段单独统计：v3、v5、v6 的面包物理抓取确认均为 **14/15**，历史 v18 为 **7/15**；v3 中有 2 集通过独立恢复重新确认抓取。这说明面包接近/恢复问题已改善，但物理抓取确认不等于后续搬运不滑移，也不等于最终任务成功。

针对面包坐标系、长轴对齐、失败臂恢复、另一臂动作保护、功能锚点不变性、放置倾斜中心、抓持校正幅度限制、规则调度与示范提取的回归验证：**57 passed、2 skipped**。

```bash
PYTHONDONTWRITEBYTECODE=1 external/pi05/.venv/bin/python -m pytest \
  tests/test_bread_skillet_plan_a.py tests/test_unified_plan_a.py \
  tests/test_rule_compiler.py tests/test_demo_primitive_extraction.py -q -p no:cacheprovider

CUDA_VISIBLE_DEVICES=0,1 GPU=0 ULA_GPU=1 \
XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.55 \
PYTHONDONTWRITEBYTECODE=1 external/pi05/.venv/bin/python scripts/run_plan_a_pilot.py \
  --task place_bread_skillet --task-config demo_clean --episodes 15 --seed 0 \
  --output results/plan_a_bread_takeover_new_run
```

### 历史暂停约定与后续重点（额度限制已解除）

按用户要求，当真实 Codex 五小时额度剩余达到 50% 时暂停。当前评测由 `/tmp/ula_bread_eval.py` 运行，读取本会话额度记录并在已用达到 50% 时停止其自身评测进程组；暂停标记为 `/tmp/ula_bread_quota_pause.json`。此脚本不会停止其他用户进程。原始文件快照保存在 `/tmp/ula_bread_fix_baseline/`，用于区分本次改动与工作区已有改动。

恢复后优先核查锅的实际抓持姿态与搬运/放置接触前后的滑移，尤其是大幅倾斜情况下二维圆拟合仍给出低残差的问题。需要能验证锅面法向和抓持稳定性的视觉闭环；仅改面包目标位置已证明不足。默认保留坐标系、独立恢复、另一臂保护和到位检查等已核实修复。v4–v7 的额外放置方案不应作为已解决方案开启。各轮结果汇总另见 `results/plan_a_bread_takeover_comparison_20261212.json`。

---

本文档汇总 `place_bread_skillet` 任务在 Unified Plan A 管线下的历史三大根因、修复状态、最新 15 集评测数据（`v18`），以及当前剩余瓶颈与下一步改进方向。

---

## 一、历史三大根因解决状态总览

| 根因 | 状态 | 核心改动与验证结果 |
| :--- | :---: | :--- |
| **根因 1**：规则提取器将 `skillet` 当作静止物体，导致锅臂绑定/搬运/跨臂依赖全错，只能手写硬编码坐标 | **已解决** | `v2` 规则（`skillet_left_v2` / `skillet_right_v2`）已置空 `static_entities: []`，正常提取锅臂 `approach / attachment / held_transport(workspace_origin)` 与跨臂依赖；[pilot_runners.py](file:///root/autodl-tmp/workspace/ULA/adapters/unified_plan_a/pilot_runners.py#L832-L1155) 已彻底删除硬编码搬锅坐标，改为通用 `CompiledRuleRunner` 执行。 |
| **根因 2**：离线示范与运行时 Plan A 的 `skillet` 坐标系不对齐，右臂预抓取偏 4 cm、歪 61° | **已解决** | 新增共享模块 [skillet_geometry.py](file:///root/autodl-tmp/workspace/ULA/adapters/unified_plan_a/skillet_geometry.py#L99-L218)，离线提取与运行时统一使用 RANSAC 锅沿圆拟合 + 深度连通域锅把定位（`ransac_bowl_depth_handle`）。左右手 `approach` 相对位姿偏差均降至 `< 0.6 cm`、`< 0.5°`，15 集评测中锅抓取 0 失败。 |
| **根因 3**：举锅后实时视觉闭环（`live_depth_circle_fit`）失效退回盲算，缺少锅在手视觉校验 | **已解决** | 在 [skillet_geometry.py](file:///root/autodl-tmp/workspace/ULA/adapters/unified_plan_a/skillet_geometry.py#L221-L353) 新增 `detect_lifted_skillet_bowl_from_depth`，并在 [pilot_runners.py](file:///root/autodl-tmp/workspace/ULA/adapters/unified_plan_a/pilot_runners.py#L948-L1024) 接入：严格收紧空中锅沿 Z 上界（`pred_z + 0.025`）并按半平面剔除锅把及机械臂干扰，先校验离桌高度再 RANSAC 拟合空中锅心并实时补偿 `T_sk_now`。`v18` 中进入放置阶段的 **7/7（100%）** 均稳定触发，残差仅 `1.3–2.6 mm`。 |

---

## 二、最新 15 集评测结果（`v18`，`demo_clean`，`seed 0–15`）

评测命令：
```bash
/root/autodl-tmp/workspace/ULA/external/pi05/.venv/bin/python scripts/run_plan_a_pilot.py \
  --task place_bread_skillet --task-config demo_clean --episodes 5 --seed 0 \
  --output results/plan_a_pilot_place_bread_skillet_clean_ep5_s0_v18

/root/autodl-tmp/workspace/ULA/external/pi05/.venv/bin/python scripts/run_plan_a_pilot.py \
  --task place_bread_skillet --task-config demo_clean --episodes 10 --seed 5 \
  --output results/plan_a_pilot_place_bread_skillet_clean_ep10_s5_v18
```
*(注：`seed 8` 因仿真初始化 `UnStableError` 自动跳过，共评测 15 个有效 seed。)*

### 汇总指标

- **总体任务成功率**：**4 / 15（26.7%）**
- **控制器走完全流程**：**7 / 15（46.7%）**
- **进入放置阶段后的成功率**：**4 / 7（57.1%）**
- **空中锅心实时视觉闭环（`live_depth_circle_fit`）触发率**：**7 / 7（100%）**（拟合残差 `1.3–2.6 mm`，内点数 `483–1305`）
- **锅抓取失败次数**：**0 / 15**

### 逐集明细

| Seed | 锅臂 | 走完全程 | 任务成功 | 实时锅心来源 | 拟合残差 / 内点 | 空中修正量 `delta_xyz (m)` | 最终 `xy_err (m)` | 失败阶段与原因 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 0 | right | 否 | 否 | - | - | - | 0.5867 | `left_001_grasp`: `bread_grasp_not_confirmed:empty_close_aborted` |
| 1 | left | 否 | 否 | - | - | - | 0.4503 | `right_001_grasp`: `bread_grasp_not_confirmed:empty_close_aborted` |
| 2 | left | 是 | **是** | `live_depth_circle_fit` | 2.6 mm / 1305 | `[-0.0035, -0.0010, +0.0023]` | **0.0177** | - |
| 3 | left | 否 | 否 | - | - | - | 0.6724 | `right_001_grasp`: `bread_grasp_not_confirmed:empty_close_aborted` |
| 4 | left | 否 | 否 | - | - | - | 0.4427 | `right_001_grasp`: `bread_grasp_not_confirmed:empty_close_aborted` |
| 5 | right | 是 | **是** | `live_depth_circle_fit` | 1.4 mm / 550 | `[+0.0078, +0.0022, -0.0254]` | **0.0233** | - *(成功补偿 2.54 cm 下垂)* |
| 6 | left | 否 | 否 | - | - | - | 1.2538 | `right_001_grasp`: `bread_grasp_not_confirmed:empty_close_aborted` |
| 7 | left | 否 | 否 | - | - | - | 0.4527 | `right_001_grasp`: `bread_grasp_not_confirmed:empty_close_aborted` |
| 9 | left | 是 | 否 | `live_depth_circle_fit` | 2.4 mm / 1181 | `[-0.0012, +0.0013, +0.0140]` | 0.9757 | 放置阶段多次 `IK_FAIL`，面包释放后滑落出锅 |
| 10 | right | 否 | 否 | - | - | - | 2.0277 | `left_001_grasp`: `bread_grasp_not_confirmed:empty_close_aborted` |
| 11 | left | 是 | 否 | `live_depth_circle_fit` | 2.5 mm / 1118 | `[-0.0018, +0.0024, +0.0097]` | 0.0555 | 放置阶段多次 `IK_FAIL`，`xy_err` 略超 3.5 cm 阈值 |
| 12 | left | 是 | **是** | `live_depth_circle_fit` | 2.3 mm / 1021 | `[+0.0100, +0.0020, +0.0056]` | **0.0265** | - |
| 13 | left | 是 | **是** | `live_depth_circle_fit` | 2.4 mm / 1173 | `[+0.0002, +0.0034, +0.0023]` | **0.0118** | - |
| 14 | left | 是 | 否 | `live_depth_circle_fit` | 1.3 mm / 483 | `[+0.0045, +0.0034, +0.0095]` | 0.0462 | 放置阶段 `IK_FAIL`，面包在锅内但 `xy_err` 略超 3.5 cm 阈值 |
| 15 | left | 否 | 否 | - | - | - | 0.5284 | `right_001_grasp`: `bread_grasp_not_confirmed:empty_close_aborted` |

---

## 三、当前剩余主要问题（按影响占比排序）

在锅相关的三大根因全部解决后，11 次失败中暴露出的剩余瓶颈非常集中：

### 问题 A：面包抓取空夹/撞飞（占全部失败的 8 / 11 = 72.7%）
- **现象**：`seed 0 / 1 / 3 / 4 / 6 / 7 / 10 / 15` 全部在 `bread` 抓取阶段因 `bread_grasp_not_confirmed:empty_close_aborted` 中止；其中 4 集（`seed 0 / 3 / 6 / 10`）的面包被直接碰下桌（最终 `bread_z ≈ 0.01–0.04 m`）。
- **可能原因**：
  1. **面包初始朝向（yaw）或预抓取偏移不稳定**：[pilot_runners.py](file:///root/autodl-tmp/workspace/ULA/adapters/unified_plan_a/pilot_runners.py#L899-L909) 中对 `bread` 的 yaw 做了 ±60° 折叠/置零保护，与示范中面包抓取预姿态可能存在偏差。
  2. **双臂并行抓取无重试机制**：[pilot_runners.py](file:///root/autodl-tmp/workspace/ULA/adapters/unified_plan_a/pilot_runners.py#L1019-L1064) 的 `dual_vla_fn` 一次失败即整集判负，不像单臂 `vla_fn` 有回退重抓。
  3. **面包材质/尺寸较窄**：WorldLA 在 `dual_independent=True` 下同时推两臂，面包臂闭合时机偏早或偏移 1–2 cm 就会空夹或扫飞面包。

### 问题 B：放置阶段右臂 `IK_FAIL` 导致姿态退化与落点偏心（占全部失败的 3 / 11 = 27.3%）
- **现象**：`seed 9 / 11 / 14` 均在 `place` 阶段出现 `[curobo] right plan failed: MotionGenStatus.IK_FAIL` 与 `mplib` 规划失败，随后退化到带倾角（`tilt_deg = 12/18/24°`）候选位姿放面包：
  - `seed 11`（`xy_err = 5.55 cm`）与 `seed 14`（`xy_err = 4.62 cm`）：面包已落入锅内/锅沿，仅略超官方 `|dx|, |dy| < 3.5 cm` 的严格中心判定；
  - `seed 9`：退化姿态释放后从锅边滑出。
- **可能原因**：
  1. `enable_approach_yaw_symmetry=False` 限制了 `execute_place` 只能尝试 `yaw=0`，一旦演示里的抓取姿态与空中锅位置组合导致 `yaw=0` 无 IK 解，就会退化到倾斜手腕（`tilt_deg`），引起释放点偏移或滑落。
  2. 空中锅心圆拟合返回的是锅沿高度 `z_top`，且未对长条面包在夹爪中的偏心（closure attachment 误差）做额外中心校准。

---

## 四、建议下一步优先级

1. **优先攻克问题 A（面包抓取，预期可把成功率从 26.7% 拉升至 60%+）**：
   - 核查 `bread` 在 `demo_clean` 下的点云主轴 yaw 与 `left_v2 / right_v2` 示范中 `bread` 的 `approach` 相对位姿是否对齐（类似此前排查 `skillet` 坐标系的方式）。
   - 在 `dual_vla_fn` 中为未抓稳的一臂增加独立回退重试（仅重试失败臂，不动已抓稳的锅臂）。
2. **其次优化问题 B（放置阶段 `IK_FAIL` 与 3.5 cm 落点精度）**：
   - 在 `place` 阶段对面包放开 `yaw` 对称候选（如 `0° / 180°`），优先用水平无倾角解，避免被迫退化到 `tilt_deg = 18°–24°`。
   - 检查 `seed 9 / 11 / 14` 触发 `IK_FAIL` 时的目标位姿与工作空间边界，必要时微调举锅悬停位置（或放宽悬停高度与 `preplace_lift_m`）。

---

## 五、相关文件索引

- 锅体规范坐标系 & 空中锅心实时检测：[skillet_geometry.py](file:///root/autodl-tmp/workspace/ULA/adapters/unified_plan_a/skillet_geometry.py)
- Plan A `place_bread_skillet` 运行器：[pilot_runners.py](file:///root/autodl-tmp/workspace/ULA/adapters/unified_plan_a/pilot_runners.py#L832-L1155)
- `v2` 示范规则：[left_v2/rule.yaml](file:///root/autodl-tmp/workspace/ULA/results/demo_primitives_place_bread_skillet_skillet_left_v2/tasks/place_bread_skillet/rule.yaml)、[right_v2/rule.yaml](file:///root/autodl-tmp/workspace/ULA/results/demo_primitives_place_bread_skillet_skillet_right_v2/tasks/place_bread_skillet/rule.yaml)
- `v18` 评测结果：[ep5_s0_v18/summary.json](file:///root/autodl-tmp/workspace/ULA/results/plan_a_pilot_place_bread_skillet_clean_ep5_s0_v18/summary.json)、[ep10_s5_v18/summary.json](file:///root/autodl-tmp/workspace/ULA/results/plan_a_pilot_place_bread_skillet_clean_ep10_s5_v18/summary.json)
