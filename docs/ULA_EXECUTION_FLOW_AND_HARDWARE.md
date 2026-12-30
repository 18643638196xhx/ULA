# ULA 运行时执行流程、模型算法、切换决策与 GPU/CPU 分布说明

本文档按**时间顺序**说明 ULA 在一条任务执行过程中的全部核心模块、所使用的模型与算法基本信息、阶段切换/决策条件，以及各环节在 **GPU** 与 **CPU** 上的运行分布。

---

## 1. 一览表：时间顺序与 GPU / CPU 分布

| 执行顺序 | 阶段 | 核心模型 / 算法 | 运行设备 | 对应核心文件 |
| :--- | :--- | :--- | :--- | :--- |
| **第 0 步** | 规则编译与标定加载 | `CompiledRulePlan` + `FrameCalibration` | **CPU** | `adapters/rule_compiler.py`<br>`adapters/runtime_frame_calibration.py` |
| **第 1 步** | 初始视觉感知与校验 | 3D 模板匹配 + **GroundingDINO** + **SAM** + PCA/180°消歧 | **GPU**（GroundingDINO/SAM）<br>**CPU**（点云/模板/校验/消歧） | `adapters/tabletop_template_matching.py`<br>`adapters/unified_vision/backends.py`<br>`adapters/unified_perception.py` |
| **第 2 步** | 传统控制靠近 (`approach`) | 候选位姿生成 + **CuRobo (`MotionGen`)** | **CPU**（生成候选与容差判定）<br>**GPU**（CuRobo IK 与轨迹优化） | `adapters/primitive_executors.py` |
| **第 3 步** | VLA 闭环精细抓取 (`grasp`) | **WorldLA**（基于 $\pi_{0.5}$）+ 夹爪物理阻塞判定 | **GPU**（WorldLA 动作推理）<br>**CPU**（夹爪闭合确认与附着计算） | `adapters/worldla.py`<br>`adapters/*_compiled_runner.py` |
| **第 4 步** | 搬运 / 放置 / 撤离 | 附着变换 + **CuRobo (`MotionGen`)** | **CPU**（目标反算与分段降级）<br>**GPU**（CuRobo 规划） | `adapters/primitive_executors.py` |

*(注：RoboTwin / SAPIEN 仿真环境本身的渲染与部分物理引擎也在 GPU 运行，但属于测试环境而非 ULA 控制策略本身。)*

---

## 2. 按时间顺序的详细执行过程与切换决策

### 第 0 步：规则编译与隔离初始化（CPU）
* **执行内容**：
  * `rule_compiler.py` 读取离线提取好的 `rule.yaml`（`ula_demo_primitives_v1`），编译为有序阶段序列（`CompiledStage` 列表）。
  * `runtime_frame_calibration.py` 加载机械臂末端（EE/TCP）与世界坐标系的标定矩阵。
  * 挂载 `ObjectTruthTerminationGuard`，在运行时彻底屏蔽仿真器真值与 CAD 访问。
* **决策与输出**：生成确定性的 `CompiledRulePlan`，交给 `CompiledRuleRunner` 按阶段推进。

---

### 第 1 步：初始视觉感知与双保险校验（GPU + CPU）
* **模型与算法基本信息**：
  1. **3D 模板初筛（CPU）**：`tabletop_template_matching.py` 直接将深度图反投影为世界坐标系 3D 点云并做桌面聚类，与示范保存的 `template.npz` 局部点云做几何匹配。
  2. **GroundingDINO（GPU，独立子进程 `UnifiedVisionWorker`）**：开放词表 2D 目标检测模型，输入 RGB 图像与文本提示（如 `bottle|plastic bottle`），输出目标检测框与置信度后传回 CPU（`.detach().cpu().numpy()`）。
  3. **SAM（GPU，`torch.autocast(cuda, dtype=torch.bfloat16)`）**：通用分割模型，在检测框内生成像素级掩码，再由 CPU 结合相机内外参反投影为 3D 世界点云候选。
  4. **点云校验与朝向估计（CPU，NumPy/SciPy）**：
     * `validate_pointcloud_against_template`：过滤点数不足、机械臂末端自遮挡、桌面平面、超大背景与悬空噪点。
     * `_try_template_override` / `_resolve_with_demo_template`：比对候选点云与 `template.npz` 的 3D 尺寸一致性，若 VLM 认错或漏检，则用模板最优候选替换。
     * `estimate_template_z_yaw_rotation`（含 `_oriented_major_axis_xy` 180° 消歧）：对非对称长条物体估计绕 Z 轴朝向。
* **决策与输出**：输出每个目标的 4×4 世界位姿 `T_ref` 与高度特征（如瓶顶 `tops`），随后进入第 2 步。

---

### 第 2 步：传统控制靠近（`move` / `approach`，CPU 调度 + GPU 规划）
* **模型与算法基本信息**：
  * **CuRobo (`MotionGen`)（GPU）**：NVIDIA GPU 并行逆运动学（IK）与碰撞避免轨迹优化器（`TRAJOPT`），输入末端目标 6D 位姿与当前关节角，批量并行求解无碰撞平滑轨迹。
* **切换与决策逻辑（CPU）**：
  1. **基准目标生成**：按 `T_goal = T_ref @ R_z(yaw) @ T_rel` 计算靠近预备点（结合高度锚定与桌面防撞抬升）。
  2. **多角度候选试探**：先尝试 `yaw = 0°`；若 CuRobo 返回规划失败（如 `FINETUNE_TRAJOPT_FAIL`），按预设候选 Yaw 序列自动重试；双臂同步规划失败时，`execute_move_pair` 自动降级为左右臂依次靠近。
  3. **切换到 VLA 的判定条件**：当实际末端位姿与目标误差满足容差（如位置 `<= 3 cm`、姿态 `<= 20°`）时，`approach` 阶段结束，**控制权移交给 VLA**。

---

### 第 3 步：VLA 闭环精细抓取（`grasp`，GPU 推理 + CPU 状态确认）
* **模型与算法基本信息**：
  * **WorldLA（GPU）**：基于 $\pi_{0.5}$（`pi05`）架构的视觉-语言-动作大模型（默认权重 `checkpoints/worldla_merged`）。每次推理输出 `chunk_steps = 10` 的动作块，采用 `tail_blend`（`blend = 0.25`）平滑插值。输入为多视角相机 RGB + 机械臂本体状态 + 自然语言指令；双臂独立抓取时启用 `dual_independent=True` 分别跟踪左右臂。
* **切换与决策逻辑（CPU，在 `policy_without_truth` 隔离下运行）**：
  1. **成功提前退出**：每步监测夹爪命令与实际测量开合度。当夹爪发出闭合命令且实测开合度**稳定停在物体厚度上**（触发 `physical_gripper_blocked_stable`，且开合度 `>= minimum_blocked_opening`，排除 `0.0` 空夹）时，立即确认抓稳并退出 VLA。
  2. **附着矩阵更新**：抓取确认后，在 CPU 上由闭合瞬间末端位姿与感知物体位姿计算相对附着矩阵 `T_ee_object`，把物体绑定到对应末端。
  3. **超时失败判定**：若达到最大步数预算（如 `180~200` 步，`fixed_action_budget`）仍未检测到有效夹持，判定抓取失败并中止该集。

---

### 第 4 步：切回传统控制完成搬运、放置与撤离（CPU 调度 + GPU 规划）
* **执行内容**：控制权再次切回 **CuRobo（GPU）**。
* **决策与容错逻辑（CPU）**：
  * **搬运与放置（`transport` / `place`）**：利用 `T_ee_object` 与目标位置反算末端目标位姿；若基准角度不可达，自动尝试绕 Z 轴候选旋转角（`±60°, ±90°, ±120°, ±150°, 180°`）。
  * **安全撤离（`retreat`）**：张开夹爪并垂直抬升；若全段抬升失败，自动拆分为两段半程（`0.5 * delta`）或按 `0.75 / 0.50` 比例缩放抬升。
* **最终评测**：全部阶段完成后，仅在最末尾调用仿真器 `task.check_success()` 记录最终成败（不参与任何控制决策）。
