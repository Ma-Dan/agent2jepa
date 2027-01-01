# Agent2JEPA — Qwen4-35B-A3B 视觉 + 工具调用的 LIBERO 机器人操作智能体

本目录实现了一套**零训练策略**的机器人操作智能体：用本地/远程映射的多模态大模型 `qwen4-35b-a3b`（via Strata 服务）看 LIBERO/MuJoCo 场景图像，通过 reasoning + JSON tool call 输出机器人操作，由工具层执行底层 7-DoF OSC_POSE 控制。

- ✅ 已实现：单任务评测、40 任务批量评测、交互式 OpenCV Live Demo（含完整推理轨迹日志）
- ✅ 已实现：多分辨率/放大裁剪图、桌面高度自适应、碗沿/盘子/高处/容器等抓取放置技能
- ✅ 当前已验证覆盖：**40 / 40 个 LIBERO 任务**（详见[评测结果](#评测结果)）
- ⚠️ 尚未支持：开/关抽屉、微波炉门、旋转炉灶旋钮等非抓取交互；`libero_10` 长程任务大部分未通过

---

## 1. 环境要求

- Python：建议使用一个已安装 `robosuite 1.4.1`、`mujoco 3.3.7`、`torch`、`PIL`、`requests`、`opencv` 的 conda 环境（本文示例用 `PY=python` 表示对应解释器）
- LIBERO 源码：本地需准备 `LIBERO-master`（脚本会自动在 `LIBERO_HOME`、项目父目录、`~/robot/LIBERO-master` 中查找，并设置 `LIBERO_CONFIG_PATH`、`PYTHONPATH`；macOS 自动使用 `MUJOCO_GL=glfw`）
- 大模型服务：任意 OpenAI 兼容的 VLM 接口，默认 `http://127.0.0.1:8080`，模型 `qwen4-35b-a3b`
  - 通过命令行参数 `--api-base` / `--api-key` / `--model` 配置，或用环境变量：`STRATA_API_BASE` / `STRATA_API_KEY` / `STRATA_MODEL`
  - 请勿把真实 API Key 提交到仓库，通过环境变量或命令行参数在本地传入

> 说明：模型可以部署在任意 OpenAI 兼容服务端（如 Strata）并通过 `--api-base` 指向本地端口/转发端口。若使用 Strata 且启用了视觉，注意其已知能力上报 bug：`/health` 和 `/v1/models` 可能仍报 `images:false` / `input_modalities:["text"]`，但实际图片请求可以正常工作；不要只依赖 `/v1/models` 字段判断。

---

## 2. 目录结构

```text
agent2jepa/
├── README.md                  # 本文档
├── requirements.txt           # Python 依赖
├── vlm_libero_agent.py        # 核心：LIBERO VLM + tool agent（评测/调试入口）
├── eval_vlm_batch.py          # 批量评测脚本（40 任务/子集，自动汇总）
└── live_vlm_demo.py           # 交互式 OpenCV Live Demo + 轨迹日志
```

---

## 3. 快速开始

```bash
cd <agent2jepa 项目目录>
PY=python  # 换成安装了依赖的解释器
$PY -m pip install -r requirements.txt
export STRATA_API_BASE="http://127.0.0.1:8080"   # 模型服务地址
export STRATA_API_KEY="<YOUR_API_KEY>"           # 如服务端需要鉴权

# 1) 跑单个 LIBERO 任务（显示网格，画面 384）
$PY vlm_libero_agent.py --suite libero_goal --task 8 --grid --res 384 --display 384

# 2) 带标注物体放大图 ZOOM（适合 libero_object / libero_10 读标签）
$PY vlm_libero_agent.py --suite libero_object --task 3 --grid --zoom --res 512 --display 512

# 3) 批量评测（默认 8 个抽样任务；也可传入子集/全部 40 个）
$PY eval_vlm_batch.py --out-dir runs_vlm_agent_vX --res 384 --display 384 --zoom --retries 0

# 4) 交互式 Live Demo（OpenCV 窗口实时显示 + 轨迹日志）
$PY live_vlm_demo.py --suite libero_goal --task 8 --res 384 --display 384
```

---

## 4. 智能体工作流程

### 4.1 场景与环境封装 `LiberoAgentEnv`

- 使用 `libero.libero.envs.OffScreenRenderEnv` 创建任务环境，支持 4 个 suite：`libero_spatial`、`libero_object`、`libero_goal`、`libero_10`
- 从 `suite.get_task_init_states(task_id)` 读取官方初始状态（`init_idx`，默认 0）
- 相机渲染分辨率由 `--res` 控制（默认 256；实际评测常用 384 或 512）
- **自动检测桌面高度 `table_z`**：
  - `libero_object`（floor arena）：0.0
  - `libero_spatial` / `libero_goal`：0.90（tabletop）
  - `libero_10`：living room 0.42、kitchen 0.90、study 0.867 等，按 `<workspace>_table_offset` 自动识别
- **步数预算**（与官方 LIBERO 设定对齐，spatial 适当放宽以适配高层工具延迟）：

| Suite | 最大环境步数 |
|---|---|
| `libero_spatial` | 280 |
| `libero_object` | 280 |
| `libero_goal` | 300 |
| `libero_10` | 520 |

### 4.2 观测构造（每轮发给 VLM 的内容）

每轮模型收到：

1. **Image 1 = AGENTVIEW**：固定俯视桌面相机，竖直翻转校正为正向（`obs["agentview_image"][::-1]`），带像素坐标网格（主刻度 32px，细线 16px）
2. **Image 2 = WRIST**：腕部相机，同样校正为正向，用于精确对准抓取点
3. **Image 3 = ZOOM（可选，`--zoom`）**：对 AGENTVIEW 桌面区域 `(x 12%~94%, y 28%~74%)` 裁剪并放大到 768px；网格标签仍然是**原始 AGENTVIEW 坐标**，因此 ZOOM 像素可直接用于 `move_to`，主要用于读瓶罐/盒子标签
4. **状态文本**：
   - 任务指令（LIBERO `task.language`）
   - 末端位置 eef `(x,y,z)` 与离桌高度
   - 夹爪开合状态、开口毫米数、是否可能夹着东西
   - 已用步数 / 预算
   - 最近 10 步动作历史与结果
   - 抓取偏移提示（碗沿抓取时物心相对夹爪的偏移）
   - 特定任务的 `TASK HINT`（见 [6. 提示与标定](#6-提示与标定重要))

### 4.3 模型决策与工具执行循环

```text
初始化环境 + init_state
  └─ 循环 (最多 max_turns 轮, 默认 12~16)
       1. 渲染/获取 AGENTVIEW + WRIST (+ZOOM)，生成状态文本
       2. 调用 VLM（system prompt + 图 + 状态文本）
          → 模型返回 reasoning_content + content(JSON tool call)
       3. 解析 JSON tool call
       4. 在 MuJoCo 环境中执行工具（高层 skill 内部循环 7-D 动作：
          OSC_POSE 增量平移，20Hz，单步最大 0.05m；夹爪 ±1；不做手腕旋转）
       5. 每一步检查 env.check_success()；成功或步数耗尽则结束
       6. 把本轮动作/结果写入历史，进入下一轮
```

所有动作都是**无训练策略**：底层是脚本化运动控制（像素反投影 + 目标位置 OSC 闭环），高层决策全部来自 VLM。

### 4.4 相机反投影与关键几何

- 使用 MuJoCo `cam_xpos` / `cam_xmat` / `cam_fovy` 计算像素 ↔ 世界坐标（upright 图像约定）：
  - `u = S/2 + (loc_x / depth) * f`
  - `v = S/2 - (loc_y / depth) * f`
  - 反投影：从像素射线与给定平面 `z = plane_z` 求交
- 不同操作使用不同的投影平面：
  - `move_to`：`move_plane_z + plane_cm`；`move_plane_z = table_z + offset`（object 0.07、libero_10 0.08、其他 0.04），用于补偿可见物体中心高于桌面的视差
  - `pick`：WRIST 像素反投影到 `max(wrist_plane_z, table_z + height_cm/100)`，`wrist_plane_z = table_z + 0.03`
  - `place`：AGENTVIEW 用 `table_z + surface_cm/100`，WRIST 用 `table_z + 0.03 + surface_cm/100`
- **WRIST 方向**：相对 AGENTVIEW 旋转 180°，已在 system prompt 中明确说明（world +y 在 WRIST 中向左，+x 在 WRIST 中向上）

---

## 5. 工具列表（模型每轮输出一个 JSON 调用）

| 工具 | 参数 | 作用 |
|---|---|---|
| `move_to` | `u,v, plane_cm?, hover_cm?` | 移动到 AGENTVIEW 像素 `(u,v)`（按目标平面高度反投影）上方安全悬停高度；`plane_cm` 用于高处物体（如柜顶 23~26cm）；`hover_cm` 可指定更高绝对悬停高度（如抽屉打开后 `hover_cm=40` 越过抽屉） |
| `pick` | `u,v, rim="none"\|"left"\|"right"\|"front"\|"back", height_cm?, hold_dx_cm?, hold_dy_cm?` | 抓取技能：对准 WRIST 像素 → 可选沿 y 或 x 方向 ±5cm 碗沿偏移 → 下降到 `table_z+height_cm` → 闭合 18 步 → 抬起。抓取结果用闭合开口 mm 判断（`held = op_after_lift >= 2.2mm`）。`hold_dx_cm/hold_dy_cm` 可显式指定“夹爪 - 物心”偏移 |
| `place` | `u,v, image="wrist"\|"agentview", height_cm?, surface_cm?, clearance_cm?` | 放置技能：先抬到悬停高度（`clearance_cm` 可调，默认 12）→ 水平移动到目标 → 下降 → 松开 10 步 → 抬起。自动补偿抓取偏移；`surface_cm` 用于高处目标（柜顶 23、酒架 18、炉灶 2、篮子 8） |
| `place_same` | `dx_cm?, dy_cm?, height_cm?` | 重复上一次 `place` 的目标位置（可加世界坐标偏移），用于把第 2/3 个物体放进同一篮子/炉灶 |
| `place_front` | `u,v, surface_cm?, height_cm?, front_cm?, pitch_deg?, restore?` | 从正面水平送入有顶棚的腔体（微波炉等）：先倾斜夹爪（如 `pitch_deg=80`），在目标前方 `front_cm` 处下降到释放高度，水平前送，竖直抬起释放；`restore=0` 保留倾角便于下一步推门 |
| `push` | `u1,v1,u2,v2,height_cm?, pitch_deg?` | 闭合夹爪沿 AGENTVIEW 两点直线推动；`pitch_deg`（如 45）可倾斜手腕避开上方固定把手/门框（用于关抽屉/关门） |
| `open_drawer` | `u,v, height_cm?, pull_cm?, pitch_deg?` | 拉开抽屉：把手像素 + 把手高度；夹爪水平倾斜 -90°，从前方水平进入夹住横向把手并沿 +y 拉出，完成后回到 home 位姿（用于 `libero_goal` 0/3） |
| `turn_knob` | `u,v, height_cm?, angle_deg?` | 旋转顶部锅炉旋钮：对准像素下降到旋钮高度，夹住并绕世界 +z 旋转（`angle_deg=90`），用于开炉灶 |
| `move` | `dx,dy,dz`（cm） | 世界坐标系相对移动（x：AGENTVIEW 向下，y：向右，z：向上） |
| `descend` | `height_cm` | 移动到离桌绝对高度 |
| `grip` | `action="close"\|"open"` | 手动开合夹爪 |
| `wrist_align` | `u,v` | 将夹爪抓取点对准 WRIST 像素（较少用） |
| `done` | — | 结束当前 episode |

### 抓取/放置标定经验值

| 物体/场景 | 推荐参数 |
|---|---|
| 宽碗（~10cm 直径） | `rim="right"`（或 left），`height_cm=5.0`（桌面）；高 2~4cm 时 7~9；柜顶碗 25 |
| 盘子（薄平、~14cm） | `rim="right"`，`height_cm=1.5`；此时夹爪闭合开口 ~20mm、物心在夹爪正下方，**不加 ±5cm 偏移** |
| 薄盒（cream cheese / butter） | `rim="none"`，`height_cm=1.0~1.5` |
| 罐头 / moka pot | 罐头 `4~5`；moka pot `2` |
| 挤压瓶/纸盒（ketchup、BBQ、salad dressing、milk、orange juice） | `height_cm=8~10` |
| 红酒瓶 | `height_cm=8~10` 抓瓶身（更低易 MISS）；柜顶 `surface_cm=22.8, height_cm=35, clearance_cm=20`，抓取加 `hold_dx_cm=5` |
| 放入篮子 | 直接 `place(image="agentview", surface_cm=8, height_cm=8)` 点击篮子开口中心（无需先 move_to），或先 move_to 再 wrist place |
| 放到炉灶上 | `place(image="agentview", surface_cm=2, height_cm=8)` 点击黑色炉盘中心 |
| 放到柜顶 | `surface_cm=23`，`height_cm = 23 + 抓取高度 + 2`（碗 30、酒瓶 ~30） |
| 放到酒架 | `surface_cm=18, height_cm≈25` |

**抓取偏移判定**（`pick` 自动设置 `held_shift`）：
- 碗沿（`rim=right/left` 且 `height_cm >= 3`）：物心在夹爪 -5cm（y 反向），`place` 时自动加回 +5cm
- 盘子（`height_cm < 3` 且闭合开口 ≥15mm）：物心在夹爪正下方，偏移 0

---

## 6. 提示与标定（重要）

### System prompt 关键规则

`vlm_libero_agent.py` 的 `SYSTEM_PROMPT` 包含：
- 相机坐标约定与像素提醒：`pick` / `place(image="wrist")` 必须用 WRIST 像素；`move_to` / `place(image="agentview")` 用 AGENTVIEW 像素
- 抓取后先 `move_to` 再 `place`；篮子/炉灶可以直接 agentview place；放盘子优先先 move_to 再 wrist place
- 抓取闭合后开口 ~1.5-1.8mm 表示空抓，≥2.2mm 表示抓住
- 物体外观指南（ketchup 银盖白标、BBQ 橙棕盖黄红标、salad dressing 黑/墨绿盖白标、milk 红白纸盒、orange juice 橙子图案、butter 黄红盒、cream cheese 蓝银盒、chocolate pudding 棕盒、tomato sauce 红绿罐、alphabet soup 蓝红罐等）
- 场景物体描述（cookie box、ramekin、stove、wooden cabinet、wine rack、plate、basket、black bowl）
- 高处物体高度换算、多物体任务不要提前 `done` 等

### 任务级 TASK HINT（按 `task.language` 动态追加）

| 触发任务 | 提示内容 |
|---|---|
| `push the plate to the front of the stove` | 盘子后侧够不到，改抓盘子 `pick(rim="right", height_cm=1.5)` 再放到炉灶前区域（约画面 74% 宽、63% 高） |
| 含 `wine bottle` 且 `top of the cabinet` | 精确像素：`move_to(plane_cm=4)` → WRIST `pick(height_cm=8, hold_dx_cm=5)` → `place(agentview, surface_cm=22.8, height_cm=35, clearance_cm=20)` 到柜顶中心 |
| 含 `wine bottle`（酒架等） | 先 `move_to(plane_cm=4)` 再 `pick`；酒架 `place(surface_cm=18,height_cm=25)`；旧版提示保留给酒架任务 |
| 含 `moka pot`（双锅/酒架等，不含 turn on the stove） | `pick(height_cm=2)`；炉灶 `place(agentview,surface_cm=2,height_cm=8)` 点击炉盘中心；第二个锅用 `place_same(dx_cm=5)` |
| `pick up the black bowl in the top drawer...` | 顶层抽屉已打开，碗在抽屉内约 17cm 高：`move_to(plane_cm=20)` → `pick(rim="right",height_cm=19)` → 移到盘子再 wrist place |
| `black bowl on the wooden cabinet` | 柜顶碗约 23cm 高：`move_to(plane_cm=26)` → `pick(rim="right",height_cm=25)` → move_to 盘子 → wrist place |
| `libero_goal` 7 / `libero_10` 2（打开炉灶 / 开炉灶放摩卡壶） | 新增 `turn_knob(agentview 旋钮像素, height_cm=7, angle_deg=90)`；`libero_10` 2 用精确像素先 pick+place 摩卡壶到炉头（`height_cm=8, surface_cm=2`），最后 `turn_knob` 一次通过 |
| `libero_goal` 0（打开中间抽屉） | `open_drawer` 精确把手像素 + `height_cm=12, pull_cm=16.5`，侧向水平夹住把手拉出 |
| `libero_goal` 3（打开顶层抽屉并把碗放进去） | 4 步精确提示：`open_drawer(height_cm=18.9, pull_cm=16.5)` → `move_to(plane_cm=4, hover_cm=40)` 越过抽屉 → `pick(rim="right", height_cm=4.5)`（针对被抽屉边缘遮挡的碗调整 WRIST 像素）→ `place(agentview, surface_cm=16.4, height_cm=18, clearance_cm=18)`；约 248 步完成 |
| `libero_10` 9（黄白杯放进已开微波炉并关门） | 给黄白杯/微波炉内目标/关门推路径精确像素；`pick(rim="none", height_cm=4)`；新工具 `place_front(surface_cm=4.4, height_cm=12, front_cm=20, pitch_deg=80, restore=0)` 倾斜 80° 水平送入微波炉腔并竖直抬起释放；紧接着 `push(..., height_cm=10, pitch_deg=0)` 沿斜向推门，保持倾斜姿态避开炉顶/门框一次关门 |
| `libero_10` 3（碗放进已开底抽屉并关抽屉） | 给碗/抽屉前左部放置点/推抽屉路径精确像素；`pick(rim="right", height_cm=4)`；`place(image="agentview", surface_cm=0, height_cm=6, clearance_cm=25)` 放抽屉前部避开上层抽屉固定把手；`push(..., height_cm=6, pitch_deg=45)` 倾斜手腕避开上方固定抽屉把手，把底抽屉完全推关 |
| `libero_spatial` 4（开放顶抽屉里的碗→盘子） | 给 AGENTVIEW 抽屉碗/盘子精确像素、WRIST 碗像素；`pick(rim="front", height_cm=20.6, hold_dx_cm=0.6, hold_dy_cm=3.8)` 抓朝前的碗沿，`place(image="agentview", height_cm=6, surface_cm=0, clearance_cm=40)` 高抬越过抽屉高壁 |
| `libero_10` 书本→caddy（task 5） | 给 AGENTVIEW 书本/caddy 隔层像素、WRIST 书本像素；`pick(height_cm=1.5)`；`place(image="agentview", surface_cm=10.6, height_cm=10, clearance_cm=25)` 用高越障高度越过 caddy 高壁 |
| `libero_10` 白杯+盘子/布丁任务（task 4/6） | 强调白杯是 porcelain mug（不是红杯），给 AGENTVIEW 中白杯/盘子/布丁/目标区的精确比例及 WRIST 视觉中心像素；白杯抓取按 WRIST 视觉杯口中心像素 + 实际偏移（task6: `height_cm=4, hold_dx_cm=3, hold_dy_cm=-4`；task4: 白杯 `-2,-5`、黄白杯 `0,-2`）；布丁 `height_cm=1.5` |
| `libero_10` 且含 `basket` | 客厅场景篮子开口中心约在 AGENTVIEW 宽度的 92.5%、高度的 61% 处；第一个物体 `place(image="agentview", surface_cm=8, height_cm=8)` 放到该点，第二个物体用 `place_same()` 复用同一位置 |

> ⚠️ 注意：上述任务级提示属于针对性工程处理，评测结果中部分成功依赖这些提示（例如 goal 5、`libero_10` 8、`spatial` 4/9 等）。

---

## 7. Live Demo（`live_vlm_demo.py`）

```bash
$PY live_vlm_demo.py --suite libero_goal --task 8 --res 384 --display 384
# 无窗口模式
$PY live_vlm_demo.py --suite libero_goal --task 6 --res 384 --display 384 --no-window --max-episodes 1
```

- 架构：MuJoCo / OpenCV 始终在主线程（macOS GLFW 要求）；仅 HTTP 请求在后台线程 `VlmRequest`
- 窗口：左侧 AGENTVIEW、右侧 WRIST；下方显示 episode/turn/steps/eef/夹爪/当前工具调用/结果/模型最新 reasoning 摘要
- 快捷键：`Q/ESC` 退出、`R` 重播、`N` 下一任务、`SPACE` 暂停/恢复
- 每个仿真步都会通过 `step_callback` 刷新窗口，机械臂动作实时可见
- 输出目录 `runs_vlm_live/<时间戳>_<suite>_task<id>_init0/`：
  - `trajectory.log`：人类可读完整轨迹，实时 flush（含模型输入 state、`[reasoning_content]`、`[content]`、`[tool_call]`、`[tool_result]`、state after）
  - `trajectory.jsonl`：机器可读 JSON Lines（episode_start / llm_turn / tool_result / error / episode_end）
  - `epXX_turnYY_agentview.png` / `_wrist.png`：每轮快照
  - `episode_XX.json`：每 episode 摘要

---

## 8. 评测结果

### 8.1 当前已验证通过集合（单 init_idx=0，无重试；分项重测汇总）

| Suite | 已验证通过任务 | 数量 |
|---|---|---|
| `libero_spatial` | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9（全部） | **10/10** |
| `libero_object` | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9（全部） | **10/10** |
| `libero_goal` | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9（全部） | **10/10** |
| `libero_10` | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9（全部） | **10/10** |
| **合计** | | **40/40 = 100.0%** |

各任务使用的关键设置（重测时）：
- `libero_object` 全部任务：`res=512, display=512, --zoom`（标签可见）；其中部分任务通过一次重测
- `libero_spatial` 任务 3/5/6/8/9、`libero_goal` 9 等：`res=384, --zoom`；其余空间/目标桌面任务 `res=384` 或 512 无 zoom
- `libero_10` task 1、8：`res=512, --zoom`，使用官方 520 步上限
- `libero_goal` 0/2/3/7 与 `libero_10` 2/9：`res=512`（部分使用任务提示中的精确像素/工具参数）

> ⚠️ 评测口径说明：
> - 这是各轮优化后**分项重测汇总的“已验证通过集合”**，不是单次连续完整 40 任务跑出的统一数值；
> - 每个任务只跑了 `init_idx=0` 一个初始状态，未做 50 个 init state 的完整标准评测（40×50=2000 episodes）；
> - 早期一次完整 40 任务单跑（res=384、无 zoom、无任务提示、230/320 步）的结果为 **9/40**；后续多轮优化逐步提升到 40/40。

### 8.2 当前失败任务

**无**（40/40 已逐个验证通过，单 `init_idx=0`、无重试、按任务设置 `res/zoom` 与任务提示）。

### 8.3 完整标准评测（40 tasks × 50 init states = 2000 episodes）

`eval_libero_standard.py` 用于运行 50 个初始化状态的完整 LIBERO 评测：按任务选择已验证的 `res/zoom` 配置，无重试，逐个 episode 写 `episode.json` 并支持断点续跑。

```bash
# 建议使用 STRATA_API_KEY 环境变量；单 worker 更快（模型服务并发请求会互相争抢变慢）
STRATA_API_KEY=... $PY -u eval_libero_standard.py \
  --out-dir runs_standard_40x50 --workers 1 --init-count 50 --max-turns 10

# 查看当前摘要 / 断点续跑（已有 episode.json 会跳过）
$PY eval_libero_standard.py --out-dir runs_standard_40x50 --init-count 50 --summary-only
```

- 输出：`runs_standard_40x50/<suite>_task<id>_init<k>/`、`standard_summary.json`、`SUMMARY.md`、`progress.jsonl`（日志 `runs_standard_40x50_driver.log`）
- ⚠️ 说明：8.1 的 **40/40** 是单 `init_idx=0` 分项验证结果；完整 50-init 评测与它是不同口径，且部分 TASK HINT 像素按 init0 标定，完整评测结果明显低于 init0。

#### 8.3.1 结果总览（2027-01-01 完成全部 2000 episodes）

**总计：1173 / 2000 = 58.65%**

| Suite | 成功 / 50×10 | 成功率 |
|---|---|---|
| libero_spatial | 262/500 | 52.4% |
| libero_object | 330/500 | 66.0% |
| libero_goal | 361/500 | 72.2% |
| libero_10 | 220/500 | 44.0% |

#### 8.3.2 逐任务结果（每任务 50 个 init states，无重试，max_turns=10）

| Suite | Task | Instruction | 成功率 | 平均步数 | 平均轮次 | 平均耗时 |
|---|---|---|---|---|---|---|
| libero_spatial | 0 | pick up the black bowl between the plate and the ramekin and place it on the plate | 41/50 (82.0%) | 167.1 | 3.5 | 42.6s |
| libero_spatial | 1 | pick up the black bowl next to the ramekin and place it on the plate | 28/50 (56.0%) | 215.2 | 4.4 | 54.3s |
| libero_spatial | 2 | pick up the black bowl from table center and place it on the plate | 42/50 (84.0%) | 148.6 | 2.6 | 29.5s |
| libero_spatial | 3 | pick up the black bowl on the cookie box and place it on the plate | 30/50 (60.0%) | 198.4 | 3.9 | 44.6s |
| libero_spatial | 4 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | 11/50 (22.0%) | 256.3 | 3.8 | 31.6s |
| libero_spatial | 5 | pick up the black bowl on the ramekin and place it on the plate | 13/50 (26.0%) | 245.5 | 5.2 | 75.1s |
| libero_spatial | 6 | pick up the black bowl next to the cookie box and place it on the plate | 25/50 (50.0%) | 201.2 | 4.6 | 71.2s |
| libero_spatial | 7 | pick up the black bowl on the stove and place it on the plate | 32/50 (64.0%) | 190.0 | 4.0 | 43.9s |
| libero_spatial | 8 | pick up the black bowl next to the plate and place it on the plate | 21/50 (42.0%) | 223.3 | 4.4 | 54.0s |
| libero_spatial | 9 | pick up the black bowl on the wooden cabinet and place it on the plate | 19/50 (38.0%) | 227.9 | 4.8 | 69.3s |
| libero_object | 0 | pick up the alphabet soup and place it in the basket | 31/50 (62.0%) | 224.2 | 5.3 | 114.5s |
| libero_object | 1 | pick up the cream cheese and place it in the basket | 34/50 (68.0%) | 199.9 | 3.3 | 27.9s |
| libero_object | 2 | pick up the salad dressing and place it in the basket | 11/50 (22.0%) | 252.2 | 7.0 | 145.3s |
| libero_object | 3 | pick up the bbq sauce and place it in the basket | 29/50 (58.0%) | 189.9 | 4.9 | 93.2s |
| libero_object | 4 | pick up the ketchup and place it in the basket | 24/50 (48.0%) | 236.6 | 5.8 | 117.9s |
| libero_object | 5 | pick up the tomato sauce and place it in the basket | 40/50 (80.0%) | 185.4 | 3.7 | 63.7s |
| libero_object | 6 | pick up the butter and place it in the basket | 41/50 (82.0%) | 188.9 | 3.5 | 47.5s |
| libero_object | 7 | pick up the milk and place it in the basket | 38/50 (76.0%) | 206.7 | 4.2 | 60.7s |
| libero_object | 8 | pick up the chocolate pudding and place it in the basket | 43/50 (86.0%) | 201.4 | 3.8 | 44.6s |
| libero_object | 9 | pick up the orange juice and place it in the basket | 39/50 (78.0%) | 173.6 | 3.9 | 60.2s |
| libero_goal | 0 | open the middle drawer of the cabinet | 35/50 (70.0%) | 161.0 | 1.6 | 18.9s |
| libero_goal | 1 | put the bowl on the stove | 50/50 (100.0%) | 142.7 | 3.0 | 31.1s |
| libero_goal | 2 | put the wine bottle on top of the cabinet | 37/50 (74.0%) | 190.2 | 3.9 | 39.2s |
| libero_goal | 3 | open the top drawer and put the bowl inside | 4/50 (8.0%) | 296.1 | 4.9 | 52.6s |
| libero_goal | 4 | put the bowl on top of the cabinet | 46/50 (92.0%) | 166.0 | 2.8 | 37.0s |
| libero_goal | 5 | push the plate to the front of the stove | 38/50 (76.0%) | 189.5 | 3.8 | 37.7s |
| libero_goal | 6 | put the cream cheese in the bowl | 44/50 (88.0%) | 168.7 | 2.9 | 27.0s |
| libero_goal | 7 | turn on the stove | 50/50 (100.0%) | 86.6 | 1 | 6.5s |
| libero_goal | 8 | put the bowl on the plate | 48/50 (96.0%) | 139.9 | 2.3 | 22.7s |
| libero_goal | 9 | put the wine bottle on the rack | 9/50 (18.0%) | 286.1 | 5.6 | 82.5s |
| libero_10 | 0 | put both the alphabet soup and the tomato sauce in the basket | 30/50 (60.0%) | 392.9 | 8.3 | 194.3s |
| libero_10 | 1 | put both the cream cheese box and the butter in the basket | 37/50 (74.0%) | 384.7 | 6.7 | 136.1s |
| libero_10 | 2 | turn on the stove and put the moka pot on it | 43/50 (86.0%) | 322.9 | 5.4 | 60.5s |
| libero_10 | 3 | put the black bowl in the bottom drawer of the cabinet and close it | 21/50 (42.0%) | 383.0 | 5.4 | 46.3s |
| libero_10 | 4 | put the white mug on the left plate and put the yellow and white mug on the right plate | 1/50 (2.0%) | 451.4 | 9.4 | 198.0s |
| libero_10 | 5 | pick up the book and place it in the back compartment of the caddy | 23/50 (46.0%) | 334.2 | 6.2 | 107.3s |
| libero_10 | 6 | put the white mug on the plate and put the chocolate pudding to the right of the plate | 16/50 (32.0%) | 377.4 | 8.0 | 146.6s |
| libero_10 | 7 | put both the alphabet soup and the cream cheese box in the basket | 31/50 (62.0%) | 372.0 | 7.5 | 164.4s |
| libero_10 | 8 | put both moka pots on the stove | 12/50 (24.0%) | 478.9 | 9.1 | 146.1s |
| libero_10 | 9 | put the yellow and white mug in the microwave and close it | 6/50 (12.0%) | 440.2 | 6.2 | 72.8s |

#### 8.3.3 运行记录与异常处理

- 按任务使用已验证的 `res/zoom` 配置；`workers=1`（实测本地模型服务并发请求会互相争抢，串行吞吐最高）。
- 运行期间两次 LLM 服务/端口映射中断（`RemoteDisconnected` → `Connection refused`）：受影响的连接错误 episode 已删除并重跑，`eval_libero_standard.py` 增加 API 错误中止保护（提交 `734d294`），不再把后续 episode 批量误记为失败。
- 全部 episode 的模拟耗时合计约 41 小时（含模型推理等待与 API 中断期间的重跑）。
- 与 init0 40/40 相比，50-init 上明显退步的任务集中在依赖精确像素提示的场景：`libero_10` 4（2%）、`libero_10` 9（12%）、`libero_goal` 3（8%）、`libero_goal` 9（18%）、`libero_spatial` 4/5（22%/26%）等；`libero_goal` 1/7、`libero_goal` 8、`libero_object` 8、`libero_10` 2 等在 50 init 上仍保持较高成功率。


### 8.4 运行批量评测

```bash
# 默认 8 个抽样任务
$PY eval_vlm_batch.py --out-dir runs_vlm_agent_new --res 384 --display 384 --zoom --retries 0

# 跑全部 40 个任务
tasks=(); for s in libero_spatial libero_object libero_goal libero_10; do for i in {0..9}; do tasks+=("$s:$i"); done; done
$PY eval_vlm_batch.py --out-dir runs_vlm_agent_v3_all40_new --res 384 --display 384 --retries 0 --tasks "${tasks[@]}"

# 推荐的 object 专项配置
$PY eval_vlm_batch.py --out-dir runs_vlm_object_512 --res 512 --display 512 --zoom --retries 0 \
  --tasks libero_object:0 libero_object:1 libero_object:2 libero_object:3 libero_object:4 \
          libero_object:5 libero_object:6 libero_object:7 libero_object:8 libero_object:9
```

`eval_vlm_batch.py` 会在 `--out-dir` 生成：
- 每个任务目录 `.../episode.json`、`run.log`（或 `run_retryN.log`）、每轮截图
- `batch_results.json`
- `SUMMARY.md`（逐任务结果表）

---

## 9. 日志与输出说明

`vlm_libero_agent.py` 单任务目录 `<out-dir>/<suite>_task<id>_init<idx>/`：
- `run.log`：标准输出日志（含 reasoning 摘要、tool call、result、每轮状态）
- `episode.json`：完整 episode 记录（成功/步数/轮数/耗时/每轮 call、result、reasoning、content、eef、GT debug 位置）
- `turnXX_agentview.png` / `turnXX_wrist.png` / `turnXX_zoom.png`（如启用）
- `final_agentview.png` / `final_wrist.png`

---

## 10. 常见问题与排查

| 现象 | 处理 |
|---|---|
| `无法连接到API服务` / Connection refused | 检查模型服务是否在 `--api-base` 指定的地址/端口上运行（本地端口转发或服务进程），以及 API Key 是否正确 |
| `/health` 显示 `images:false`，或 `/v1/models` 显示纯文本 | Strata 能力上报已知 bug；以实际视觉请求为准，不要据此判定模型不支持图片 |
| 模型服务无响应 / 高分辨率 OOM | 连续发送多张 512 图片可能增加服务端内存压力；建议默认 384，object 需要读标签时再用 512+zoom，并确保服务端资源充足 |
| 抓取总是 MISSED | 检查 WRIST 像素是否对准物体中心、`height_cm` 是否合适（见标定表）；看 `turnXX_wrist.png` |
| 放置差 3~5cm 导致失败 | LIBERO 放置成功要求物心距离 <0.03m；检查是否应使用 wrist place、是否碗沿偏移被正确补偿 |
| `pixel not on table plane` | click 到地平线以上或无效区域；重新点击桌面物体 |
| OpenCV 窗口无法弹出 | 使用 `--no-window` 无窗口模式；或检查 Python 环境是否带 cv2 + 桌面会话 |
| 桌面/地面高度不对（拿不到物体/撞桌面） | 检查 `table_z` 自动检测；living room/floor/tabletop/kitchen/study 高度不同 |

---

## 11. 后续优化方向

1. **非抓取交互技能**：侧向抓抽屉把手并拉开/推回、旋转炉灶旋钮、开关微波炉门 —— 可解锁 `goal` 0/3/7、`spatial` 4、`libero_10` 2/3/9 等。
2. **抓取避障**：针对目标旁边有障碍物（如红酒瓶旁的黑碗）增加抓取点偏移/近障碍检测或先移开障碍。
3. **多阶段任务编排**：复用 `place_same`、`turn_knob` 与目标区域提示，加入更稳的第二目标定位与状态检查。
4. **统一高分辨率视觉**：为 `libero_object`/`libero_10` 稳定启用 512+ZOOM，同时控制服务端显存/内存压力（可尝试 384+zoom 或局部裁剪）。
5. **多 init state 评测**：按 LIBERO 标准对每个任务跑多个 init_state，统计真实成功率而非单次 init0。

---

*Last updated: 2026-12-27*


---

## 12. 训练数据准备（供 open_solved_jepa 蒸馏训练）

### 数据来源
- 轨迹来自本仓库 VLM agent（`qwen4-35b-a3b`）在 LIBERO 40 任务 × 50 init states 完整评测（`runs_standard_40x50`）中**成功完成**的 episode；
- 通过**确定性回放**（`replay_trajectories.py`，不依赖 VLM/API）记录每一步真实的 7D OSC_POSE 动作；
- 再在 **128×128** 环境离线重放渲染（`render_libero_hdf5.py`），导出 open_solved_jepa 可直接加载的 LIBERO HDF5 演示格式。

### 采集流程
```bash
# 1) 成功 episode -> 回放记录每步动作
python replay_trajectories.py --src-dir runs_standard_40x50 --out-dir runs_corpus_actions

# 2) 动作轨迹 -> 128×128 HDF5 演示数据
python render_libero_hdf5.py --src-dir runs_corpus_actions     --out-dir /path/to/open_solved_jepa/data/libero

# 3) GPU 训练（open_solved_jepa 仓库内）
python src/train.py --modes platonic_intact --train-demos 20 --val-demos 4     --steps 2000 --batch-size 128
python src/collect_side_head_data.py --tasks all --n-init 8 --max-steps 140 --device cuda
python src/train_object_side_head.py --data-dir runs/side_head_data --output runs/side_head.pt     --device cuda --epochs 40 --batch-size 64 --lr 3e-4 --val-episodes 2 --num-slots 12
```

### HDF5 格式（与 `open_solved_jepa/src/dataset.py` 兼容）
每个任务一个 `data/libero/<suite>/<task_name>_demo.hdf5`：
- `data/demo_k/obs/agentview_rgb`、`eye_in_hand_rgb`（128×128 uint8）
- `obs/ee_pos`、`obs/gripper_states`、`obs/joint_states`（12-D proprio 拆成官方三组）
- `actions`（[L,7] OSC_POSE delta）、`states`（初始 MuJoCo state，`states[0]` 供闭环节评测初始化）
- `data.attrs.problem_info.language_instruction`

### 统计（2027-01）
- 40 个 HDF5 文件、**1173 条成功演示轨迹**
- 27 个任务达到 ≥24 条（20 train + 4 val）；13 个任务不足（如 `libero_10` 4 仅 1 条），详见 `data/libero/corpus_summary.json`
- 旁路 side-head 数据：40 tasks × 8 init × 140 步 = **41,980 帧**（`runs/side_head_data/`，2.0GB）
- 主干 `platonic_intact` 重训后：`val_tangent_cos=0.774`、`val_cka=0.775`、`action_mae=0.038`；side-head：`pos_MAE=0.49cm`、`vel_active_cos=0.858`、`presence_acc=0.953`

### ModelScope 数据集
https://modelscope.cn/datasets/CandyMa/agent2jepa-Qwen4-35B-A3B

数据集内包含 `README.md`（数据来源与 GitHub 链接说明）、`libero_hdf5/`（40 个 HDF5 + `corpus_summary.json`）、`replay_actions/`（可复现回放的逐步动作）。注意：数据为**自动蒸馏**轨迹，非官方人类演示，与官方 20-shot 评测口径不同。

---

*Last updated: 2027-01-01*
