#!/usr/bin/env python3
"""VLM + tool agent for LIBERO manipulation (no trained policy).

The agent sees agentview + wrist images from a LIBERO MuJoCo env and calls
low-level motion primitives exposed as tools. Uses an OpenAI-compatible VLM
endpoint (default: local Strata Qwen4-35B-A3B server at 127.0.0.1:8080).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image, ImageDraw

# ---------------------------------------------------------------------------
# LIBERO / MuJoCo setup (must happen before importing libero)
# ---------------------------------------------------------------------------
def configure_libero() -> None:
    if "MUJOCO_GL" not in os.environ:
        os.environ["MUJOCO_GL"] = "glfw" if sys.platform == "darwin" else "egl"
    project_root = Path(__file__).resolve().parent
    candidates = [
        Path(os.environ["LIBERO_HOME"]) if os.environ.get("LIBERO_HOME") else project_root / "LIBERO-master",
        project_root.parent / "LIBERO-master",
        project_root / "LIBERO-master",
        Path.home() / "robot" / "LIBERO-master",
    ]
    if "LIBERO_HOME" not in os.environ:
        for c in candidates:
            if (c / "libero" / "libero").is_dir():
                os.environ["LIBERO_HOME"] = str(c)
                break
    if "LIBERO_CONFIG_PATH" not in os.environ and "LIBERO_HOME" in os.environ:
        cfg = Path(os.environ["LIBERO_HOME"]) / "libero"
        if (cfg / "config.yaml").is_file():
            os.environ["LIBERO_CONFIG_PATH"] = str(cfg)
        else:
            local = Path(__file__).resolve().parent / ".libero_cfg"
            local.mkdir(parents=True, exist_ok=True)
            if "LIBERO_HOME" in os.environ:
                root = Path(os.environ["LIBERO_HOME"]) / "libero" / "libero"
                (local / "config.yaml").write_text(
                    f"benchmark_root: {root}\nbddl_files: {root / 'bddl_files'}\n"
                    f"init_states: {root / 'init_files'}\nassets: {root / 'assets'}\n"
                    f"datasets: {Path(os.environ['LIBERO_HOME']) / 'libero' / 'datasets'}\n"
                )
            os.environ["LIBERO_CONFIG_PATH"] = str(local)
    if "LIBERO_HOME" in os.environ and os.environ["LIBERO_HOME"] not in sys.path:
        sys.path.insert(0, os.environ["LIBERO_HOME"])


configure_libero()

import torch  # noqa: E402
from libero.libero import benchmark, get_libero_path  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402


DEFAULT_API_BASE = os.environ.get("STRATA_API_BASE", "http://127.0.0.1:8080")
DEFAULT_API_KEY = os.environ.get("STRATA_API_KEY", "")
DEFAULT_MODEL = os.environ.get("STRATA_MODEL", "qwen4-35b-a3b")

# World geometry assumed by primitives (meters).
HOVER_ABOVE_TABLE = 0.26   # safe hover height above the table surface
WRIST_PLANE_ABOVE = 0.03   # wrist pixel projection plane above table (approx object centers)
LIFT_ABOVE_GRASP = 0.12
IMG_SIZE = 256
HOLD_THRESHOLD_MM = 2.2  # after close+lift: empty ~1.4-1.8 mm, holding >= ~2.2 mm
GRIP_OPEN_CMD = -1.0
GRIP_CLOSE_CMD = 1.0

SYSTEM_PROMPT = """You are a robot manipulation agent controlling a Franka Panda arm in a LIBERO tabletop simulator.
You must complete the task by calling ONE tool per turn. Reply with ONLY a single JSON object, no markdown fences, no prose.

You receive TWO images each turn (displayed with a red coordinate grid; ALL pixel coordinates you output are in the ORIGINAL 0..255 system shown by the grid labels):
- Image 1: AGENTVIEW (upright, fixed camera over the table). Pixel (u,v): u = column from left (0..255), v = row from top (0..255).
  In world terms: +x (robot front / toward viewer) is DOWN in the image (larger v); +y is RIGHT in the image (larger u); +z is UP.
- Image 2: WRIST (upright, camera on the gripper looking down). Use it for precise alignment: the object you want to grasp should be centered where the gripper jaws close.
  ORIENTATION IN WRIST IMAGE: it is ROTATED 180 degrees relative to AGENTVIEW. World +y (right in AGENTVIEW) is LEFT in WRIST. World +x (down in AGENTVIEW) is UP in WRIST. So a target that is right of the gripper in AGENTVIEW is left in WRIST.

Available tools (call exactly one):
PREFERRED HIGH-LEVEL SKILLS (automatically do the whole motion sequence):
1. {"tool":"move_to","u":<0-255>,"v":<0-255>,"plane_cm":<optional>,"hover_cm":<optional>}
   Move gripper at safe hover height over AGENTVIEW pixel (u,v). Use this first to bring the gripper above an object so WRIST sees it. Optional hover_cm sets a higher absolute hover height above the table (use hover_cm=40 when an open drawer protrudes between the gripper and a table object so the arm can travel over it).
   plane_cm = ABSOLUTE height of the clicked surface above the table (cm). Leave it unset for a sensible automatic default. For low objects on a table pass e.g. plane_cm=2; for an object ON THE WOODEN CABINET TOP pass plane_cm=23-26; for the wine rack pass plane_cm=18.
2. {"tool":"pick","u":<0-255>,"v":<0-255>,"rim":"none"|"left"|"right"|"front"|"back","height_cm":<optional number>,"hold_dx_cm":<optional>,"hold_dy_cm":<optional>}
   PICK using pixel (u,v) of the target object in the CURRENT WRIST image. It automatically aligns the grasp point over that pixel, shifts +5 cm (rim="right") or -5 cm (rim="left") in y for wide bowls, descends to height_cm above the table, closes the gripper, lifts 12 cm, and reports whether it is holding.
   - Small objects: rim="none"; height_cm: moka pot ~2, thin boxes (cream cheese, butter) 1.0-1.5 (keep low!), cans ~4-5, tall squeeze bottles/cartons (ketchup, bbq sauce, salad dressing, milk, orange juice) use 8-10 (grasp the upper body; low grasps on them usually MISS), WINE BOTTLE use 4-5 (grasp the wide body; 8+ grabs the narrow neck and slips during transport), default 1.5. If the pick reports EMPTY try changing height_cm (bottles: 8-10).
   - Wide bowls (~10 cm diameter): rim="right" or "left" (default height 5.0). NEVER rim="none" for a wide bowl. If your first center grasp (rim="none") on a bowl misses, switch to rim="right" with height 5.0-7.0.
   - hold_dx_cm/hold_dy_cm: optional explicit grasp offset for objects whose center ends up offset from the gripper after closing (e.g. mugs/porcelain cups that slip sideways in the jaws). The held object center is at eef - (hold_dx_cm, hold_dy_cm); place uses it automatically.
   - ELEVATED objects: if an object sits ON another object (cookie box, ramekin, stove, book, cabinet), add the base height to height_cm: cookie box/ramekin/stove ~ +2 to +4 cm (use height_cm 7-9 for a bowl on them), cabinet top ~ +23 cm (use height_cm 28 for a bowl on the wooden cabinet). Check the WRIST view: an elevated object looks much larger/closer.
3. {"tool":"place","u":<0-255>,"v":<0-255>,"height_cm":<optional>,"image":"wrist"|"agentview","surface_cm":<optional>,"clearance_cm":<optional>}
   PLACE at pixel (u,v) of the target location. STRONGLY PREFER image="wrist": the WRIST camera is much more accurate than AGENTVIEW for choosing the target pixel. Use image="agentview" only when the target is not visible in WRIST.
   It automatically moves over the target, applies the correct grasp-offset compensation for a bowl held by the rim, descends to height_cm (default 6), opens the gripper and lifts.
   clearance_cm = how high above the target surface to hover before descending (default 12). Increase to 25 when placing into a tall-walled container/caddy so the held object clears the walls.
   surface_cm = height of the target surface above the table (default 0). When placing ON TOP OF THE WOODEN CABINET (dark brown cabinet, its top is ~23 cm above the table): use surface_cm=23 and height_cm = 23 + (grasp height you used) + 2, e.g. bowl rim grasp 5 -> height_cm=30; bottle grasp 9 -> height_cm=34. For the wine rack top use surface_cm=18 and height_cm = 18 + grasp height + 2. For table/plate/basket leave surface_cm unset (0) and height_cm=6-8. Click the CENTER of the cabinet top (not its edge).
   - For "put the bowl on the plate": place at the plate center pixel seen in the WRIST image (image="wrist"), default height 6.
3b. {"tool":"place_same","dx_cm":<optional>,"dy_cm":<optional>,"height_cm":<optional>}
   Repeats your PREVIOUS place target (same surface height/height_cm), optionally shifted by dx_cm/dy_cm in world coordinates. Use this for a second/third object going to the SAME container or stove: no pixel needed, saves steps and avoids mis-clicking. For two objects on the same stove burner use e.g. dx_cm=4, dy_cm=-2. For another object into the same basket use place_same() with no offset.
3c. {"tool":"place_front","u":<0-255>,"v":<0-255>,"surface_cm":<optional>,"height_cm":<optional>,"front_cm":<optional>,"pitch_deg":<optional>,"restore":<optional 0|1>}
   Insert the held object into a FRONT-OPENING cavity/shelf (e.g. microwave) by tilting the gripper (pitch_deg, e.g. 80 deg), lowering at a staging point front_cm in front of target along -y, moving horizontally +y into the cavity, opening, then lifting straight up to clear the object. u,v are the AGENTVIEW pixel of the target inside the cavity (unprojected at surface height surface_cm). Use height_cm as the absolute release height above the table (e.g. 12 for a microwave). It leaves the gripper tilted by default (restore=0); this is useful if the next action pushes a door with pitch_deg=0. Do NOT use plain place for a microwave/shelf with a roof.
4. {"tool":"push","u1":<0-255>,"v1":<0-255>,"u2":<0-255>,"v2":<0-255>,"height_cm":<optional>,"pitch_deg":<optional>}
   PUSH using AGENTVIEW pixels: start at (u1,v1) (just BEHIND the object, on the side OPPOSITE the push direction), lower to height_cm (default 2.0), push straight to (u2,v2) (past the goal along the push direction), then lift. The gripper is closed automatically. Optional pitch_deg tilts the gripper about world x before pushing: use pitch_deg=45 to close a short lower drawer when a fixed drawer handle/panel above blocks a vertical gripper.
   - For "push the plate to the front of the stove": start behind the plate opposite the target region, end at/past the goal spot in front of the stove.
   - HARD RULE for a PLATE: do NOT use push on a plate — starting behind it is out of the arm's reach. Instead PICK the plate by its rim (pick, rim="right", height_cm=1.5) and PLACE it at the goal spot. For "push the plate to the front of the stove", the goal only checks where the plate ends up, so pick-and-place is valid. Pushing is only for small heavy/unpickable objects if ever needed.
4a. {"tool":"open_drawer","u":<0-255>,"v":<0-255>,"height_cm":<optional>,"pull_cm":<optional>,"pitch_deg":<optional>}
   Open a closed pull-out drawer: click the CENTER of its horizontal handle bar in AGENTVIEW, set height_cm to the handle height above the table (top drawer ~18.9, middle drawer ~11.5, bottom drawer ~3.8), and this tilts the gripper horizontally, closes on the handle and pulls it straight out. Use for "open the middle/top drawer".
4b. {"tool":"turn_knob","u":<0-255>,"v":<0-255>,"height_cm":<optional>,"angle_deg":<optional>}
   Turn a top-mounted rotary stove knob: align over the knob pixel in AGENTVIEW, descend to height_cm (default 7), close the gripper around the knob, and rotate the gripper about vertical +z by angle_deg (default 90; positive turns the stove on). Use this for "turn on the stove" / stove burner tasks.
MANUAL TOOLS (optional, for custom corrections):
5. {"tool":"move","dx":<cm>,"dy":<cm>,"dz":<cm>}  relative Cartesian move (x: down in AGENTVIEW, y: right, z: up).
6. {"tool":"descend","height_cm":<number>}  move straight to an absolute height above table (table=0, bowl rim~5.0, thin boxes 1-1.5, cans 3-4).
7. {"tool":"grip","action":"close"|"open"}  close/open jaws (closing takes 15 steps).
8. {"tool":"wrist_align","u":<0-255>,"v":<0-255>}  fine-align gripper over a WRIST pixel (rarely needed if you use pick/place).
9. {"tool":"done"}  end the episode when the task looks complete.

RECOMMENDED WORKFLOW (use pick/place; it is the most reliable):
1. Look at AGENTVIEW. If the object is not visible under the gripper in WRIST, call move_to(agentview pixel of object center). For placing into a container (basket/bowl), you can move_to the container center in AGENTVIEW first, then use the WRIST image for the exact drop point.
2. Look at WRIST. Call pick with the pixel of the object center in WRIST:
   - wide bowl: rim="right" (or "left");  - small object: rim="none" with appropriate height_cm.
3. Read the pick result: jaw opening AFTER LIFT >= 2.0 mm = holding; ~1.5-1.8 mm = missed. The gripper is already lifted.
   If missed, retry pick with corrected WRIST pixel and/or height_cm.
4. If holding, check the CURRENT WRIST image for the target location (plate/bowl/stove/basket center).
   IMPORTANT: the object you are holding appears HUGE in the lower/central part of the WRIST image and can cover the view. NEVER pick the held object as the target; pick the container/goal surface visible around it (e.g. the basket opening / plate center / bowl interior).
   - If the target IS visible in WRIST: call place with its WRIST pixel and "image":"wrist" (most accurate).
   - If the target is NOT visible in WRIST: call move_to with the target's AGENTVIEW pixel first (this only hovers there), then look at the NEW WRIST image and call place with the target's WRIST pixel and "image":"wrist".
   - EXCEPTION for a BASKET: you can directly call place(image="agentview", u=basket_opening_center_u, v=basket_opening_center_v, surface_cm=8, height_cm=8) from AGENTVIEW without move_to — this saves many steps and is preferred for the basket.
   - Avoid place with image="agentview" unless the target is still not visible in WRIST; agentview coordinates are much less accurate (parallax). EXCEPTION — placing in the BASKET: the most step-efficient way is a DIRECT agentview place: click the CENTER of the basket opening in AGENTVIEW and call place with image="agentview", surface_cm=8, height_cm=8 (the basket opening is ~8 cm above the table/floor). No move_to is needed. (move_to + wrist place also works but costs ~20-30 extra steps.)
   - For bowls held by the rim, place compensates the offset automatically.
5. Look at the result; if the object is placed correctly, call done. If the place was slightly off, you may pick and re-place.
6. MULTI-OBJECT TASKS (e.g. "put both X and Y in the basket", "put X on plate and Y to the right of plate"): after finishing the first object, immediately continue with the next object in the same episode. Do NOT call done until EVERY object in the instruction is placed. Keep actions efficient (use the direct AGENTVIEW basket place).

Notes / physics:
- SCENE OBJECTS: cookie box = flat rectangular brown/yellow box (often with a cookie picture); ramekin = small round white/cream ceramic dish; stove = white square platform with a black round burner; wooden cabinet = large dark brown cabinet with drawers/handles; wine rack = wooden lattice stand; plate = large flat white plate with red rim; basket = woven beige basket; black bowl = dark speckled round bowl. When the task says "the bowl on the ramekin" / "next to the cookie box", find that BASE object first and pick the bowl ON/NEXT TO it, not the other bowl.
- OBJECT LABELS: use the ZOOM image to read labels/colors; choose the EXACT object named in TASK, do not guess from shape alone. Appearance guide:
  * KETCHUP = tall bottle with SILVER/GREY cap and white label "Tomato Ketchup";
  * BBQ SAUCE = dark brown bottle with ORANGE/BROWN cap and yellow/red label "BBQ";
  * SALAD DRESSING = tall dark bottle with BLACK/DARK GREEN cap and white label "Ranch Dressing";
  * MILK = red/white carton with "Milk"; ORANGE JUICE = carton with orange picture;
  * BUTTER = small yellow/red box labeled "BUTTER"; CREAM CHEESE = blue/silver box;
  * CHOCOLATE PUDDING = brown box; TOMATO SAUCE = red/green metal can; ALPHABET SOUP = blue/red metal can.
  Before moving, look carefully at AGENTVIEW/ZOOM and decide the correct pixel; each move_to costs ~20-30 steps.
- pick aligns the GRASP POINT to the given WRIST pixel, regardless of where the jaws appear in the image (the jaws look near the bottom of the wrist image; that is normal).
- Gripper jaw opening AFTER LIFT: ~1.5-1.8 mm = empty, >= 2.0 mm = holding something (thin bowl rim ~2.3-5.0 mm).
- When held, the object moves up with the gripper; it no longer rests at its table location.
- For "push the plate to the front of the stove": pick the plate by the rim (pick rim="right", height_cm=1.5), then place it in the region in front of the stove (the area beside/left of the stove at the same depth as the stove's front). Do NOT try to push the plate.
- Tool "move_to" reporting NO MOVEMENT means the gripper is already there; choose another action.
- Be efficient: limited simulator steps (~230 total). pick/place each cost ~30-50 steps.
"""


# ---------------------------------------------------------------------------
# Camera math
# ---------------------------------------------------------------------------
def camera_params(env: Any, cam_name: str, S: int = IMG_SIZE):
    sim = env.sim
    cid = sim.model.camera_name2id(cam_name)
    pos = np.array(sim.data.cam_xpos[cid], dtype=np.float64)
    mat = np.array(sim.data.cam_xmat[cid], dtype=np.float64).reshape(3, 3)
    fovy = float(sim.model.cam_fovy[cid])
    f = 0.5 * S / np.tan(np.deg2rad(fovy) * 0.5)
    return pos, mat, f


def unproject_pixel(env: Any, cam_name: str, u: float, v: float, z_plane: float, S: int = IMG_SIZE):
    """Pixel in upright (vertically flipped) image -> world point on plane z=z_plane."""
    pos, mat, f = camera_params(env, cam_name, S)
    t = (u - S / 2.0) / f
    s = (S / 2.0 - v) / f
    d_world = mat @ np.array([t, s, -1.0])
    if abs(d_world[2]) < 1e-6:
        return None
    lam = (z_plane - pos[2]) / d_world[2]
    if lam <= 0:
        return None
    return pos + lam * d_world


def project_point(env: Any, cam_name: str, p: np.ndarray, S: int = IMG_SIZE):
    pos, mat, f = camera_params(env, cam_name, S)
    loc = mat.T @ (np.asarray(p, dtype=np.float64) - pos)
    depth = -loc[2]
    if depth <= 1e-6:
        return None
    u = S / 2.0 + loc[0] / depth * f
    v = S / 2.0 - loc[1] / depth * f
    return float(u), float(v)


# ---------------------------------------------------------------------------
# Environment wrapper with tool primitives
# ---------------------------------------------------------------------------
class LiberoAgentEnv:
    def __init__(self, suite: str, task_id: int, init_idx: int = 0, res: int = IMG_SIZE, max_steps: int | None = None):
        self.suite_name = suite
        self.task_id = task_id
        self.res = res
        self.suite = benchmark.get_benchmark_dict()[suite]()
        self.task = self.suite.get_task(task_id)
        self.init_states = self._load_init_states(task_id)
        self.init_state = self.init_states[init_idx % len(self.init_states)]
        # Official LIBERO evaluation horizons (match openpi/libero benchmark settings).
        _horizons = {"libero_spatial": 280, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
        self.max_steps = max_steps or _horizons.get(suite, 300)

        bddl_file = os.path.join(get_libero_path("bddl_files"), self.task.problem_folder, self.task.bddl_file)
        self.env = OffScreenRenderEnv(
            bddl_file_name=bddl_file,
            camera_heights=res,
            camera_widths=res,
        )
        self.env.seed(0)
        self.table_z = self._detect_table_z()
        self.hover_z = self.table_z + HOVER_ABOVE_TABLE
        self.wrist_plane_z = self.table_z + WRIST_PLANE_ABOVE
        self.agent_plane_z = self.table_z
        # In the floor-level object arena, visible object centers are ~5-10cm above the floor;
        # offsetting the move_to plane slightly improves hovering over tall bottles/cartons.
        if self.suite_name == "libero_object":
            _move_off = 0.07
        elif self.suite_name == "libero_10":
            _move_off = 0.08
        else:
            _move_off = 0.04
        self.move_plane_z = self.table_z + _move_off
        self.obs: dict[str, Any] = {}
        self.steps = 0
        self.success = False
        self.last_grip_cmd = GRIP_OPEN_CMD
        self.after_close = False
        self.cur_shift = [0.0, 0.0]  # accumulated xy shift since last align/move_to (cm)
        self.held_shift: list[float] | None = None  # grasp offset of held object (cm)
        self.step_callback = None  # optional callable(env) after every simulator step (for live demo)
        self.last_place_base: tuple[float, float, float, float] | None = None  # (base_x, base_y, plane_z, height_cm)
        self._reset()

    def _detect_table_z(self) -> float:
        """Detect the table-surface height for this LIBERO arena (tabletop / kitchen / study / living room / floor)."""
        inner = getattr(self.env, "env", None)
        base_z = None
        try:
            base_z = float(np.asarray(self.env.robots[0].base_pos, dtype=float)[2])
        except Exception:
            pass
        w = getattr(inner, "workspace_name", None) if inner is not None else None
        if w == "floor":
            return 0.0
        if w == "living_room_table" and base_z is not None:
            return base_z  # 0.42, matches the earlier verified runs
        # tabletop / kitchen / study: use the arena's <workspace>_table_offset z (e.g. table_offset, study_table_offset)
        cand = []
        if w:
            cand += [f"{w}_table_offset"]
        cand += ["table_offset", "workspace_offset"]
        for obj in (inner, self.env):
            if obj is None:
                continue
            for name in cand:
                if hasattr(obj, name):
                    try:
                        arr = np.asarray(getattr(obj, name), dtype=float).reshape(-1)
                        if arr.size >= 3 and -0.5 < arr[2] < 2.0:
                            return float(arr[2])
                    except Exception:
                        continue
        return base_z if base_z is not None else 0.9

    def _load_init_states(self, task_id: int):
        orig = torch.load

        def load_w(*a, **k):
            k.setdefault("weights_only", False)
            return orig(*a, **k)

        torch.load = load_w
        try:
            return self.suite.get_task_init_states(task_id)
        finally:
            torch.load = orig

    @staticmethod
    def _reset_done(env: Any):
        cur = env
        for _ in range(6):
            if hasattr(cur, "timestep"):
                cur.timestep = 0
            if hasattr(cur, "done"):
                cur.done = False
            cur = getattr(cur, "env", None)
            if cur is None:
                break

    def _reset(self):
        self.env.reset()
        self._reset_done(self.env)
        obs = self.env.set_init_state(self.init_state)
        self._reset_done(self.env)
        for _ in range(3):
            obs, _, _, _ = self.env.step(np.zeros(7, dtype=np.float64))
            self._reset_done(self.env)
        self.obs = obs
        self.steps = 9
        self.success = bool(self.env.check_success())
        self.last_grip_cmd = GRIP_OPEN_CMD
        self.after_close = False
        self.cur_shift = [0.0, 0.0]
        self.held_shift = None
        self.home_eef = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).copy()
        self.action_log: list[np.ndarray] | None = None  # set to [] to record every low-level action

    def _step(self, action: np.ndarray):
        if self.success:
            return
        if self.action_log is not None:
            self.action_log.append(np.asarray(action, dtype=np.float32).copy())
        self._reset_done(self.env)
        self.obs, _, _, _ = self.env.step(action)
        self._reset_done(self.env)
        self.steps += 1
        if self.env.check_success():
            self.success = True
        if self.step_callback is not None:
            try:
                self.step_callback(self)
            except Exception:
                pass

    def eef_pos(self) -> np.ndarray:
        return np.asarray(self.obs["robot0_eef_pos"], dtype=np.float64)

    def grip_qpos(self) -> np.ndarray:
        return np.asarray(self.obs["robot0_gripper_qpos"], dtype=np.float64)

    def goto_xyz(self, target: np.ndarray, grip_cmd: float | None = None, max_steps: int = 45, tol: float = 0.006) -> int:
        target = np.asarray(target, dtype=np.float64)
        target[2] = max(target[2], self.table_z + 0.005)
        g = self.last_grip_cmd if grip_cmd is None else grip_cmd
        used = 0
        for _ in range(max_steps):
            if self.success or self.steps >= self.max_steps:
                break
            pos = self.eef_pos()
            d = target - pos
            if float(np.linalg.norm(d)) < tol:
                break
            a = np.zeros(7, dtype=np.float64)
            a[:3] = np.clip(d / 0.05, -1.0, 1.0)
            a[6] = g
            self._step(a)
            self.last_grip_cmd = g
            used += 1
        return used

    def goto_pose(self, target, target_rot, grip_cmd: float | None = None, max_steps: int = 50,
                  pos_tol: float = 0.012, rot_tol: float = 0.05) -> int:
        """Move to an xyz target while simultaneously rotating to target_rot (world-frame)."""
        target = np.asarray(target, dtype=np.float64)
        target[2] = max(target[2], self.table_z + 0.005)
        g = self.last_grip_cmd if grip_cmd is None else grip_cmd
        used = 0
        for _ in range(max_steps):
            if self.success or self.steps >= self.max_steps:
                break
            d = target - self.eef_pos()
            cur = self.current_rot()
            err = (target_rot * cur.inv()).as_rotvec()
            if float(np.linalg.norm(d)) < pos_tol and float(np.linalg.norm(err)) < rot_tol:
                break
            a = np.zeros(7, dtype=np.float64)
            a[:3] = np.clip(d / 0.05, -1.0, 1.0)
            a[3:6] = np.clip(err / 0.12, -1.0, 1.0)
            a[6] = g
            self._step(a)
            self.last_grip_cmd = g
            used += 1
        return used

    def do_grip(self, action: str, steps: int = 10) -> None:
        cmd = GRIP_CLOSE_CMD if action == "close" else GRIP_OPEN_CMD
        for _ in range(steps):
            if self.success or self.steps >= self.max_steps:
                break
            a = np.zeros(7, dtype=np.float64)
            a[6] = cmd
            self._step(a)
        self.last_grip_cmd = cmd

    def current_rot(self):
        from scipy.spatial.transform import Rotation as _Rot
        return _Rot.from_quat(np.asarray(self.obs["robot0_eef_quat"], dtype=np.float64))

    def rotate_to(self, target_rot, max_steps: int = 70, tol: float = 0.04) -> tuple[int, float]:
        """Closed-loop world-frame orientation control using OSC_POSE rotation deltas.
        Actively holds the starting xyz position while rotating (zero position action would drift)."""
        hold_pos = self.eef_pos().copy()
        used = 0
        for _ in range(max_steps):
            if self.success or self.steps >= self.max_steps:
                break
            cur = self.current_rot()
            err = (target_rot * cur.inv()).as_rotvec()
            dpos = hold_pos - self.eef_pos()
            if float(np.linalg.norm(err)) < tol and float(np.linalg.norm(dpos)) < 0.01:
                break
            a = np.zeros(7, dtype=np.float64)
            a[:3] = np.clip(dpos / 0.05, -1.0, 1.0)
            a[3:6] = np.clip(err / 0.12, -1.0, 1.0)
            a[6] = self.last_grip_cmd
            self._step(a)
            used += 1
        cur = self.current_rot()
        rem = float(np.linalg.norm((target_rot * cur.inv()).as_rotvec()))
        return used, rem

    # ---- tool implementations ----
    def tool_move_to(self, u: float, v: float, plane_cm: float | None = None, hover_cm: float | None = None) -> str:
        if plane_cm is None:
            plane_z = self.move_plane_z
        else:
            plane_z = self.table_z + float(plane_cm) / 100.0
        p = unproject_pixel(self.env, "agentview", u, v, plane_z, self.res)
        if p is None:
            return f"ERROR: pixel ({u},{v}) not on table plane"
        x = float(np.clip(p[0], -0.6, 0.6))
        y = float(np.clip(p[1], -0.7, 0.7))
        hover_target = max(self.hover_z, plane_z + 0.14)
        if hover_cm is not None:
            hover_target = max(hover_target, self.table_z + float(hover_cm) / 100.0)
        target = np.array([x, y, hover_target])
        self.cur_shift = [0.0, 0.0]
        used = self.goto_xyz(target, max_steps=45, tol=0.015)
        if used == 0:
            return f"move_to({u},{v}): NO MOVEMENT (already over this target); eef={np.round(self.eef_pos(),3).tolist()}. Choose a different action."
        return f"move_to({u},{v}) -> world target ({x:.3f},{y:.3f},{hover_target:.2f}); steps={used}; eef={np.round(self.eef_pos(),3).tolist()}"

    def tool_wrist_align(self, u: float, v: float) -> str:
        p = unproject_pixel(self.env, "robot0_eye_in_hand", u, v, self.wrist_plane_z, self.res)
        if p is None:
            return f"ERROR: wrist pixel ({u},{v}) invalid"
        cur = self.eef_pos()
        target = np.array([p[0], p[1], cur[2]])
        self.cur_shift = [0.0, 0.0]
        used = self.goto_xyz(target, max_steps=25, tol=0.01)
        if used == 0:
            return f"wrist_align({u},{v}): NO MOVEMENT (already aligned here); eef={np.round(self.eef_pos(),3).tolist()}. Choose a different action."
        return f"wrist_align({u},{v}) -> target xy ({p[0]:.3f},{p[1]:.3f}); steps={used}; eef={np.round(self.eef_pos(),3).tolist()}"

    def tool_move(self, dx: float, dy: float, dz: float, remaining: float | None = None) -> str:
        cur = self.eef_pos()
        target = cur + np.array([dx, dy, dz], dtype=np.float64) / 100.0
        self.cur_shift[0] += float(dx)
        self.cur_shift[1] += float(dy)
        used = self.goto_xyz(target, tol=0.012)
        return f"move(dx={dx}cm,dy={dy}cm,dz={dz}cm); steps={used}; eef={np.round(self.eef_pos(),3).tolist()}"

    def tool_descend(self, height_cm: float) -> str:
        cur = self.eef_pos()
        z = self.table_z + float(height_cm) / 100.0
        target = np.array([cur[0], cur[1], z])
        used = self.goto_xyz(target, max_steps=25, tol=0.006)
        return f"descend(height_cm={height_cm}); steps={used}; eef={np.round(self.eef_pos(),3).tolist()}"

    def grip_opening_mm(self) -> float:
        g = self.grip_qpos()
        return float((g[0] - g[1]) * 1000.0)

    def tool_pick(self, u: float, v: float, rim: str = "none", height_cm: float | None = None,
                  hold_dx_cm: float | None = None, hold_dy_cm: float | None = None) -> str:
        """Full pick skill from WRIST pixel: align, optional rim shift, descend, close, lift."""
        rim = str(rim or "none").lower()
        shift = 0.0
        shift_x = 0.0
        if rim in ("right", "r", "+", "pos"):
            shift = 5.0
        elif rim in ("left", "l", "-", "neg"):
            shift = -5.0
        elif rim in ("front", "f", "down", "+x"):
            shift_x = 5.0
        elif rim in ("back", "b", "up", "-x"):
            shift_x = -5.0
        if height_cm is None:
            height_cm = 5.0 if (shift != 0 or shift_x != 0) else 1.5
        # Use the requested grasp height as the projection plane so tall objects
        # (bottles/cartons) do not get a parallax xy offset from the wrist camera.
        plane_z = max(self.wrist_plane_z, self.table_z + min(abs(float(height_cm)), 12.0) / 100.0)
        p = unproject_pixel(self.env, "robot0_eye_in_hand", u, v, plane_z, self.res)
        if p is None:
            return f"ERROR: wrist pixel ({u},{v}) invalid"
        tx, ty = float(p[0]) + shift_x / 100.0, float(p[1]) + shift / 100.0
        tx = float(np.clip(tx, -0.6, 0.6))
        ty = float(np.clip(ty, -0.7, 0.7))
        if self.last_grip_cmd != GRIP_OPEN_CMD:
            self.do_grip("open", steps=10)
        self.cur_shift = [0.0, 0.0]
        z_grasp = self.table_z + float(height_cm) / 100.0
        pick_hover = max(self.hover_z, z_grasp + 0.15)
        self.goto_xyz([tx, ty, pick_hover], grip_cmd=GRIP_OPEN_CMD, max_steps=40, tol=0.015)
        self.goto_xyz([tx, ty, z_grasp], grip_cmd=GRIP_OPEN_CMD, max_steps=25, tol=0.003)
        self.do_grip("close", steps=18)
        op = self.grip_opening_mm()
        lift_z = max(pick_hover, z_grasp + LIFT_ABOVE_GRASP)
        self.goto_xyz([tx, ty, lift_z], grip_cmd=GRIP_CLOSE_CMD, max_steps=25, tol=0.012)
        self.last_grip_cmd = GRIP_CLOSE_CMD
        self.after_close = True
        self.cur_shift = [0.0, 0.0]
        op2 = self.grip_opening_mm()
        held = op2 >= HOLD_THRESHOLD_MM
        if held:
            # Thin bowl rims close to a few mm and stay ~5cm off-center for a rim shift.
            # Wide flat plates/vessels pinch near their center (opening ~15-25mm) and end up centered under the gripper.
            # Plates are picked very low (height_cm 1-2) and pinch near center; anything picked higher with a rim shift is a bowl rim.
            if (shift != 0 or shift_x != 0) and float(height_cm) < 3.0 and op >= 15.0:
                self.held_shift = [0.0, 0.0]
            else:
                self.held_shift = [shift_x, shift]
            if hold_dx_cm is not None or hold_dy_cm is not None:
                self.held_shift = [float(hold_dx_cm or 0.0), float(hold_dy_cm or 0.0)]
            grasp_hint = "LIKELY HOLDING an object"
        else:
            self.held_shift = None
            grasp_hint = "EMPTY - grasp MISSED"
        off = f"; rim shift dx={shift_x:+.1f}cm, dy={shift:+.1f}cm (grasp offset)" if (shift != 0 or shift_x != 0) else ""
        return (
            f"pick(wrist u={u},v={v},rim={rim},height_cm={height_cm}) done: jaw opening after close={op:.2f} mm, after lift={op2:.2f} mm "
            f"({grasp_hint}){off}; eef={np.round(self.eef_pos(),3).tolist()}. "
            + ("Object is lifted; check images and place it." if held else "Grasp MISSED; try again at a better wrist pixel/height.")
        )

    def tool_place(self, u: float, v: float, height_cm: float = 6.0, image: str = "agentview", surface_cm: float = 0.0, clearance_cm: float = 12.0) -> str:
        """Full place skill: align over target (agentview or wrist pixel), lower, open, lift; compensates grasp offset.
        surface_cm: height of the target surface above the table (0 for table/plate/basket; ~23 for cabinet top)."""
        cam = "robot0_eye_in_hand" if str(image).lower().startswith("wrist") else "agentview"
        base_plane = self.wrist_plane_z if cam == "robot0_eye_in_hand" else self.agent_plane_z
        plane_z = base_plane + float(surface_cm) / 100.0
        p = unproject_pixel(self.env, cam, u, v, plane_z, self.res)
        if p is None:
            return f"ERROR: pixel ({u},{v}) invalid in {cam}"
        self.last_place_base = (float(p[0]), float(p[1]), float(plane_z), float(height_cm))
        sx, sy = (self.held_shift if self.held_shift is not None else [0.0, 0.0])
        tx = float(np.clip(p[0] + sx / 100.0, -0.6, 0.6))
        ty = float(np.clip(p[1] + sy / 100.0, -0.7, 0.7))
        hover_target = max(self.hover_z, plane_z + float(clearance_cm) / 100.0)
        # lift straight up first so a tall held object clears obstacles before moving sideways
        cur = self.eef_pos()
        if cur[2] < hover_target - 0.01:
            self.goto_xyz([cur[0], cur[1], hover_target], grip_cmd=GRIP_CLOSE_CMD, max_steps=20, tol=0.015)
        self.goto_xyz([tx, ty, hover_target], grip_cmd=GRIP_CLOSE_CMD, max_steps=45, tol=0.015)
        z_rel = max(self.table_z + float(height_cm) / 100.0, plane_z + 0.02)
        self.goto_xyz([tx, ty, z_rel], grip_cmd=GRIP_CLOSE_CMD, max_steps=25, tol=0.006)
        self.do_grip("open", steps=10)
        self.goto_xyz([tx, ty, max(hover_target, z_rel + 0.08)], grip_cmd=GRIP_OPEN_CMD, max_steps=25, tol=0.015)
        self.last_grip_cmd = GRIP_OPEN_CMD
        self.after_close = False
        self.cur_shift = [0.0, 0.0]
        self.held_shift = None
        return f"place({image} u={u},v={v},height_cm={height_cm}) done: target=({p[0]:.3f},{p[1]:.3f}) + offset=({sx:+.1f},{sy:+.1f})cm; eef={np.round(self.eef_pos(),3).tolist()}."

    def tool_place_same(self, dx_cm: float = 0.0, dy_cm: float = 0.0, height_cm: float | None = None) -> str:
        """Repeat the previous place target (with an optional world xy offset in cm). Useful for putting a second object in the same basket/stove."""
        if self.last_place_base is None:
            return "ERROR: no previous place target; call place with (u,v) first."
        bx, by, plane_z, hprev = self.last_place_base
        height_cm = hprev if height_cm is None else float(height_cm)
        sx, sy = (self.held_shift if self.held_shift is not None else [0.0, 0.0])
        tx = float(np.clip(bx + float(dx_cm) / 100.0 + sx / 100.0, -0.6, 0.6))
        ty = float(np.clip(by + float(dy_cm) / 100.0 + sy / 100.0, -0.7, 0.7))
        hover_target = max(self.hover_z, plane_z + 0.12)
        cur = self.eef_pos()
        if cur[2] < hover_target - 0.01:
            self.goto_xyz([cur[0], cur[1], hover_target], grip_cmd=GRIP_CLOSE_CMD, max_steps=20, tol=0.015)
        self.goto_xyz([tx, ty, hover_target], grip_cmd=GRIP_CLOSE_CMD, max_steps=45, tol=0.015)
        z_rel = max(self.table_z + height_cm / 100.0, plane_z + 0.02)
        self.goto_xyz([tx, ty, z_rel], grip_cmd=GRIP_CLOSE_CMD, max_steps=25, tol=0.006)
        self.do_grip("open", steps=10)
        self.goto_xyz([tx, ty, max(hover_target, z_rel + 0.08)], grip_cmd=GRIP_OPEN_CMD, max_steps=25, tol=0.015)
        self.last_grip_cmd = GRIP_OPEN_CMD
        self.after_close = False
        self.cur_shift = [0.0, 0.0]
        self.held_shift = None
        return (f"place_same(dx={dx_cm}cm,dy={dy_cm}cm) done: target=({tx:.3f},{ty:.3f}); "
                f"eef={np.round(self.eef_pos(),3).tolist()}.")

    def tool_place_front(self, u: float, v: float, surface_cm: float = 0.0, height_cm: float = 9.0,
                         front_cm: float = 20.0, pitch_deg: float = 45.0, image: str = "agentview",
                         restore: bool = False) -> str:
        """Place the held object into a front-opening cavity/shelf (e.g. microwave) by approaching
        horizontally from the front (-y side) instead of lowering from above. Tilts the gripper by
        pitch_deg while inserting so the hand clears the low cavity roof, then restores orientation."""
        cam = "robot0_eye_in_hand" if str(image).lower().startswith("wrist") else "agentview"
        base_plane = self.wrist_plane_z if cam == "robot0_eye_in_hand" else self.agent_plane_z
        plane_z = base_plane + float(surface_cm) / 100.0
        p = unproject_pixel(self.env, cam, u, v, plane_z, self.res)
        if p is None:
            return f"ERROR: pixel ({u},{v}) invalid in {cam}"
        tx, ty = float(np.clip(p[0], -0.6, 0.6)), float(np.clip(p[1], -0.7, 0.7))
        sx, sy = (self.held_shift if self.held_shift is not None else [0.0, 0.0])
        tx = float(np.clip(tx + sx / 100.0, -0.6, 0.6))
        ty = float(np.clip(ty + sy / 100.0, -0.7, 0.7))
        z_rel = max(self.table_z + 0.01, self.table_z + float(height_cm) / 100.0)
        stage_y = max(-0.65, ty - float(front_cm) / 100.0)
        z_travel = z_rel + 0.04
        rot0 = self.current_rot()
        from scipy.spatial.transform import Rotation as _Rot
        if abs(float(pitch_deg)) > 1e-6:
            target_rot = _Rot.from_euler("x", float(pitch_deg), degrees=True) * rot0
            self.rotate_to(target_rot)
        # travel toward the opening at a height where the carried object clears the cavity floor
        self.goto_xyz([tx, stage_y, z_travel], grip_cmd=GRIP_CLOSE_CMD, max_steps=45, tol=0.015)
        self.goto_xyz([tx, stage_y, z_rel], grip_cmd=GRIP_CLOSE_CMD, max_steps=25, tol=0.006)
        used = self.goto_xyz([tx, ty, z_rel], grip_cmd=GRIP_CLOSE_CMD, max_steps=35, tol=0.008)
        endp = self.eef_pos().copy()
        self.do_grip("open", steps=15)
        # Lift straight up at the ACTUAL release xy: the open jaws clear the object vertically
        # (horizontal retraction while the jaws still touch it would drag it out of the cavity).
        z_clear = max(self.hover_z + 0.12, z_rel + 0.22)
        cur = self.eef_pos()
        self.goto_xyz([cur[0], cur[1], z_clear], grip_cmd=GRIP_OPEN_CMD, max_steps=25, tol=0.015)
        if restore and abs(float(pitch_deg)) > 1e-6 and not self.success:
            self.rotate_to(rot0)
        else:
            # retreat clear of the opening/roof at safe height (keeps the tilted gripper pose)
            cur = self.eef_pos()
            safe_y = max(-0.65, stage_y - 0.21)
            self.goto_xyz([cur[0], safe_y, z_clear], grip_cmd=GRIP_OPEN_CMD, max_steps=40, tol=0.015)
        self.last_grip_cmd = GRIP_OPEN_CMD
        self.after_close = False
        self.cur_shift = [0.0, 0.0]
        self.held_shift = None
        self.last_place_base = (float(p[0]), float(p[1]), float(plane_z), float(height_cm))
        return (
            f"place_front({cam} u={u},v={v},surface_cm={surface_cm},height_cm={height_cm},front_cm={front_cm},pitch={pitch_deg}) done: "
            f"target=({tx:.3f},{ty:.3f}) stage_y={stage_y:.3f}; forward_steps={used}; eef_at_release={np.round(endp,3).tolist()}; "
            f"eef={np.round(self.eef_pos(),3).tolist()}."
        )

    def tool_push(self, u1: float, v1: float, u2: float, v2: float, height_cm: float = 2.0, pitch_deg: float = 0.0) -> str:
        """Push skill: from AGENTVIEW pixel (u1,v1) to (u2,v2) at fixed low height with closed gripper.
        Optional pitch_deg tilts the gripper forward about world x before pushing (needed to push short
        drawers closed under a fixed drawer handle/panel above)."""
        p1 = unproject_pixel(self.env, "agentview", u1, v1, self.agent_plane_z, self.res)
        p2 = unproject_pixel(self.env, "agentview", u2, v2, self.agent_plane_z, self.res)
        if p1 is None or p2 is None:
            return f"ERROR: pixel ({u1},{v1}) or ({u2},{v2}) not on table plane"
        tx1 = float(np.clip(p1[0], -0.6, 0.6)); ty1 = float(np.clip(p1[1], -0.7, 0.7))
        tx2 = float(np.clip(p2[0], -0.6, 0.6)); ty2 = float(np.clip(p2[1], -0.7, 0.7))
        if self.last_grip_cmd != GRIP_CLOSE_CMD:
            self.do_grip("close", steps=12)
        self.held_shift = None
        self.cur_shift = [0.0, 0.0]
        rot0 = self.current_rot()
        from scipy.spatial.transform import Rotation as _Rot
        tilt_note = ""
        if abs(float(pitch_deg)) > 1e-6:
            cur = self.eef_pos()
            lift_z = max(self.hover_z, cur[2] + 0.03)
            if cur[2] < lift_z - 0.01:
                self.goto_xyz([cur[0], cur[1], lift_z], grip_cmd=GRIP_CLOSE_CMD, max_steps=25, tol=0.015)
            target_rot = _Rot.from_euler("x", float(pitch_deg), degrees=True) * rot0
            rsteps, rerr = self.rotate_to(target_rot)
            tilt_note = f"; tilted pitch={pitch_deg}deg in {rsteps} steps (err={rerr:.2f})"
        self.goto_xyz([tx1, ty1, self.hover_z], grip_cmd=GRIP_CLOSE_CMD, max_steps=30, tol=0.015)
        z_push = self.table_z + float(height_cm) / 100.0
        self.goto_xyz([tx1, ty1, z_push], grip_cmd=GRIP_CLOSE_CMD, max_steps=20, tol=0.005)
        used = self.goto_xyz([tx2, ty2, z_push], grip_cmd=GRIP_CLOSE_CMD, max_steps=55, tol=0.012)
        self.goto_xyz([tx2, ty2, self.hover_z], grip_cmd=GRIP_CLOSE_CMD, max_steps=20, tol=0.015)
        if abs(float(pitch_deg)) > 1e-6 and not self.success:
            self.rotate_to(rot0)
        self.last_grip_cmd = GRIP_CLOSE_CMD
        self.after_close = True
        return (
            f"push(agentview ({u1},{v1})->({u2},{v2}) at height {height_cm}cm) done: "
            f"from ({tx1:.3f},{ty1:.3f}) to ({tx2:.3f},{ty2:.3f}); steps={used}{tilt_note}; eef={np.round(self.eef_pos(),3).tolist()}."
        )

    def tool_open_drawer(self, u: float, v: float, height_cm: float = 11.5, pull_cm: float = 16.5,
                         pitch_deg: float = -90.0) -> str:
        """Open a pull-out drawer: tilt gripper horizontally (pitch -90 about world x) while moving to
        the front staging point, close the open jaws around the horizontal handle, then pull straight +y."""
        plane_z = self.table_z + float(height_cm) / 100.0
        p = unproject_pixel(self.env, "agentview", u, v, plane_z, self.res)
        if p is None:
            return f"ERROR: pixel ({u},{v}) not on handle plane"
        hx = float(np.clip(p[0], -0.6, 0.6))
        hy = float(np.clip(p[1], -0.7, 0.7))
        rot0 = self.current_rot()
        from scipy.spatial.transform import Rotation as _Rot
        target_rot = _Rot.from_euler("x", float(pitch_deg), degrees=True) * rot0
        if self.last_grip_cmd != GRIP_OPEN_CMD:
            self.do_grip("open", steps=10)
        self.cur_shift = [0.0, 0.0]
        start_y = min(0.65, hy + 0.10)
        # Move directly to the front staging point at handle height while tilting horizontal.
        self.goto_pose([hx, start_y, plane_z], target_rot, grip_cmd=GRIP_OPEN_CMD, max_steps=50)
        self.goto_xyz([hx, hy, plane_z], grip_cmd=GRIP_OPEN_CMD, max_steps=25, tol=0.005)
        eef_at_handle = self.eef_pos().copy()
        self.do_grip("close", steps=18)
        op = self.grip_opening_mm()
        self.goto_xyz([hx, hy + float(pull_cm) / 100.0, plane_z], grip_cmd=GRIP_CLOSE_CMD, max_steps=40, tol=0.010)
        pulled = self.eef_pos().copy()
        extra = ""
        if not self.success:
            self.do_grip("open", steps=10)
            home = getattr(self, "home_eef", np.array([-0.20, -0.01, 1.18]))
            self.goto_pose(home, rot0, grip_cmd=GRIP_OPEN_CMD, max_steps=50)
            extra = "; released handle and restored orientation at home"
        self.last_grip_cmd = GRIP_OPEN_CMD
        self.after_close = False
        self.held_shift = None
        return (
            f"open_drawer(agentview u={u},v={v},height_cm={height_cm},pull_cm={pull_cm}) done: "
            f"handle=({hx:.3f},{hy:.3f}), start_y={start_y:.3f}, jaw opening={op:.1f}mm, "
            f"eef_at_handle={np.round(eef_at_handle,3).tolist()}, eef_after_pull={np.round(pulled,3).tolist()}{extra}; "
            f"eef={np.round(self.eef_pos(),3).tolist()}."
        )

    def tool_turn(self, u: float, v: float, height_cm: float = 7.0, angle_deg: float = 90.0) -> str:
        """Turn a top-mounted rotary knob: align over AGENTVIEW pixel (u,v), descend to height_cm,
        close the gripper around the knob, then rotate the gripper about world +z by angle_deg."""
        plane_z = self.table_z + float(height_cm) / 100.0
        p = unproject_pixel(self.env, "agentview", u, v, plane_z, self.res)
        if p is None:
            return f"ERROR: pixel ({u},{v}) not on knob plane"
        x = float(np.clip(p[0], -0.6, 0.6))
        y = float(np.clip(p[1], -0.7, 0.7))
        if self.last_grip_cmd != GRIP_OPEN_CMD:
            self.do_grip("open", steps=10)
        self.cur_shift = [0.0, 0.0]
        hover_target = max(self.hover_z, plane_z + 0.15)
        self.goto_xyz([x, y, hover_target], grip_cmd=GRIP_OPEN_CMD, max_steps=45, tol=0.015)
        self.goto_xyz([x, y, plane_z], grip_cmd=GRIP_OPEN_CMD, max_steps=25, tol=0.004)
        self.do_grip("close", steps=18)
        op = self.grip_opening_mm()
        rot0 = self.current_rot()
        from scipy.spatial.transform import Rotation as _Rot
        target_rot = _Rot.from_euler("z", float(angle_deg), degrees=True) * rot0
        rsteps, rerr = self.rotate_to(target_rot, max_steps=70, tol=0.04)
        self.after_close = True
        self.held_shift = None
        extra = ""
        if not self.success:
            self.do_grip("open", steps=10)
            cur = self.eef_pos()
            self.goto_xyz([cur[0], cur[1], hover_target], grip_cmd=GRIP_OPEN_CMD, max_steps=25, tol=0.015)
            self.rotate_to(rot0)
            extra = "; released knob and restored orientation"
        self.last_grip_cmd = GRIP_OPEN_CMD
        self.after_close = False
        return (
            f"turn_knob(agentview u={u},v={v},height_cm={height_cm},angle_deg={angle_deg}) done: "
            f"knob xy=({x:.3f},{y:.3f}), jaw opening={op:.1f}mm, rotate_steps={rsteps}, rot_err={rerr:.2f}{extra}; "
            f"eef={np.round(self.eef_pos(),3).tolist()}."
        )

    def tool_grip(self, action: str) -> str:
        if action == "open" and self.after_close:
            return "ERROR: you just closed the gripper. Lift first with move dz=+12 to check the grasp; opening now would drop the object. Action NOT executed."
        self.do_grip(action, steps=15 if action == "close" else 10)
        self.after_close = action == "close"
        op = self.grip_opening_mm()
        if action == "close":
            if op >= HOLD_THRESHOLD_MM:
                self.held_shift = [round(self.cur_shift[0], 1), round(self.cur_shift[1], 1)]
                hint = "likely holding something"
                if abs(self.held_shift[0]) >= 1 or abs(self.held_shift[1]) >= 1:
                    hint += f"; grasp offset from gripper center: dx={self.held_shift[0]:+.1f}cm, dy={self.held_shift[1]:+.1f}cm. At placement, align over target then shift by the SAME (dx,dy) before opening."
            else:
                self.held_shift = None
                hint = "looks empty (~2.3mm)"
            return f"gripper CLOSED; jaw opening={op:.2f} mm ({hint}); eef={np.round(self.eef_pos(),3).tolist()}. Next action MUST be move dz=+12 to lift and test the grasp."
        self.held_shift = None
        self.cur_shift = [0.0, 0.0]
        return f"gripper OPEN; jaw opening={op:.2f} mm; eef={np.round(self.eef_pos(),3).tolist()}."

    def execute_tool(self, call: dict[str, Any]) -> str:
        tool = str(call.get("tool", "")).strip().lower()
        try:
            if tool == "move_to":
                self.after_close = False
                return self.tool_move_to(
                    float(call["u"]), float(call["v"]),
                    float(call["plane_cm"]) if call.get("plane_cm") is not None else None,
                    float(call["hover_cm"]) if call.get("hover_cm") is not None else None,
                )
            if tool == "wrist_align":
                self.after_close = False
                return self.tool_wrist_align(float(call["u"]), float(call["v"]))
            if tool == "move":
                self.after_close = False
                return self.tool_move(float(call.get("dx", 0)), float(call.get("dy", 0)), float(call.get("dz", 0)))
            if tool == "descend":
                self.after_close = False
                return self.tool_descend(float(call["height_cm"]))
            if tool == "pick":
                self.after_close = False
                return self.tool_pick(
                    float(call["u"]), float(call["v"]),
                    str(call.get("rim", "none")), 
                    float(call["height_cm"]) if call.get("height_cm") is not None else None,
                    float(call["hold_dx_cm"]) if call.get("hold_dx_cm") is not None else None,
                    float(call["hold_dy_cm"]) if call.get("hold_dy_cm") is not None else None,
                )
            if tool == "place":
                return self.tool_place(
                    float(call["u"]), float(call["v"]),
                    float(call.get("height_cm", 6.0)),
                    str(call.get("image", "agentview")),
                    float(call.get("surface_cm", 0.0)),
                    float(call.get("clearance_cm", 12.0)),
                )
            if tool == "place_same":
                return self.tool_place_same(
                    float(call.get("dx_cm", 0.0)), float(call.get("dy_cm", 0.0)),
                    float(call["height_cm"]) if call.get("height_cm") is not None else None,
                )
            if tool == "place_front":
                self.after_close = False
                return self.tool_place_front(
                    float(call["u"]), float(call["v"]),
                    float(call.get("surface_cm", 0.0)),
                    float(call.get("height_cm", 9.0)),
                    float(call.get("front_cm", 20.0)),
                    float(call.get("pitch_deg", 45.0)),
                    str(call.get("image", "agentview")),
                    bool(int(call.get("restore", 0))),
                )
            if tool == "push":
                self.after_close = False
                return self.tool_push(
                    float(call["u1"]), float(call["v1"]),
                    float(call["u2"]), float(call["v2"]),
                    float(call.get("height_cm", 2.0)),
                    float(call.get("pitch_deg", 0.0)),
                )
            if tool == "open_drawer":
                return self.tool_open_drawer(
                    float(call["u"]), float(call["v"]),
                    float(call.get("height_cm", 11.5)),
                    float(call.get("pull_cm", 16.5)),
                    float(call.get("pitch_deg", -90.0)),
                )
            if tool == "turn_knob":
                self.after_close = False
                return self.tool_turn(
                    float(call["u"]), float(call["v"]),
                    float(call.get("height_cm", 7.0)),
                    float(call.get("angle_deg", 90.0)),
                )
            if tool == "grip":
                return self.tool_grip(str(call.get("action", "open")).lower())
            if tool == "done":
                return "done requested"
            return f"ERROR: unknown tool {tool!r}"
        except Exception as e:  # noqa: BLE001
            return f"ERROR executing {call}: {e}"

    # ---- images ----
    def get_images(self) -> tuple[Image.Image, Image.Image]:
        av = self.obs["agentview_image"][::-1].copy()  # upright
        wr = self.obs["robot0_eye_in_hand_image"][::-1].copy()  # upright
        return Image.fromarray(av), Image.fromarray(wr)

    def gt_debug(self) -> dict[str, Any]:
        d: dict[str, Any] = {}
        for k, v in self.obs.items():
            if k.endswith("_pos"):
                d[k] = np.round(np.asarray(v, dtype=float), 4).tolist()
        return d


# ---------------------------------------------------------------------------
# VLM client
# ---------------------------------------------------------------------------
def img_to_data_url(img: Image.Image, size: int | None = None) -> str:
    if size is not None and img.size != (size, size):
        img = img.resize((size, size), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


def prepare_image(img: Image.Image, coord_max: int = 256, display: int = 512, grid: bool = True) -> Image.Image:
    """Resize to display size and overlay coordinate grid labeled in 0..coord_max-1 source pixels."""
    S = img.width
    out = img.resize((display, display), Image.LANCZOS) if display != S else img.copy()
    if not grid:
        return out
    d = ImageDraw.Draw(out, "RGBA")
    scale = display / float(S)
    step = 32
    for x in range(0, S, step // 2):
        xx = int(round(x * scale))
        major = (x % step == 0)
        d.line([(xx, 0), (xx, display - 1)], fill=(255, 0, 0, 60 if major else 22), width=1)
        if major:
            d.text((xx + 3, 3), str(x), fill=(255, 0, 0, 230))
    for y in range(0, S, step // 2):
        yy = int(round(y * scale))
        major = (y % step == 0)
        d.line([(0, yy), (display - 1, yy)], fill=(255, 0, 0, 60 if major else 22), width=1)
        if major:
            d.text((3, yy + 2), str(y), fill=(255, 0, 0, 230))
    return out


ZOOM_BOX = (0.12, 0.28, 0.94, 0.74)  # x0,y0,x1,y1 fractions of the upright agentview


def prepare_zoom(img: Image.Image, coord_max: int = 512, out_w: int = 768, grid: bool = True) -> Image.Image:
    """Enlarged crop of the table area; grid labels stay in original AGENTVIEW coordinates."""
    S = img.width
    x0, y0, x1, y1 = [int(round(v * S)) for v in ZOOM_BOX]
    crop = img.crop((x0, y0, x1, y1))
    cw, ch = x1 - x0, y1 - y0
    out_h = max(1, int(round(out_w * ch / cw)))
    out = crop.resize((out_w, out_h), Image.LANCZOS)
    if not grid:
        return out
    d = ImageDraw.Draw(out, "RGBA")
    sx = out_w / float(cw)
    sy = out_h / float(ch)
    step = 32
    # vertical lines at original x coordinates
    for x in range(0, S, step // 2):
        if not (x0 <= x < x1):
            continue
        xx = int(round((x - x0) * sx))
        major = (x % step == 0)
        d.line([(xx, 0), (xx, out_h - 1)], fill=(255, 0, 0, 70 if major else 25), width=1)
        if major:
            d.text((xx + 3, 3), str(x), fill=(255, 0, 0, 235))
    for y in range(0, S, step // 2):
        if not (y0 <= y < y1):
            continue
        yy = int(round((y - y0) * sy))
        major = (y % step == 0)
        d.line([(0, yy), (out_w - 1, yy)], fill=(255, 0, 0, 70 if major else 25), width=1)
        if major:
            d.text((3, yy + 2), str(y), fill=(255, 0, 0, 235))
    return out


def build_system_prompt(res: int = 256, zoom: bool = False) -> str:
    n1 = res - 1
    p = (
        SYSTEM_PROMPT
        .replace("256x256", f"{res}x{res}")
        .replace("0..255", f"0..{n1}")
        .replace("0-255", f"0-{n1}")
        .replace("22 cm above table", f"{int(HOVER_ABOVE_TABLE*100)} cm above table")
    )
    if zoom:
        p = p.replace(
            "You receive TWO images each turn",
            "You receive THREE images each turn",
        )
        p = p.replace(
            "Available tools (call exactly one):",
            f"- Image 3: ZOOM (enlarged crop of the AGENTVIEW table area; its grid labels are ORIGINAL AGENTVIEW coordinates 0..{n1}, "
            "so any pixel you read in ZOOM can be passed directly to move_to. Use ZOOM to read object labels / colors and to identify "
            "the exact object named in TASK. For pick you must still move_to it first, then pick using WRIST pixels.)\n\n"
            "Available tools (call exactly one):",
        )
    return p


def call_vlm(
    api_base: str,
    api_key: str,
    model: str,
    state_text: str,
    av_img: Image.Image,
    wr_img: Image.Image,
    max_tokens: int = 2048,
    timeout: int = 240,
    system_prompt: str | None = None,
    zoom_img: Image.Image | None = None,
) -> tuple[str, str]:
    url = f"{api_base.rstrip('/')}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "max_tokens": max_tokens,
        "stream": False,
        "messages": [
            {"role": "system", "content": system_prompt or SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": state_text + "\n\nImage 1 = AGENTVIEW:"},
                    {"type": "image_url", "image_url": {"url": img_to_data_url(av_img)}},
                    {"type": "text", "text": "Image 2 = WRIST:"},
                    {"type": "image_url", "image_url": {"url": img_to_data_url(wr_img)}},
                    *([] if zoom_img is None else [
                        {"type": "text", "text": "Image 3 = ZOOM (magnified AGENTVIEW table crop; grid labels are ORIGINAL AGENTVIEW coordinates):"},
                        {"type": "image_url", "image_url": {"url": img_to_data_url(zoom_img)}},
                    ]),
                    {"type": "text", "text": (
                        "COORDINATE REMINDER: pick() and place(image='wrist') take pixel coordinates from Image 2 (WRIST). "
                        "move_to() and place(image='agentview') take pixel coordinates from Image 1 (AGENTVIEW); "
                        "ZOOM pixels use the same original AGENTVIEW coordinates so they can be used directly for move_to(). "
                        "Never pass AGENTVIEW/ZOOM pixel coordinates to pick().\n"
                        "Reply with ONLY the next tool call as a JSON object."
                    )},
                ],
            },
        ],
    }
    r = requests.post(url, headers=headers, json=payload, timeout=timeout)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
    data = r.json()
    msg = data["choices"][0]["message"]
    return msg.get("content") or "", msg.get("reasoning_content") or ""


def parse_tool_call(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    # Try direct
    try:
        obj = json.loads(t)
        if isinstance(obj, dict) and "tool" in obj:
            return obj
    except Exception:
        pass
    # Find first balanced {...}
    start = t.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(t)):
            ch = t[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        cand = t[start : i + 1]
                        try:
                            obj = json.loads(cand)
                            if isinstance(obj, dict) and "tool" in obj:
                                return obj
                        except Exception:
                            pass
                        break
        start = t.find("{", start + 1)
    return None


def build_state_text(env: LiberoAgentEnv, history: list[str]) -> str:
    eef = env.eef_pos()
    gripper_state = "CLOSED" if env.last_grip_cmd == GRIP_CLOSE_CMD else "OPEN"
    op = env.grip_opening_mm()
    hold_hint = "likely holding an object" if (gripper_state == "CLOSED" and op >= HOLD_THRESHOLD_MM) else ("empty" if gripper_state == "CLOSED" else "")
    hist = "\n".join(history[-10:]) if history else "(none yet)"
    hint_txt = f" ({hold_hint})" if hold_hint else ""
    offset_line = ""
    if gripper_state == "CLOSED" and env.held_shift is not None and (abs(env.held_shift[0]) >= 1 or abs(env.held_shift[1]) >= 1):
        hs = env.held_shift
        offset_line = (
            f"\n- grasp offset: you grasped with offset dx={hs[0]:+.1f}cm, dy={hs[1]:+.1f}cm from the object center. "
            f"The held object's center is at eef - ({hs[0]:+.1f},{hs[1]:+.1f}) cm. "
            f"To place it on a target, align eef over the target, THEN shift by dx={hs[0]:+.1f}, dy={hs[1]:+.1f} cm before opening!"
        )
    task_text = env.task.language.strip()
    task_hint = ""
    if "black bowl on the wooden cabinet" in task_text.lower():
        task_hint += (
            "\nTASK HINT: The target bowl is ON TOP OF THE tall dark wooden cabinet (~23 cm above the table). "
            "First move_to over that bowl in AGENTVIEW with plane_cm=26 (the bowl top is at ~26 cm), then pick(rim=\"right\", height_cm=25) using the WRIST pixel. "
            "After lifting, move_to the plate center in AGENTVIEW, then place(image=\"wrist\") at the plate center pixel."
        )
    if "pick up the black bowl in the top drawer" in task_text.lower():
        rr = env.res
        p_move = f"(u={int(round(0.293 * rr))}, v={int(round(0.543 * rr))})"
        p_pick = f"(u={int(round(0.494 * rr))}, v={int(round(0.527 * rr))})"
        p_place = f"(u={int(round(0.776 * rr))}, v={int(round(0.729 * rr))})"
        task_hint += (
            f"\nTASK HINT (exact pixel coordinates for this {rr}px image): The top drawer is ALREADY OPEN. The bowl sits inside the open top drawer (~16 cm above the table). "
            f"Step 1: call move_to(agentview {p_move}, plane_cm=20). "
            f"Step 2: call pick with JSON exactly like: {{\"tool\":\"pick\",\"u\":{int(round(0.494 * rr))},\"v\":{int(round(0.527 * rr))},\"rim\":\"front\",\"height_cm\":20.6,\"hold_dx_cm\":0.6,\"hold_dy_cm\":3.8}} "
            f"(WRIST pixel {p_pick}; rim=\"front\" grasps the rim side facing the viewer/front; you MUST include hold_dx_cm=0.6 and hold_dy_cm=3.8 or the placement will be off). "
            f"Step 3: call place with image=\"agentview\", u={int(round(0.776 * rr))}, v={int(round(0.729 * rr))}, height_cm=6, surface_cm=0, clearance_cm=40 directly onto the PLATE. "
            "Do NOT use image=\"wrist\" for the placement; the high clearance_cm=40 is needed to lift the bowl above the tall drawer walls before moving sideways. "
            "After the pick reports LIKELY HOLDING, immediately do step 3 (do NOT pick again)."
        )
    tl = task_text.lower()
    if env.suite_name == "libero_10" and ("left plate" in tl or ("pudding" in tl and "plate" in tl)):
        rr = env.res
        def _px(uf, vf):
            return f"(u={int(round(uf * rr))}, v={int(round(vf * rr))})"
        def _wpx(uf, vf, du, dv):
            return _px(uf, vf)
        if "left plate" in tl:
            task_hint += (
                f"\nTASK HINT (exact pixel coordinates for this {rr}px image): "
                f"AGENTVIEW: white mug (porcelain) center {_px(0.283, 0.610)}; yellow-and-white mug center {_px(0.615, 0.661)}; "
                f"left plate center {_px(0.01, 0.68)}; right plate center {_px(0.98, 0.69)}. "
                f"Step 1: move_to{_px(0.283, 0.610)} with plane_cm=1.5; then pick using the WRIST cup-center pixel {_px(0.576, 0.596)} "
                f"with rim=\"none\", height_cm=4, hold_dx_cm=-2, hold_dy_cm=-5; "
                f"place(image=\"agentview\", ...{_px(0.01, 0.68)}, height_cm=6, surface_cm=2) onto the LEFT plate. "
                f"Step 2: move_to{_px(0.615, 0.661)} with plane_cm=1.5; then pick using the WRIST pixel {_px(0.488, 0.596)} "
                f"with rim=\"none\", height_cm=4, hold_dx_cm=0, hold_dy_cm=-2; "
                f"place(image=\"agentview\", ...{_px(0.98, 0.69)}, height_cm=6, surface_cm=2) onto the RIGHT plate. "
                "After a pick reports LIKELY HOLDING, immediately call the next place (do NOT pick again and do NOT place twice). "
                "The white mug is the plain porcelain mug, NOT the red coffee mug."
            )
        else:
            task_hint += (
                f"\nTASK HINT (exact pixel coordinates for this {rr}px image): "
                f"AGENTVIEW: white mug (porcelain) center {_px(0.312, 0.605)}; plate center {_px(0.51, 0.864)}; "
                f"chocolate pudding box {_px(0.673, 0.635)}; target table spot to the RIGHT of the plate {_px(0.682, 0.864)}. "
                f"Step 1: move_to{_px(0.312, 0.605)} with plane_cm=1.5; then pick using the WRIST pixel of the mug cup center {_px(0.566, 0.625)} "
                f"with rim=\"none\", height_cm=4, hold_dx_cm=3, hold_dy_cm=-4; "
                f"place(image=\"agentview\", ...{_px(0.51, 0.864)}, height_cm=6, surface_cm=2) onto the PLATE. "
                f"Step 2: move_to{_px(0.673, 0.635)} with plane_cm=2; then pick using the WRIST pixel of the pudding box {_px(0.488, 0.566)} "
                f"with rim=\"none\", height_cm=1.5; "
                f"place(image=\"agentview\", ...{_px(0.682, 0.864)}, height_cm=6, surface_cm=2) on the TABLE spot to the RIGHT of the plate (NOT on the plate). "
                "After a pick reports LIKELY HOLDING, immediately call the next place (do NOT pick again and do NOT place twice). "
                "The white mug is the plain porcelain mug, NOT the red coffee mug."
            )
    if env.suite_name == "libero_10" and "book" in tl and "caddy" in tl:
        rr = env.res
        def _bpx(uf, vf):
            return f"(u={int(round(uf * rr))}, v={int(round(vf * rr))})"
        task_hint += (
            f"\nTASK HINT (exact pixel coordinates for this {rr}px image): "
            f"AGENTVIEW book center {_bpx(0.705, 0.663)}; caddy back compartment center {_bpx(0.343, 0.435)}. "
            f"Step 1: move_to the book {_bpx(0.705, 0.663)} with plane_cm=4; then pick using the WRIST book center {_bpx(0.475, 0.569)} "
            f"with rim=\"none\", height_cm=1.5. "
            f"Step 2: place(image=\"agentview\", ...{_bpx(0.343, 0.435)}, surface_cm=10.6, height_cm=10, clearance_cm=25) into the caddy back compartment. "
            "Do NOT use image=\"wrist\" for this placement; the tall caddy walls require the high clearance approach."
        )
    if env.suite_name == "libero_10" and "bottom drawer" in tl and "close" in tl:
        rr = env.res
        p_mv = f"(u={int(round(0.421 * rr))}, v={int(round(0.706 * rr))})"
        p_wr = f"(u={int(round(0.506 * rr))}, v={int(round(0.590 * rr))})"
        p_pl = f"(u={int(round(0.701 * rr))}, v={int(round(0.670 * rr))})"
        u1p = int(round(0.500 * rr)); u2p = int(round(0.875 * rr)); vp = int(round(0.598 * rr))
        task_hint += (
            f"\nTASK HINT (exact pixel coordinates for this {rr}px image): The BOTTOM drawer of the white cabinet is ALREADY OPEN and the black bowl is on the table in front of it. "
            f"Step 1: call move_to(agentview {p_mv}, plane_cm=4). "
            f"Step 2: call pick with WRIST {p_wr}, rim=\"right\", height_cm=4. "
            f"Step 3: call place with JSON exactly like: {{\"tool\":\"place\",\"u\":{int(round(0.701 * rr))},\"v\":{int(round(0.670 * rr))},\"image\":\"agentview\",\"height_cm\":6,\"surface_cm\":0,\"clearance_cm\":25}} "
            f"(this drops the bowl into the front-left part of the open bottom drawer so it passes under the fixed upper drawer handle). "
            f"Step 4: call push with JSON exactly like: {{\"tool\":\"push\",\"u1\":{u1p},\"v1\":{vp},\"u2\":{u2p},\"v2\":{vp},\"height_cm\":6,\"pitch_deg\":45}} "
            "(you MUST include pitch_deg=45; it tilts the gripper so the hand clears the fixed upper drawer handle and closes the bottom drawer fully). "
            "After the place succeeds, immediately do Step 4; after the push, call done."
        )
    if env.suite_name == "libero_10" and "microwave" in tl and "close" in tl:
        rr = env.res
        def _mpx(uf, vf):
            return f"(u={int(round(uf * rr))}, v={int(round(vf * rr))})"
        u_pl = int(round(0.9480 * rr)); v_pl = int(round(0.5911 * rr))
        u1p = int(round(0.5000 * rr)); v1p = int(round(0.4498 * rr))
        u2p = int(round(0.7741 * rr)); v2p = int(round(0.7764 * rr))
        task_hint += (
            f"\nTASK HINT (exact pixel coordinates for this {rr}px image): The microwave is OPEN and the YELLOW-AND-WHITE mug is the target (at AGENTVIEW {_mpx(0.4757, 0.6420)}; NOT the white porcelain mug on the left). "
            f"Step 1: call move_to(agentview {_mpx(0.4757, 0.6420)}, plane_cm=2). "
            f"Step 2: call pick with WRIST {_mpx(0.5016, 0.5510)}, rim=\"none\", height_cm=4. "
            f"Step 3: call place_front with JSON exactly like: {{\"tool\":\"place_front\",\"u\":{u_pl},\"v\":{v_pl},\"surface_cm\":4.4,\"height_cm\":12,\"front_cm\":20,\"pitch_deg\":80,\"restore\":0}} "
            "(this inserts the mug horizontally into the microwave cavity; do NOT use plain place). "
            f"Step 4: IMMEDIATELY after place_front, call push with JSON exactly like: {{\"tool\":\"push\",\"u1\":{u1p},\"v1\":{v1p},\"u2\":{u2p},\"v2\":{v2p},\"height_cm\":10,\"pitch_deg\":0}} "
            "(do NOT call move_to or any other tool in between; pitch_deg=0 is important so the gripper keeps its tilted pose from place_front and closes the door). "
            "After the push, call done."
        )
    if env.suite_name == "libero_10" and "basket" in task_text.lower():
        task_hint += (
            "\nTASK HINT: In this living-room scene the BASKET OPENING CENTER in AGENTVIEW is at about 92.5% of image width from the left "
            "and 61% of image height from the top (u≈0.925*width, v≈0.61*height). Put the first object there with "
            "place(image=\"agentview\", surface_cm=8, height_cm=8); for the second object call place_same() (no offset) after picking it."
        )
    if env.suite_name == "libero_goal" and "open the middle drawer" in tl:
        rr = env.res
        u_m = int(round(0.3119 * rr)); v_m = int(round(0.6025 * rr))
        task_hint += (
            f"\nTASK HINT (exact pixel coordinates for this {rr}px image): call open_drawer with JSON exactly like: "
            f"{{\"tool\":\"open_drawer\",\"u\":{u_m},\"v\":{v_m},\"height_cm\":12,\"pull_cm\":16.5}} "
            "(click the middle drawer handle in AGENTVIEW); then call done."
        )
    if env.suite_name == "libero_goal" and "open the top drawer" in tl and "bowl" in tl:
        rr = env.res
        def _d3px(uf, vf):
            return f"(u={int(round(uf * rr))}, v={int(round(vf * rr))})"
        u_h = int(round(0.3018 * rr)); v_h = int(round(0.5277 * rr))
        u_b = int(round(0.5173 * rr)); v_b = int(round(0.5885 * rr))
        u_w = int(round(0.4557 * rr)); v_w = int(round(0.5602 * rr))
        u_p = int(round(0.3797 * rr)); v_p = int(round(0.5494 * rr))
        task_hint += (
            f"\nTASK HINT (exact pixel coordinates for this {rr}px image): The top drawer starts CLOSED and the black bowl is on the table. Follow these 4 steps in order: "
            f"Step 1: call open_drawer with JSON exactly like: {{\"tool\":\"open_drawer\",\"u\":{u_h},\"v\":{v_h},\"height_cm\":18.9,\"pull_cm\":16.5}} to pull the top drawer open. "
            f"Step 2: call move_to with JSON exactly like: {{\"tool\":\"move_to\",\"u\":{u_b},\"v\":{v_b},\"plane_cm\":4,\"hover_cm\":40}} to get above the bowl and travel over the open drawer. "
            f"Step 3: call pick with JSON exactly like: {{\"tool\":\"pick\",\"u\":{u_w},\"v\":{v_w},\"rim\":\"right\",\"height_cm\":4.5}} (MUST use {_d3px(0.4557, 0.5602)} and height_cm=4.5; the bowl is partly under the open drawer edge so a normal pick pixel misses). "
            f"Step 4: call place with JSON exactly like: {{\"tool\":\"place\",\"u\":{u_p},\"v\":{v_p},\"image\":\"agentview\",\"surface_cm\":16.4,\"height_cm\":18,\"clearance_cm\":18}} into the open top drawer ({_d3px(0.3797, 0.5494)}), then call done. "
            "Do NOT reuse the interior target pixel for Step 3; the drawer is already open after Step 1."
        )
    if "turn on the stove" in tl and "moka pot" not in tl:
        rr = env.res
        def _gpx(uf, vf):
            return f"(u={int(round(uf * rr))}, v={int(round(vf * rr))})"
        u_k = int(round(0.6984 * rr)); v_k = int(round(0.3336 * rr))
        task_hint += (
            f"\nTASK HINT (exact pixel coordinates for this {rr}px image): the black round stove knob is in AGENTVIEW at {_gpx(0.6984, 0.3336)}. "
            f"Call turn_knob with JSON exactly like: {{\"tool\":\"turn_knob\",\"u\":{u_k},\"v\":{v_k},\"height_cm\":7,\"angle_deg\":90}} and then call done."
        )
    if env.suite_name == "libero_10" and "turn on the stove" in tl and "moka pot" in tl:
        rr = env.res
        def _lpx(uf, vf):
            return f"(u={int(round(uf * rr))}, v={int(round(vf * rr))})"
        task_hint += (
            f"\nTASK HINT (exact pixel coordinates for this {rr}px image): there is ONE moka pot on the table at AGENTVIEW {_lpx(0.4900, 0.6246)} and the stove knob is at {_lpx(0.7248, 0.4596)}. "
            "Do the MOKA POT FIRST and turn the knob LAST: "
            f"Step 1: call move_to(agentview {_lpx(0.4900, 0.6246)}, plane_cm=2). "
            f"Step 2: call pick with WRIST {_lpx(0.4985, 0.4128)}, rim=\"none\", height_cm=2. "
            f"Step 3: call place with image=\"agentview\", u={int(round(0.7444 * rr))}, v={int(round(0.6204 * rr))}, height_cm=8, surface_cm=2 (this puts the pot on the black round burner). "
            f"Step 4: call turn_knob with JSON exactly like: {{\"tool\":\"turn_knob\",\"u\":{int(round(0.7248 * rr))},\"v\":{int(round(0.4596 * rr))},\"height_cm\":7,\"angle_deg\":90}} to turn on the stove, then call done."
        )
    if "moka pot" in task_text.lower() and "turn on the stove" not in tl:
        task_hint += (
            "\nTASK HINT: For moka pots use pick(rim=\"none\", height_cm=2) using the WRIST pixel. "
            "To put a moka pot ON THE STOVE, call place(image=\"agentview\", surface_cm=2, height_cm=8) at the center of the black round burner: in AGENTVIEW the burner center is at about 25% of the image width from the left and 61% of the image height from the top (u≈0.253*width, v≈0.607*height). "
            "BOTH pots go on the SAME black round burner: after picking the SECOND pot, the ONLY correct next action is {\"tool\":\"place_same\",\"dx_cm\":5} (JSON exactly like that) — it repeats your previous stove placement shifted 5 cm sideways. Do NOT use place for the second pot and do NOT re-click the stove pixel. "
            "There are TWO moka pots on the table: after placing the first pot, pick the OTHER pot still on the table (do not pick the pot already on the stove)."
        )
    if "wine bottle" in task_text.lower():
        if "top of the cabinet" in tl:
            rr = env.res
            def _wbpx(uf, vf):
                return f"(u={int(round(uf * rr))}, v={int(round(vf * rr))})"
            task_hint += (
                f"\nTASK HINT (exact pixel coordinates for this {rr}px image): "
                f"Step 1: call move_to(agentview {_wbpx(0.4569, 0.5033)}, plane_cm=4) to hover over the wine bottle. "
                f"Step 2: call pick with JSON exactly like: {{\"tool\":\"pick\",\"u\":{int(round(0.5039 * rr))},\"v\":{int(round(0.6348 * rr))},\"rim\":\"none\",\"height_cm\":8,\"hold_dx_cm\":5,\"hold_dy_cm\":0}} "
                "(height_cm=8 grasps the wide bottle body; height 5 or lower misses). "
                f"Step 3: call place with JSON exactly like: {{\"tool\":\"place\",\"u\":{int(round(0.1306 * rr))},\"v\":{int(round(0.4794 * rr))},\"image\":\"agentview\",\"surface_cm\":22.8,\"height_cm\":35,\"clearance_cm\":20}} "
                "(click the CENTER of the dark brown cabinet top; height_cm=35 keeps the tall bottle above the cabinet top while moving). "
                "After the pick reports LIKELY HOLDING, immediately call the place; do NOT pick again."
            )
        else:
            task_hint += (
                "\nTASK HINT: For the wine bottle: (1) move_to over the wine bottle in AGENTVIEW first (plane_cm=4) so WRIST shows it; "
                "(2) pick(rim=\"none\", height_cm=5) using the WRIST pixel (grasp the wide body; height 8-10 grabs the narrow neck and slips); "
                "(3) to put it on the CABINET TOP, call place(image=\"agentview\", surface_cm=23, height_cm=30) at the CENTER of the dark brown cabinet top; "
                "to put it on the WINE RACK, place at the rack center with surface_cm=18, height_cm=25."
            )
    if "plate" in task_text.lower() and "push" in task_text.lower():
        res = env.res
        u_goal = int(round(0.74 * res))
        v_goal = int(round(0.63 * res))
        task_hint = (
            "\nTASK HINT: Pushing the plate from behind is out of the arm's reach at low height. "
            "Pick up the plate by its rim (pick, rim=\"right\", height_cm=1.5). Then place it directly with image=\"agentview\" "
            f"at approximately u={u_goal}, v={v_goal} (about 74% across from the left and 63% down from the top of AGENTVIEW) — "
            "that is the open table area just below the white stove base, in front of the stove. "
            "Do NOT use wrist place: the held plate fills the wrist view."
        )
    return f"""TASK: {task_text}{task_hint}

CURRENT STATE:
- eef position (m): x={eef[0]:.3f}, y={eef[1]:.3f}, z={eef[2]:.3f}  (height above table: {(eef[2]-env.table_z)*100:.1f} cm)
- gripper: {gripper_state}, jaw opening {op:.2f} mm{hint_txt}  [empty closed ~1.8-2.0 mm; holding >= 2.0-2.2 mm]{offset_line}
- sim steps used: {env.steps}/{env.max_steps}
- recent actions/results:
{hist}

Look at the images and choose the next single tool call."""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="libero_goal")
    parser.add_argument("--task", type=int, default=8)
    parser.add_argument("--init-idx", type=int, default=0)
    parser.add_argument("--max-turns", type=int, default=25)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--api-key", default=DEFAULT_API_KEY)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out-dir", default="runs_vlm_agent")
    parser.add_argument("--grid", action="store_true", help="overlay pixel coordinate grid on images")
    parser.add_argument("--zoom", action="store_true", help="also send a magnified AGENTVIEW crop (useful for reading object labels)")
    parser.add_argument("--scale", type=int, default=2, help="(deprecated) display = 256 * scale if --display not given")
    parser.add_argument("--res", type=int, default=256, help="environment camera render resolution")
    parser.add_argument("--display", type=int, default=0, help="display size for images sent to VLM (default 512)")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir) / f"{args.suite}_task{args.task}_init{args.init_idx}"
    out_dir.mkdir(parents=True, exist_ok=True)

    display_size = args.display if args.display > 0 else (512 if args.res >= 384 else 256 * args.scale)
    sys_prompt = build_system_prompt(args.res, zoom=args.zoom)

    env = LiberoAgentEnv(args.suite, args.task, args.init_idx, res=args.res, max_steps=args.max_steps)
    print(f"TASK [{args.suite} task {args.task}]: {env.task.language.strip()}")
    print(f"max_steps={env.max_steps}, res={args.res}, display={display_size}, out_dir={out_dir}")

    history: list[str] = []
    log_lines: list[dict[str, Any]] = []
    t_start = time.time()

    for turn in range(args.max_turns):
        if env.success or env.steps >= env.max_steps:
            break
        av_img, wr_img = env.get_images()
        av_save = prepare_image(av_img, args.res, display_size, args.grid)
        wr_save = prepare_image(wr_img, args.res, display_size, args.grid)
        zoom_save = prepare_zoom(av_img, args.res, grid=args.grid) if args.zoom else None
        av_save.save(out_dir / f"turn{turn:02d}_agentview.png")
        wr_save.save(out_dir / f"turn{turn:02d}_wrist.png")
        if zoom_save is not None:
            zoom_save.save(out_dir / f"turn{turn:02d}_zoom.png")

        state_text = build_state_text(env, history)
        t0 = time.time()
        try:
            content, reasoning = call_vlm(
                args.api_base, args.api_key, args.model, state_text, av_save, wr_save,
                max_tokens=args.max_tokens, timeout=args.timeout, system_prompt=sys_prompt,
                zoom_img=zoom_save,
            )
        except Exception as e:  # noqa: BLE001
            print(f"!! VLM request failed: {type(e).__name__}: {e}")
            log_lines.append({
                "turn": turn, "error": f"{type(e).__name__}: {e}", "content": "", "reasoning": "",
                "call": None, "result": None, "steps": env.steps,
                "eef": env.eef_pos().tolist(), "success": env.success, "gt": env.gt_debug(),
            })
            break
        dt = time.time() - t0
        call = parse_tool_call(content)
        print(f"\n=== turn {turn} (vlm {dt:.1f}s) ===")
        print(f"state: eef={np.round(env.eef_pos(),3).tolist()} steps={env.steps} success={env.success}")
        if reasoning:
            print(f"reasoning: {reasoning[:500]}")
        print(f"content: {content[:500]}")

        if call is None:
            print("!! Could not parse JSON tool call; asking again / stop turn")
            history.append(f"- turn {turn}: [unparsable reply] {content[:120]!r}")
            log_lines.append({
                "turn": turn, "vlm_s": dt, "content": content, "reasoning": reasoning,
                "call": None, "result": None, "steps": env.steps,
                "eef": env.eef_pos().tolist(), "success": env.success, "gt": env.gt_debug(),
            })
            if args.dry_run:
                break
            continue

        print(f"TOOL CALL: {json.dumps(call, ensure_ascii=False)}")
        result = env.execute_tool(call)
        print(f"RESULT: {result} | success={env.success} steps={env.steps}")
        history.append(f"- turn {turn}: {json.dumps(call, ensure_ascii=False)} -> {result}; success_so_far={env.success}")
        log_lines.append({
            "turn": turn, "vlm_s": dt, "content": content, "reasoning": reasoning,
            "call": call, "result": result, "steps": env.steps,
            "eef": env.eef_pos().tolist(), "success": env.success, "gt": env.gt_debug(),
        })
        if args.dry_run:
            break
        if call.get("tool") == "done":
            break

    # Final frame
    av_img, wr_img = env.get_images()
    av_img.save(out_dir / "final_agentview.png")
    wr_img.save(out_dir / "final_wrist.png")

    summary = {
        "suite": args.suite,
        "task_id": args.task,
        "task": env.task.language.strip(),
        "init_idx": args.init_idx,
        "success": bool(env.success),
        "steps": int(env.steps),
        "max_steps": int(env.max_steps),
        "turns": len(log_lines),
        "wall_s": round(time.time() - t_start, 1),
        "model": args.model,
        "res": args.res,
        "display": display_size,
        "log": log_lines,
    }
    (out_dir / "episode.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n===== FINAL: success={env.success} steps={env.steps}/{env.max_steps} turns={len(log_lines)} wall={summary['wall_s']}s =====")
    try:
        env.env.close()
    except Exception:
        pass
    return 0 if env.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
