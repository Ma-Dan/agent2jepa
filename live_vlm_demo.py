#!/usr/bin/env python3
"""Live interactive demo of the VLM + tool agent on LIBERO.

- Runs the Qwen4-35B-A3B VLM agent in a background thread (only the HTTP call;
  MuJoCo/OpenCV stay on the main thread, which macOS/GLFW requires).
- Shows AGENTVIEW + WRIST live in an OpenCV window, with current tool call,
  result, steps and the latest model reasoning.
- Writes the full execution trajectory (reasoning_content, content, tool call,
  tool result, states, timings) to:
    <log-dir>/<timestamp>_<suite>_task<id>/trajectory.log   (human readable)
    <log-dir>/<timestamp>_<suite>_task<id>/trajectory.jsonl (machine readable)
    <log-dir>/<timestamp>_<suite>_task<id>/epXX_turnYY_*.png   (optional snapshots)
    <log-dir>/<timestamp>_<suite>_task<id>/episode_XX.json

Window keys:
    Q / ESC   quit
    R         replay current task
    N         next task in the suite
    SPACE     pause / resume (between model calls)

Examples:
    python live_vlm_demo.py --suite libero_goal --task 8
    python live_vlm_demo.py --suite libero_goal --task 1 --res 384 --display 384
    python live_vlm_demo.py --suite libero_goal --task 8 --no-window --max-episodes 1
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from vlm_libero_agent import (  # noqa: E402
    DEFAULT_API_BASE,
    DEFAULT_API_KEY,
    DEFAULT_MODEL,
    GRIP_CLOSE_CMD,
    LiberoAgentEnv,
    build_state_text,
    build_system_prompt,
    call_vlm,
    parse_tool_call,
    prepare_image,
)

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def ascii_safe(s: str, maxlen: int = 600) -> str:
    s = (s or "").encode("ascii", "replace").decode("ascii")
    s = " ".join(s.split())
    return s if len(s) <= maxlen else s[: maxlen - 3] + "..."


def wrap_ascii(text: str, width: int, max_lines: int) -> list[str]:
    words = ascii_safe(text, 4000).split()
    lines: list[str] = []
    cur = ""
    for w in words:
        if len(cur) + len(w) + 1 <= width:
            cur = (cur + " " + w).strip()
        else:
            lines.append(cur)
            cur = w
            if len(lines) >= max_lines:
                break
    if cur and len(lines) < max_lines:
        lines.append(cur)
    if lines and len(lines[-1]) > width:
        lines[-1] = lines[-1][: width - 3] + "..."
    return lines or [""]


def now_str() -> str:
    return datetime.now().strftime("%H:%M:%S")


# ---------------------------------------------------------------------------
# Shared display state
# ---------------------------------------------------------------------------
class DemoState:
    def __init__(self, log_dir: Path):
        self.lock = threading.Lock()
        self.av_rgb: np.ndarray | None = None
        self.wr_rgb: np.ndarray | None = None
        self.suite = ""
        self.task_id = 0
        self.num_tasks = 10
        self.task_text = ""
        self.episode = 0
        self.turn = 0
        self.steps = 0
        self.max_steps = 230
        self.eef = [0.0, 0.0, 0.0]
        self.grip_mm = 0.0
        self.gripper_state = "OPEN"
        self.status = "starting"
        self.phase = "idle"
        self.reasoning = ""
        self.content = ""
        self.last_call = ""
        self.last_result = ""
        self.success = False
        self.finished = False
        self.log_dir = log_dir
        self.log_path = ""

    def update_obs(self, env: LiberoAgentEnv) -> None:
        with self.lock:
            self.av_rgb = env.obs["agentview_image"][::-1].copy()  # upright RGB
            self.wr_rgb = env.obs["robot0_eye_in_hand_image"][::-1].copy()
            self.steps = int(env.steps)
            self.eef = np.asarray(env.obs["robot0_eef_pos"], dtype=float).round(3).tolist()
            self.grip_mm = float(env.grip_opening_mm())
            self.gripper_state = "CLOSED" if env.last_grip_cmd == GRIP_CLOSE_CMD else "OPEN"
            self.success = bool(env.success)

    def set_episode(self, ep: int, env: LiberoAgentEnv, max_steps: int) -> None:
        with self.lock:
            self.episode = ep
            self.suite = env.suite_name
            self.task_id = int(env.task_id)
            self.num_tasks = int(env.suite.get_num_tasks())
            self.task_text = env.task.language.strip()
            self.turn = 0
            self.steps = int(env.steps)
            self.max_steps = int(max_steps)
            self.eef = np.asarray(env.eef_pos(), dtype=float).round(3).tolist()
            self.grip_mm = float(env.grip_opening_mm())
            self.gripper_state = "OPEN"
            self.success = bool(env.success)
            self.finished = False
            self.reasoning = ""
            self.content = ""
            self.last_call = ""
            self.last_result = ""


# ---------------------------------------------------------------------------
# Trajectory logger
# ---------------------------------------------------------------------------
class TrajectoryLogger:
    def __init__(self, root: Path, episode: int, env: LiberoAgentEnv, args: argparse.Namespace):
        self.root = root
        self.episode = episode
        self.args = args
        self.log_path = root / "trajectory.log"
        self.jsonl_path = root / "trajectory.jsonl"
        self.lock = threading.Lock()
        self.ep_t0 = time.time()
        self.task_text = env.task.language.strip()
        self.suite = env.suite_name
        self.task_id = env.task_id
        self._fh = open(self.log_path, "a", encoding="utf-8")
        self._jfh = open(self.jsonl_path, "a", encoding="utf-8")
        self._log(
            f"\n{'=' * 100}\n"
            f"[{datetime.now().isoformat(timespec='seconds')}] EPISODE {episode} START | "
            f"suite={self.suite} task={self.task_id} init={args.init_idx}\n"
            f"  instruction: {self.task_text}\n"
            f"  model={args.model} api={args.api_base} res={args.res} display={args.display} grid={args.grid} "
            f"max_turns={args.max_turns} max_steps={env.max_steps}\n"
            f"{'=' * 100}"
        )
        self._jsonl({
            "type": "episode_start", "ts": time.time(), "episode": episode,
            "suite": self.suite, "task_id": self.task_id, "task": self.task_text,
            "init_idx": args.init_idx, "model": args.model, "api_base": args.api_base,
            "res": args.res, "display": args.display, "grid": bool(args.grid),
            "max_turns": args.max_turns, "max_steps": env.max_steps,
        })

    def _log(self, text: str) -> None:
        with self.lock:
            self._fh.write(text + "\n")
            self._fh.flush()
        print(text, flush=True)

    def _jsonl(self, rec: dict[str, Any]) -> None:
        with self.lock:
            self._jfh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._jfh.flush()

    def save_snapshot(self, turn: int, av_img, wr_img) -> None:
        if not self.args.save_frames:
            return
        try:
            av_img.save(self.root / f"ep{self.episode:02d}_turn{turn:02d}_agentview.png")
            wr_img.save(self.root / f"ep{self.episode:02d}_turn{turn:02d}_wrist.png")
        except Exception:
            pass

    def state_snapshot(self, env: LiberoAgentEnv) -> dict[str, Any]:
        return {
            "steps": int(env.steps),
            "eef": np.round(env.eef_pos(), 4).tolist(),
            "grip_opening_mm": round(float(env.grip_opening_mm()), 3),
            "gripper": "closed" if env.last_grip_cmd == GRIP_CLOSE_CMD else "open",
            "success": bool(env.success),
        }

    def turn_prompt(self, turn: int, env: LiberoAgentEnv, state_text: str) -> None:
        self._log(
            f"\n[{now_str()}] TURN {turn} | steps={env.steps}/{env.max_steps} "
            f"eef={np.round(env.eef_pos(), 3).tolist()} grip={env.grip_opening_mm():.2f}mm"
        )
        self._log("  --- model input (state text) ---")
        for line in state_text.splitlines():
            self._log("  " + line)

    def turn_llm(
        self, turn: int, llm_s: float, reasoning: str, content: str,
        call: dict[str, Any] | None, state_before: dict[str, Any],
    ) -> None:
        self._log(f"[{now_str()}] TURN {turn} | LLM response in {llm_s:.1f}s")
        self._log("  [reasoning_content]")
        for line in (reasoning or "(empty)").splitlines():
            self._log("    " + line)
        self._log("  [content]")
        for line in (content or "(empty)").splitlines():
            self._log("    " + line)
        self._log(f"  [tool_call] {json.dumps(call, ensure_ascii=False) if call is not None else 'None (unparsable)'}")
        self._jsonl({
            "type": "llm_turn", "ts": time.time(), "episode": self.episode, "turn": turn,
            "llm_s": round(llm_s, 3), "state_before": state_before,
            "reasoning_content": reasoning, "content": content, "tool_call": call,
        })

    def turn_tool(
        self, turn: int, call: dict[str, Any], result: str,
        state_after: dict[str, Any], gt_debug: dict[str, Any],
    ) -> None:
        self._log(f"  [tool_result] {result}")
        self._log(
            f"  [state_after] steps={state_after['steps']} eef={state_after['eef']} "
            f"grip={state_after['grip_opening_mm']:.2f}mm gripper={state_after['gripper']} success={state_after['success']}"
        )
        self._jsonl({
            "type": "tool_result", "ts": time.time(), "episode": self.episode, "turn": turn,
            "tool_call": call, "tool_result": result,
            "state_after": state_after, "gt_debug": gt_debug,
        })

    def error(self, turn: int, err: str) -> None:
        self._log(f"[{now_str()}] TURN {turn} | ERROR {err}")
        self._jsonl({"type": "error", "ts": time.time(), "episode": self.episode, "turn": turn, "error": err})

    def episode_end(self, env: LiberoAgentEnv, turns: int, interrupted: bool = False) -> None:
        wall = time.time() - self.ep_t0
        self._log(
            f"\n[{datetime.now().isoformat(timespec='seconds')}] EPISODE {self.episode} END | "
            f"success={env.success} steps={env.steps}/{env.max_steps} turns={turns} "
            f"wall={wall:.1f}s{' (interrupted)' if interrupted else ''}"
        )
        self._jsonl({
            "type": "episode_end", "ts": time.time(), "episode": self.episode,
            "success": bool(env.success), "steps": int(env.steps), "turns": turns,
            "wall_s": round(wall, 2), "interrupted": bool(interrupted),
        })
        ep_summary = {
            "episode": self.episode, "suite": self.suite, "task_id": self.task_id,
            "task": self.task_text, "init_idx": self.args.init_idx,
            "success": bool(env.success), "steps": int(env.steps), "max_steps": int(env.max_steps),
            "turns": turns, "wall_s": round(wall, 2), "interrupted": bool(interrupted),
        }
        try:
            (self.root / f"episode_{self.episode:02d}.json").write_text(
                json.dumps(ep_summary, ensure_ascii=False, indent=2)
            )
        except Exception:
            pass

    def close(self) -> None:
        try:
            self._fh.close()
            self._jfh.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Background VLM request (HTTP call only; no MuJoCo / OpenCV in this thread)
# ---------------------------------------------------------------------------
class VlmRequest(threading.Thread):
    def __init__(self, args, state_text, av_img, wr_img, sys_prompt):
        super().__init__(daemon=True, name="vlm-request")
        self.args = args
        self.state_text = state_text
        self.av_img = av_img
        self.wr_img = wr_img
        self.sys_prompt = sys_prompt
        self.done = threading.Event()
        self.content = ""
        self.reasoning = ""
        self.error: str | None = None
        self.elapsed = 0.0

    def run(self) -> None:
        t0 = time.time()
        try:
            self.content, self.reasoning = call_vlm(
                self.args.api_base, self.args.api_key, self.args.model,
                self.state_text, self.av_img, self.wr_img,
                max_tokens=self.args.max_tokens, timeout=self.args.timeout,
                system_prompt=self.sys_prompt,
            )
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
        finally:
            self.elapsed = time.time() - t0
            self.done.set()


# ---------------------------------------------------------------------------
# UI rendering / event handling (always main thread)
# ---------------------------------------------------------------------------
class Ui:
    def __init__(self, args, state: DemoState):
        self.args = args
        self.state = state
        self.gui = (not args.no_window) and (cv2 is not None)
        self.quit = False
        self.replay = False
        self.next = False
        self.paused = False
        self.win = "VLM LIBERO Live Demo"
        if self.gui:
            cv2.namedWindow(self.win, cv2.WINDOW_NORMAL)
            init_w = min(1600, max(760, args.window_size * 2 + 32))
            cv2.resizeWindow(self.win, init_w, int(init_w * 0.56))

    def close(self) -> None:
        if self.gui:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass

    def _render(self) -> np.ndarray:
        st = self.state
        with st.lock:
            av = None if st.av_rgb is None else st.av_rgb.copy()
            wr = None if st.wr_rgb is None else st.wr_rgb.copy()
            suite, task_id, task_text = st.suite, st.task_id, st.task_text
            episode, turn, steps, max_steps = st.episode, st.turn, st.steps, st.max_steps
            eef = list(st.eef)
            grip_mm, gripper = st.grip_mm, st.gripper_state
            status = st.status
            reasoning, content = st.reasoning, st.content
            last_call, last_result = st.last_call, st.last_result
            success, log_path = st.success, st.log_path

        P = int(self.args.window_size)
        top, bottom, gap = 30, 172, 16
        W = P * 2 + gap * 2
        H = top + P + bottom
        canvas = np.full((H, W, 3), (22, 24, 30), dtype=np.uint8)

        def put(text, org, color=(235, 240, 250), scale=0.48, thick=1):
            cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
            cv2.putText(canvas, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)

        put(f"VLM LIVE DEMO | {suite} task {task_id} | {ascii_safe(task_text, 70)}", (10, 21), scale=0.6)

        def panel(rgb, x0, label):
            canvas[top:top + P, x0:x0 + P] = (12, 14, 18)
            if rgb is not None:
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                canvas[top:top + P, x0:x0 + P] = cv2.resize(bgr, (P, P), interpolation=cv2.INTER_LINEAR)
            cv2.rectangle(canvas, (x0, top), (x0 + P - 1, top + P - 1), (120, 140, 170), 1)
            put(label, (x0 + 8, top + 20), scale=0.5)

        panel(av, gap, "AGENTVIEW")
        panel(wr, gap + P + gap, "WRIST")

        xL = 10
        y = top + P + 22
        low = status.lower()
        if success:
            status_color = (90, 230, 130)
        elif "error" in low:
            status_color = (90, 90, 245)
        elif "paused" in low or "thinking" in low or "executing" in low:
            status_color = (235, 210, 90)
        else:
            status_color = (240, 240, 240)
        put(f"ep={episode} turn={turn} steps={steps}/{max_steps} "
            f"eef=({eef[0]:.3f},{eef[1]:.3f},{eef[2]:.3f}) grip={grip_mm:.1f}mm/{gripper}", (xL, y), scale=0.48)
        y += 22
        put(f"status: {ascii_safe(status, 110)}", (xL, y), color=status_color, scale=0.5)
        y += 21
        for ln in wrap_ascii("call: " + (last_call or "-"), width=120, max_lines=2):
            put(ln, (xL, y), scale=0.44)
            y += 17
        for ln in wrap_ascii("result: " + (last_result or "-"), width=120, max_lines=2):
            put(ln, (xL, y), color=(190, 220, 255), scale=0.44)
            y += 17
        put("model thought:", (xL, y), color=(200, 200, 160), scale=0.44)
        y += 16
        tail_src = reasoning[-450:] if reasoning else content
        for ln in wrap_ascii(tail_src, width=120, max_lines=3):
            put(ln, (xL, y), color=(205, 205, 175), scale=0.42)
            y += 15
        put("R: replay | N: next task | SPACE: pause/resume | Q/ESC: quit", (xL, H - 9),
            color=(150, 160, 180), scale=0.42)
        put(f"log: {ascii_safe(log_path, 70)}", (max(10, W - 500), H - 9), color=(130, 140, 160), scale=0.36)
        return canvas

    def pump(self, wait_ms: int = 30) -> None:
        """Render one frame and process keys (call regularly from the main thread)."""
        if not self.gui:
            time.sleep(max(0.005, wait_ms / 1000.0))
            return
        try:
            canvas = self._render()
            cv2.imshow(self.win, canvas)
            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                self.quit = True
            elif key in (ord("r"), ord("R")):
                self.replay = True
            elif key in (ord("n"), ord("N")):
                self.next = True
            elif key == ord(" "):
                self.paused = not self.paused
                with self.state.lock:
                    if self.paused:
                        self.state.status = "PAUSED (press SPACE to resume)"
                    else:
                        self.state.status = "resumed"
            try:
                if cv2.getWindowProperty(self.win, cv2.WND_PROP_VISIBLE) < 1:
                    self.quit = True
            except Exception:
                pass
        except Exception:
            self.quit = True

    def clear_events(self) -> None:
        self.replay = False
        self.next = False

    def wait_if_paused(self) -> None:
        while self.paused and not self.quit:
            self.pump(30)


# ---------------------------------------------------------------------------
# Episode loop (main thread)
# ---------------------------------------------------------------------------
def run_episode(env: LiberoAgentEnv, logger: TrajectoryLogger, state: DemoState, ui: Ui, args, sys_prompt: str) -> int:
    history: list[str] = []
    turns_done = 0
    for turn in range(args.max_turns):
        if ui.quit or env.success or env.steps >= env.max_steps:
            break
        ui.wait_if_paused()
        if ui.quit:
            break
        state.update_obs(env)
        with state.lock:
            state.turn = turn
            state.status = f"VLM thinking... (turn {turn}, steps {env.steps}/{env.max_steps})"
            state.reasoning = ""
            state.content = ""
            state.last_call = ""
        av_img, wr_img = env.get_images()
        av_save = prepare_image(av_img, args.res, args.display, args.grid)
        wr_save = prepare_image(wr_img, args.res, args.display, args.grid)
        logger.save_snapshot(turn, av_save, wr_save)

        state_text = build_state_text(env, history)
        logger.turn_prompt(turn, env, state_text)
        turns_done = turn + 1

        req = VlmRequest(args, state_text, av_save, wr_save, sys_prompt)
        req.start()
        while not req.done.is_set() and not ui.quit:
            ui.pump(25)
            if ui.paused:
                ui.wait_if_paused()
        if ui.quit:
            break
        req.join(timeout=1.0)
        with state.lock:
            state.reasoning = req.reasoning
            state.content = req.content
        if req.error is not None:
            logger.error(turn, req.error)
            with state.lock:
                state.status = f"VLM ERROR: {req.error}"
            break
        call = parse_tool_call(req.content)
        state_before = logger.state_snapshot(env)
        logger.turn_llm(turn, req.elapsed, req.reasoning, req.content, call, state_before)

        if call is None:
            result = "ERROR: could not parse JSON tool call; reply with only a JSON object."
            history.append(f"- turn {turn}: [unparsable reply] {req.content[:120]!r}")
            with state.lock:
                state.last_call = "(unparsable)"
                state.last_result = result
                state.status = "unparsable reply, retrying"
            logger.turn_tool(turn, {}, result, logger.state_snapshot(env), env.gt_debug())
            continue

        with state.lock:
            state.last_call = json.dumps(call, ensure_ascii=False)
            state.phase = "executing"
            state.status = f"executing {call.get('tool')} ..."
        ui.wait_if_paused()
        if ui.quit:
            break
        # Refresh the window on every simulator step (main thread; safe for MuJoCo/OpenCV).
        env.step_callback = lambda e: (state.update_obs(e), ui.pump(1))
        result = env.execute_tool(call)
        env.step_callback = None
        state.update_obs(env)
        with state.lock:
            state.last_result = result
        history.append(f"- turn {turn}: {json.dumps(call, ensure_ascii=False)} -> {result}; success_so_far={env.success}")
        logger.turn_tool(turn, call, result, logger.state_snapshot(env), env.gt_debug())
        if call.get("tool") == "done":
            break
    return turns_done


def main() -> int:
    ap = argparse.ArgumentParser(description="Live VLM agent demo on LIBERO with trajectory logging")
    ap.add_argument("--suite", default="libero_goal")
    ap.add_argument("--task", type=int, default=8)
    ap.add_argument("--init-idx", type=int, default=0)
    ap.add_argument("--res", type=int, default=384)
    ap.add_argument("--display", type=int, default=384)
    ap.add_argument("--grid", action="store_true", default=True, help="overlay coordinate grid for the VLM input")
    ap.add_argument("--no-grid", dest="grid", action="store_false")
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--api-base", default=DEFAULT_API_BASE)
    ap.add_argument("--api-key", default=DEFAULT_API_KEY)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--log-dir", default="runs_vlm_live")
    ap.add_argument("--window-size", type=int, default=460, help="size of each camera panel in the window")
    ap.add_argument("--no-window", action="store_true", help="run without OpenCV window (headless)")
    ap.add_argument("--max-episodes", type=int, default=0, help="stop after N episodes (0 = unlimited; 1 default in --no-window)")
    ap.add_argument("--auto-next", action="store_true", help="automatically advance to the next task after each episode")
    ap.add_argument("--auto-delay", type=float, default=1.5, help="delay (s) before auto-next")
    ap.add_argument("--save-frames", action="store_true", default=True)
    ap.add_argument("--no-save-frames", dest="save_frames", action="store_false")
    args = ap.parse_args()

    if args.no_window and args.max_episodes == 0:
        args.max_episodes = 1
    if cv2 is None and not args.no_window:
        print("[live demo] OpenCV not available; falling back to headless mode.")
        args.no_window = True
        args.max_episodes = args.max_episodes or 1

    root = Path(args.log_dir) / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{args.suite}_task{args.task}_init{args.init_idx}"
    root.mkdir(parents=True, exist_ok=True)
    state = DemoState(root)
    ui = Ui(args, state)
    sys_prompt = build_system_prompt(args.res)
    print(f"[live demo] log directory: {root}")
    print(f"[live demo] trajectory log: {root / 'trajectory.log'}")

    task_id = int(args.task)
    ep = 0
    while not ui.quit:
        ep += 1
        env = None
        logger = None
        try:
            env = LiberoAgentEnv(args.suite, task_id, args.init_idx, res=args.res, max_steps=args.max_steps)
            state.set_episode(ep, env, env.max_steps)
            logger = TrajectoryLogger(root, ep, env, args)
            with state.lock:
                state.log_path = str(logger.log_path)
            state.update_obs(env)
            with state.lock:
                state.status = "episode ready"
            turns = run_episode(env, logger, state, ui, args, sys_prompt)
            interrupted = ui.quit or (not env.success and env.steps < env.max_steps)
            state.finished = True
            state.phase = "done"
            with state.lock:
                state.status = "SUCCESS" if env.success else ("STOPPED" if ui.quit else "DONE (not solved)")
            logger.episode_end(env, turns, interrupted=interrupted)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            if logger is not None:
                logger.error(0, f"{type(e).__name__}: {e}")
            with state.lock:
                state.status = f"ERROR: {e}"
        finally:
            if env is not None:
                try:
                    env.env.close()
                except Exception:
                    pass
            if logger is not None:
                logger.close()

        if ui.quit:
            break
        if args.max_episodes and ep >= args.max_episodes:
            break
        if args.auto_next or args.no_window:
            t_end = time.time() + max(0.0, args.auto_delay)
            while time.time() < t_end and not ui.quit:
                ui.pump(30)
            task_id = (task_id + 1) % max(1, state.num_tasks)
            ui.clear_events()
            continue

        # interactive wait for R (replay), N (next task), Q (quit)
        ui.clear_events()
        with state.lock:
            state.status = ("SUCCESS - press R to replay, N for next task, Q to quit" if state.success
                            else "DONE - press R to replay, N for next task, Q to quit")
        while not ui.quit and not ui.replay and not ui.next:
            ui.pump(30)
        if ui.quit:
            break
        if ui.next:
            task_id = (task_id + 1) % max(1, state.num_tasks)
        ui.clear_events()

    ui.close()
    print(f"[live demo] done. logs at {root / 'trajectory.log'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
