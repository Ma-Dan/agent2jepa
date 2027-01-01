#!/usr/bin/env python3
"""Stage B: render collected action trajectories into open_solved_jepa LIBERO HDF5 demos.

Reads `runs_corpus_actions/<suite>_task<t>_init<i>/` (actions.npy + init_state.npy + meta.json),
replays each successful episode in a 128x128 OffScreenRenderEnv, and writes:
    <out>/libero/<suite>/<task_name>_demo.hdf5
with `data/demo_<k>/obs/{agentview_rgb,eye_in_hand_rgb,ee_pos,gripper_states,joint_states}`,
`actions`, `states[0]` (init state) and `data.attrs.problem_info.language_instruction`.

Usage:
    python render_libero_hdf5.py --src-dir runs_corpus_actions \
        --out-dir /Users/dan/robot/open_solved_jepa/data/libero
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

# LIBERO / MuJoCo setup (mirrors vlm_libero_agent.py configure_libero)
if "MUJOCO_GL" not in os.environ:
    os.environ["MUJOCO_GL"] = "glfw" if sys.platform == "darwin" else "egl"
project_root = HERE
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
        local = project_root / ".libero_cfg"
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

from libero.libero import benchmark, get_libero_path  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402


def _extract_proprio(obs) -> np.ndarray:
    ee = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(3)
    grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(2)
    joints = np.asarray(obs["robot0_joint_pos"], dtype=np.float32).reshape(7)
    return np.concatenate([ee, grip, joints], axis=-1)


def reset_env_done(w_env) -> None:
    cur = w_env
    for _ in range(6):
        if hasattr(cur, "timestep"):
            cur.timestep = 0
        if hasattr(cur, "done"):
            cur.done = False
        if hasattr(cur, "env"):
            cur = cur.env
        else:
            break


def render_episode(suite_name: str, task_idx: int, init_idx: int, ep_dir: Path) -> dict | None:
    meta = json.loads((ep_dir / "meta.json").read_text())
    if not meta.get("success"):
        return None
    actions = np.load(ep_dir / "actions.npy").astype(np.float32)
    init_state = np.load(ep_dir / "init_state.npy").astype(np.float64)
    if actions.shape[0] == 0:
        return None
    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_idx)
    bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl_file, camera_heights=128, camera_widths=128)
    env.seed(0)
    env.reset()
    reset_env_done(env)
    obs = env.set_init_state(init_state)
    reset_env_done(env)
    for _ in range(3):
        obs, _, _, _ = env.step(np.zeros(7, dtype=np.float64))
        reset_env_done(env)

    av_list, wr_list, ee_list, grip_list, joint_list, act_list = [], [], [], [], [], []
    for k in range(len(actions)):
        av_list.append(np.ascontiguousarray(obs["agentview_image"]))
        wr_list.append(np.ascontiguousarray(obs["robot0_eye_in_hand_image"]))
        pr = _extract_proprio(obs)
        ee_list.append(pr[:3].copy())
        grip_list.append(pr[3:5].copy())
        joint_list.append(pr[5:].copy())
        act_list.append(actions[k].copy())
        obs, _, _, _ = env.step(actions[k])
        reset_env_done(env)
    # Final observation frame (state after the last action), matching LIBERO L+1 convention.
    av_list.append(np.ascontiguousarray(obs["agentview_image"]))
    wr_list.append(np.ascontiguousarray(obs["robot0_eye_in_hand_image"]))
    pr = _extract_proprio(obs)
    ee_list.append(pr[:3].copy())
    grip_list.append(pr[3:5].copy())
    joint_list.append(pr[5:].copy())

    env.close()
    return {
        "task": task.name,
        "language": task.language.strip(),
        "agentview": np.stack(av_list, 0),
        "wrist": np.stack(wr_list, 0),
        "ee_pos": np.stack(ee_list, 0),
        "gripper_states": np.stack(grip_list, 0),
        "joint_states": np.stack(joint_list, 0),
        "actions": np.stack(act_list, 0),
        "states": init_state.reshape(1, -1),
    }


def write_task_hdf5(out_root: Path, suite_name: str, task_idx: int,
                    demos: list[tuple[int, dict]]) -> None:
    if not demos:
        # Still create the file so dataset.discover_libero_hdf5s finds 10 files per suite.
        suite = benchmark.get_benchmark_dict()[suite_name]()
        task = suite.get_task(task_idx)
        path = out_root / suite_name / f"{task.name}_demo.hdf5"
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "w") as hf:
            g = hf.create_group("data")
            g.attrs["problem_info"] = json.dumps({"language_instruction": task.language.strip()})
        return
    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_idx)
    path = out_root / suite_name / f"{task.name}_demo.hdf5"
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as hf:
        data_grp = hf.create_group("data")
        data_grp.attrs["problem_info"] = json.dumps({"language_instruction": task.language.strip()})
        for k, (init_idx, ep) in enumerate(sorted(demos, key=lambda x: x[0])):
            g = data_grp.create_group(f"demo_{k}")
            og = g.create_group("obs")
            og.create_dataset("agentview_rgb", data=ep["agentview"], compression="gzip")
            og.create_dataset("eye_in_hand_rgb", data=ep["wrist"], compression="gzip")
            og.create_dataset("ee_pos", data=ep["ee_pos"], compression="gzip")
            og.create_dataset("gripper_states", data=ep["gripper_states"], compression="gzip")
            og.create_dataset("joint_states", data=ep["joint_states"], compression="gzip")
            g.create_dataset("actions", data=ep["actions"], compression="gzip")
            g.create_dataset("states", data=ep["states"], compression="gzip")
            g.attrs["init_idx"] = int(init_idx)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default="runs_corpus_actions")
    ap.add_argument("--out-dir", default="/Users/dan/robot/open_solved_jepa/data/libero")
    ap.add_argument("--max-demos-per-task", type=int, default=50)
    ap.add_argument("--tasks", nargs="+", default=None)
    args = ap.parse_args()

    src = (HERE / args.src_dir).resolve()
    out = Path(args.out_dir).resolve()
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    t0 = time.time()
    for suite_name in suites:
        for task_idx in range(10):
            if args.tasks and f"{suite_name}:{task_idx}" not in args.tasks:
                continue
            pat = src / f"{suite_name}_task{task_idx}_init*"
            ep_dirs = sorted([p for p in src.glob(f"{suite_name}_task{task_idx}_init*") if p.is_dir()],
                             key=lambda p: int(p.name.rsplit("init", 1)[-1]))
            demos = []
            for ep_dir in ep_dirs:
                meta_path = ep_dir / "meta.json"
                if not meta_path.exists():
                    continue
                meta = json.loads(meta_path.read_text())
                if not meta.get("success"):
                    continue
                if len(demos) >= args.max_demos_per_task:
                    break
                r = render_episode(suite_name, task_idx, int(ep_dir.name.rsplit("init", 1)[-1]), ep_dir)
                if r is not None:
                    demos.append((int(ep_dir.name.rsplit("init", 1)[-1]), r))
                    print(f"[{suite_name} t{task_idx}] rendered {len(demos)}/{args.max_demos_per_task} "
                          f"frames={r['agentview'].shape[0]}", flush=True)
            write_task_hdf5(out, suite_name, task_idx, demos)
            print(f"=== {suite_name} t{task_idx}: wrote {len(demos)} demos "
                  f"-> {out / suite_name}/{demos[0][1]['task'] + '_demo.hdf5' if demos else ''} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    print(f"DONE in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
