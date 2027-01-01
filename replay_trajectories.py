#!/usr/bin/env python3
"""Replay successful VLM-agent episodes deterministically and record low-level actions.

Stage A of open_solved_jepa data collection:
  - Input : episode.json files from a standard-eval runs dir (successful only)
  - Output: per-episode `actions.npy` (L,7), `init_state.npy`, `meta.json`
  - No VLM calls: the tool layer is deterministic, so replaying the logged tool
    calls on the same init state reproduces the same low-level action stream.

Usage:
    python replay_trajectories.py --src-dir runs_standard_40x50 \
        --out-dir runs_corpus_actions --workers 4
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vlm_libero_agent import LiberoAgentEnv  # noqa: E402


def replay_one(ep_path: Path, out_dir: Path) -> dict:
    d = json.loads(ep_path.read_text())
    suite, tid, init_idx = d["suite"], int(d["task_id"]), int(d["init_idx"])
    res = int(d.get("res") or 512)
    out = out_dir / f"{suite}_task{tid}_init{init_idx}"
    if out.exists():
        return {"skipped": True, "suite": suite, "task_id": tid, "init_idx": init_idx}
    calls = [l["call"] for l in d.get("log", []) if isinstance(l.get("call"), dict)]
    env = LiberoAgentEnv(suite, tid, init_idx, res=res)
    env.action_log = []
    try:
        for c in calls:
            env.execute_tool(c)
            if env.success:
                break
    except Exception as e:  # noqa: BLE001
        env.env.close()
        return {"suite": suite, "task_id": tid, "init_idx": init_idx,
                "success": False, "error": f"replay exception: {type(e).__name__}: {e}",
                "steps": env.steps, "orig_steps": int(d.get("steps") or -1)}
    ok = bool(env.success)
    steps = int(env.steps)
    actions = np.stack(env.action_log, axis=0) if env.action_log else np.zeros((0, 7), dtype=np.float32)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "actions.npy", actions)
    np.save(out / "init_state.npy", np.asarray(env.init_state, dtype=np.float64))
    meta = {
        "suite": suite, "task_id": tid, "init_idx": init_idx,
        "task": d.get("task"), "instruction": d.get("task"),
        "res": res, "success": ok, "steps": steps,
        "orig_steps": int(d.get("steps") or -1),
        "num_actions": int(len(actions)),
        "tool_calls": len(calls),
        "orig_wall_s": d.get("wall_s"),
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))
    env.env.close()
    return {"skipped": False, **meta}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", default="runs_standard_40x50")
    ap.add_argument("--out-dir", default="runs_corpus_actions")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    src = (HERE / args.src_dir).resolve()
    out = (HERE / args.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)

    episodes = sorted(src.glob("*/episode.json"))
    jobs = []
    for ep in episodes:
        try:
            d = json.loads(ep.read_text())
        except Exception:
            continue
        if not d.get("success"):
            continue
        if args.tasks:
            key = f"{d['suite']}:{int(d['task_id'])}"
            if key not in args.tasks:
                continue
        if not args.force:
            o = out / f"{d['suite']}_task{int(d['task_id'])}_init{int(d['init_idx'])}"
            if (o / "meta.json").exists() and (o / "actions.npy").exists():
                continue
        jobs.append(ep)
        if args.limit and len(jobs) >= args.limit:
            break
    print(f"episodes to replay: {len(jobs)} (sequential; MuJoCo GLFW requires main thread)", flush=True)
    results = []
    t0 = __import__("time").time()
    for i, ep in enumerate(jobs, 1):
        r = replay_one(ep, out)
        results.append(r)
        if not r.get("skipped"):
            st = "OK" if r.get("success") else "MISMATCH"
            print(f"[{i}/{len(jobs)}] {r['suite']} t{r['task_id']} init{r['init_idx']} {st} "
                  f"steps={r.get('steps')} orig={r.get('orig_steps')} actions={r.get('num_actions')}", flush=True)
    done = [r for r in results if not r.get("skipped")]
    ok = sum(1 for r in done if r.get("success"))
    mism = [r for r in done if not r.get("success")]
    print(f"replayed {len(done)}, success-matched {ok}, mismatched {len(mism)}", flush=True)
    (out / "replay_summary.json").write_text(json.dumps({
        "total_episodes": len(jobs), "replayed": len(done),
        "success_match": ok, "mismatch": len(mism),
        "wall_s": round(__import__("time").time() - t0, 1),
        "mismatch_list": mism[:50],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
