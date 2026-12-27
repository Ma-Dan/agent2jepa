#!/usr/bin/env python3
"""Batch runner for vlm_libero_agent.py over a list of LIBERO tasks.

Usage:
    python eval_vlm_batch.py --out-dir runs_vlm_agent_v2 \
        --tasks libero_goal:8 libero_goal:6 libero_goal:1 libero_spatial:0 \
                libero_object:1 libero_object:0 libero_goal:5 libero_spatial:2 \
        [--res 256] [--retries 1]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image

PY = sys.executable
HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=[
        "libero_goal:8", "libero_goal:6", "libero_goal:1", "libero_spatial:0",
        "libero_object:1", "libero_object:0", "libero_goal:5", "libero_spatial:2",
    ])
    ap.add_argument("--out-dir", default="runs_vlm_agent_v2")
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--display", type=int, default=512)
    ap.add_argument("--max-turns", type=int, default=12)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--timeout", type=int, default=240)
    ap.add_argument("--retries", type=int, default=1, help="extra attempts on failure")
    ap.add_argument("--zoom", action="store_true", help="send magnified AGENTVIEW crop (label reading)")
    ap.add_argument("--api-base", default=None)
    ap.add_argument("--api-key", default=None)
    args = ap.parse_args()

    out_root = HERE / args.out_dir
    rows = []
    for spec in args.tasks:
        suite, tid = spec.split(":")
        tid = int(tid)
        ok = False
        last = None
        for attempt in range(1 + args.retries):
            d = out_root / f"{suite}_task{tid}_init0"
            d.mkdir(parents=True, exist_ok=True)
            log_path = d / ("run.log" if attempt == 0 else f"run_retry{attempt}.log")
            cmd = [
                PY, str(HERE / "vlm_libero_agent.py"),
                "--suite", suite, "--task", str(tid),
                "--grid", "--res", str(args.res), "--display", str(args.display),
                "--max-turns", str(args.max_turns), "--max-tokens", str(args.max_tokens),
                "--timeout", str(args.timeout), "--out-dir", str(out_root),
            ]
            if args.zoom:
                cmd += ["--zoom"]
            if args.api_base:
                cmd += ["--api-base", args.api_base]
            if args.api_key:
                cmd += ["--api-key", args.api_key]
            print(f"\n===== {suite} task {tid} (attempt {attempt + 1}) =====", flush=True)
            t0 = time.time()
            with open(log_path, "w") as f:
                subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
            ep_path = d / "episode.json"
            if ep_path.is_file():
                last = json.loads(ep_path.read_text())
                ok = bool(last.get("success"))
                print(f"  -> {'SUCCESS' if ok else 'FAIL'} steps={last['steps']} turns={last['turns']} wall={last['wall_s']}s", flush=True)
            else:
                print("  -> ERROR (no episode.json), see", log_path, flush=True)
            if ok:
                break
        rows.append({
            "suite": suite, "task_id": tid,
            "task": (last or {}).get("task", "?"),
            "success": bool(ok),
            "steps": (last or {}).get("steps"),
            "turns": (last or {}).get("turns"),
            "wall_s": (last or {}).get("wall_s"),
            "attempts": attempt + 1 if last is not None else 0,
        })

    print("\n================ SUMMARY ================")
    for r in rows:
        print(f"{r['suite']:14s} task{r['task_id']:>2} | {'SUCCESS' if r['success'] else 'FAIL   '} | "
              f"steps {r['steps']} | turns {r['turns']} | {r['wall_s']}s | {r['task']}")
    n = sum(1 for r in rows if r["success"])
    print(f"SUCCESS {n}/{len(rows)} = {100.0 * n / max(1, len(rows)):.1f}%")
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "batch_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    lines = ["| Suite | Task | Instruction | Result | Steps | Turns | Wall |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['suite']} | {r['task_id']} | {r['task']} | {'✅ SUCCESS' if r['success'] else '❌ FAIL'} | {r['steps']}/230 | {r['turns']} | {r['wall_s']}s |")
    (out_root / "SUMMARY.md").write_text(
        f"# VLM agent (Qwen4-35B-A3B) on LIBERO\n\nres={args.res}, display={args.display}, retries={args.retries}\n\n"
        + "\n".join(lines) + f"\n\n**Success: {n}/{len(rows)} ({100.0 * n / max(1, len(rows)):.1f}%)**\n"
    )


if __name__ == "__main__":
    main()
