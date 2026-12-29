#!/usr/bin/env python3
"""Full LIBERO standard-style evaluation driver: 40 tasks x 50 init states.

Runs vlm_libero_agent.py as isolated subprocesses with per-task best-known
settings, resumable episode checkpoints, bounded worker parallelism and
per-task / per-suite / overall summaries.

Example:
    STRATA_API_KEY=... python eval_libero_standard.py \
        --out-dir runs_standard_40x50 --workers 4
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PY = sys.executable
HERE = Path(__file__).resolve().parent

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
# Per-task settings validated on init 0 (res, zoom). Display == res.
TASK_CFG: dict[str, dict[int, dict]] = {
    "libero_spatial": {
        0: dict(res=384, zoom=False),
        1: dict(res=384, zoom=False),
        2: dict(res=384, zoom=False),
        3: dict(res=384, zoom=False),
        4: dict(res=384, zoom=False),
        5: dict(res=384, zoom=False),
        6: dict(res=384, zoom=True),
        7: dict(res=384, zoom=False),
        8: dict(res=384, zoom=False),
        9: dict(res=384, zoom=True),
    },
    "libero_object": {
        0: dict(res=512, zoom=True),
        1: dict(res=384, zoom=False),
        2: dict(res=512, zoom=True),
        3: dict(res=512, zoom=True),
        4: dict(res=512, zoom=True),
        5: dict(res=512, zoom=True),
        6: dict(res=512, zoom=False),
        7: dict(res=512, zoom=True),
        8: dict(res=384, zoom=False),
        9: dict(res=512, zoom=True),
    },
    "libero_goal": {
        0: dict(res=512, zoom=False),
        1: dict(res=384, zoom=False),
        2: dict(res=512, zoom=False),
        3: dict(res=512, zoom=False),
        4: dict(res=384, zoom=False),
        5: dict(res=384, zoom=False),
        6: dict(res=384, zoom=False),
        7: dict(res=384, zoom=False),
        8: dict(res=384, zoom=False),
        9: dict(res=384, zoom=True),
    },
    "libero_10": {
        0: dict(res=512, zoom=True),
        1: dict(res=512, zoom=True),
        2: dict(res=512, zoom=False),
        3: dict(res=384, zoom=False),
        4: dict(res=512, zoom=True),
        5: dict(res=512, zoom=True),
        6: dict(res=512, zoom=True),
        7: dict(res=512, zoom=True),
        8: dict(res=512, zoom=True),
        9: dict(res=512, zoom=False),
    },
}


def episode_status(ep_dir: Path) -> dict | None:
    ep = ep_dir / "episode.json"
    if ep.is_file():
        try:
            d = json.loads(ep.read_text())
            d["_ep_dir"] = str(ep_dir)
            return d
        except Exception:
            return None
    tm = ep_dir / "timeout.json"
    if tm.is_file():
        try:
            d = json.loads(tm.read_text())
            d["success"] = False
            d["_timeout"] = True
            d["_ep_dir"] = str(ep_dir)
            return d
        except Exception:
            return None
    return None


def run_one(job: dict, out_root: Path, max_turns: int, max_tokens: int,
            timeout: int, subproc_timeout: int) -> dict:
    suite, tid, init_idx = job["suite"], job["tid"], job["init_idx"]
    cfg = job["cfg"]
    d = out_root / f"{suite}_task{tid}_init{init_idx}"
    d.mkdir(parents=True, exist_ok=True)
    log_path = d / "run.log"
    cmd = [
        PY, str(HERE / "vlm_libero_agent.py"),
        "--suite", suite, "--task", str(tid), "--init-idx", str(init_idx),
        "--grid", "--res", str(cfg["res"]), "--display", str(cfg["res"]),
        "--max-turns", str(max_turns), "--max-tokens", str(max_tokens),
        "--timeout", str(timeout), "--out-dir", str(out_root),
    ]
    if cfg.get("zoom"):
        cmd.append("--zoom")
    t0 = time.time()
    status = "ok"
    rc = None
    try:
        with open(log_path, "w") as f:
            p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=subproc_timeout)
            rc = p.returncode
    except subprocess.TimeoutExpired:
        status = "timeout"
        (d / "timeout.json").write_text(json.dumps({
            "suite": suite, "task_id": tid, "init_idx": init_idx,
            "wall_s": round(time.time() - t0, 1),
            "reason": f"subprocess timeout after {subproc_timeout}s",
        }, ensure_ascii=False, indent=2))
    ep = episode_status(d)
    if ep is not None:
        errs = [str(l.get("error", "")) for l in ep.get("log", []) if l.get("error")]
        api_err = next((e for e in errs if ("Connection" in e or "RemoteDisconnected" in e or "timed out" in e or "HTTPConnectionPool" in e)), None)
        if api_err:
            # Invalid episode caused by transport/service outage: remove episode.json so it
            # will be retried on resume, and signal the driver to stop submitting new work.
            (d / "api_error.json").write_text(json.dumps({
                "suite": suite, "task_id": tid, "init_idx": init_idx,
                "error": api_err, "wall_s": round(time.time() - t0, 1),
            }, ensure_ascii=False, indent=2))
            try:
                (d / "episode.json").unlink()
            except FileNotFoundError:
                pass
            return {
                "suite": suite, "task_id": tid, "init_idx": init_idx,
                "success": False, "steps": ep.get("steps"), "turns": ep.get("turns"),
                "wall_s": ep.get("wall_s"), "error": api_err,
                "_api_error": True, "_status": "api_error", "_rc": rc,
                "_ep_dir": str(d),
            }
    if ep is None:
        ep = {
            "suite": suite, "task_id": tid, "init_idx": init_idx,
            "success": False, "steps": None, "turns": None,
            "wall_s": round(time.time() - t0, 1),
            "error": f"no episode.json (status={status}, rc={rc})",
            "_ep_dir": str(d),
        }
    ep["_status"] = status
    ep["_rc"] = rc
    return ep


def build_summary(out_root: Path, all_jobs: list[dict], inits: list[int]) -> dict:
    per_task: dict[str, dict] = {}
    for suite in SUITES:
        for tid in range(10):
            key = f"{suite}:{tid}"
            per_task[key] = {
                "suite": suite, "task_id": tid, "task": None,
                "cfg": TASK_CFG[suite][tid],
                "total": len(inits), "done": 0, "success": 0,
                "steps": [], "turns": [], "wall_s": [],
                "task_instruction": None,
            }
    rows = []
    for job in all_jobs:
        key = f"{job['suite']}:{job['tid']}"
        d = out_root / f"{job['suite']}_task{job['tid']}_init{job['init_idx']}"
        ep = episode_status(d)
        if ep is None:
            continue
        te = per_task[key]
        te["done"] += 1
        if ep.get("success"):
            te["success"] += 1
        if ep.get("steps") is not None:
            te["steps"].append(ep["steps"])
        if ep.get("turns") is not None:
            te["turns"].append(ep["turns"])
        if ep.get("wall_s") is not None:
            te["wall_s"].append(ep["wall_s"])
        if ep.get("task"):
            te["task"] = ep["task"]
            te["task_instruction"] = ep["task"]
        rows.append({
            "suite": job["suite"], "task_id": job["tid"], "init_idx": job["init_idx"],
            "success": bool(ep.get("success")),
            "steps": ep.get("steps"), "turns": ep.get("turns"), "wall_s": ep.get("wall_s"),
            "error": ep.get("error"), "status": ep.get("_status", "ok"),
        })
    per_suite = {}
    total_done = total_succ = 0
    for suite in SUITES:
        keys = [k for k in per_task if per_task[k]["suite"] == suite]
        done = sum(per_task[k]["done"] for k in keys)
        succ = sum(per_task[k]["success"] for k in keys)
        per_suite[suite] = {"done": done, "success": succ, "total": len(inits) * 10,
                            "rate": round(100.0 * succ / max(1, done), 2),
                            "success_rate_over_all": round(100.0 * succ / max(1, len(inits) * 10), 2)}
        total_done += done
        total_succ += succ
    for k, v in per_task.items():
        import statistics
        v["rate"] = round(100.0 * v["success"] / max(1, v["done"]), 2)
        v["avg_steps"] = round(statistics.mean(v["steps"]), 1) if v["steps"] else None
        v["avg_turns"] = round(statistics.mean(v["turns"]), 1) if v["turns"] else None
        v["avg_wall_s"] = round(statistics.mean(v["wall_s"]), 1) if v["wall_s"] else None
        v.pop("steps", None); v.pop("turns", None); v.pop("wall_s", None)
    return {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "out_dir": str(out_root),
        "inits": inits,
        "num_episodes": len(all_jobs),
        "done": total_done,
        "success": total_succ,
        "success_rate_done": round(100.0 * total_succ / max(1, total_done), 2),
        "success_rate_over_all": round(100.0 * total_succ / max(1, len(all_jobs)), 2),
        "per_suite": per_suite,
        "per_task": per_task,
    }


def write_summary(out_root: Path, summary: dict) -> None:
    (out_root / "standard_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    lines = [
        "# LIBERO standard evaluation (40 tasks x 50 init states)",
        "",
        f"Updated: {summary['updated_at']}",
        f"Progress: {summary['done']}/{summary['num_episodes']} episodes, "
        f"success {summary['success']} ({summary['success_rate_done']}% of done, "
        f"{summary['success_rate_over_all']}% of all)",
        "",
        "| Suite | Success | Done | Rate (done) | Rate (all) |",
        "|---|---|---|---|---|",
    ]
    for suite in SUITES:
        x = summary["per_suite"][suite]
        lines.append(f"| {suite} | {x['success']}/{x['done']} | {x['done']}/{x['total']} | {x['rate']}% | {x['success_rate_over_all']}% |")
    lines += ["", "| Suite | Task | Success | Avg steps | Avg turns | Avg wall |", "|---|---|---|---|---|---|"]
    for k in [f"{s}:{t}" for s in SUITES for t in range(10)]:
        v = summary["per_task"][k]
        lines.append(f"| {v['suite']} | {v['task_id']} | {v['success']}/{v['done']} ({v['rate']}%) | {v['avg_steps']} | {v['avg_turns']} | {v['avg_wall_s']}s |")
    (out_root / "SUMMARY.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="runs_standard_40x50")
    ap.add_argument("--tasks", nargs="+", default=None,
                    help="Optional subset like libero_goal:0 libero_10:6")
    ap.add_argument("--init-start", type=int, default=0)
    ap.add_argument("--init-count", type=int, default=50)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-turns", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=1536)
    ap.add_argument("--timeout", type=int, default=240, help="per VLM request timeout")
    ap.add_argument("--subproc-timeout", type=int, default=1200)
    ap.add_argument("--force", action="store_true", help="re-run already finished episodes")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--quiet-progress", action="store_true")
    args = ap.parse_args()

    out_root = (HERE / args.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    inits = list(range(args.init_start, args.init_start + args.init_count))
    if args.tasks:
        specs = []
        for s in args.tasks:
            suite, tid = s.split(":")
            specs.append((suite, int(tid)))
    else:
        specs = [(s, t) for s in SUITES for t in range(10)]
    all_jobs = []
    for suite, tid in specs:
        cfg = TASK_CFG[suite][tid]
        for init_idx in inits:
            all_jobs.append(dict(suite=suite, tid=tid, init_idx=init_idx, cfg=cfg))

    if not os.environ.get("STRATA_API_KEY"):
        print("WARNING: STRATA_API_KEY is not set in environment; VLM calls will likely fail.", flush=True)

    pending = []
    for job in all_jobs:
        d = out_root / f"{job['suite']}_task{job['tid']}_init{job['init_idx']}"
        ep = episode_status(d)
        if args.force or ep is None:
            pending.append(job)
    print(f"Total episodes: {len(all_jobs)}, pending: {len(pending)}, workers: {args.workers}, out: {out_root}", flush=True)
    summary = build_summary(out_root, all_jobs, inits)
    write_summary(out_root, summary)
    if args.summary_only:
        print(json.dumps({k: summary[k] for k in ["done", "success", "success_rate_done", "success_rate_over_all", "per_suite"]}, ensure_ascii=False, indent=2))
        return 0

    lock = threading.Lock()
    done_pending = 0
    succ_pending = 0
    api_abort = False
    t_all = time.time()
    if pending:
        ex = ThreadPoolExecutor(max_workers=args.workers)
        futs = {ex.submit(run_one, job, out_root, args.max_turns, args.max_tokens, args.timeout, args.subproc_timeout): job for job in pending}
        try:
            for fut in as_completed(futs):
                job = futs[fut]
                try:
                    ep = fut.result()
                except Exception as e:  # noqa: BLE001
                    ep = {"success": False, "steps": None, "turns": None, "wall_s": None,
                          "error": f"driver exception: {type(e).__name__}: {e}"}
                if ep.get("_api_error"):
                    api_abort = True
                    print(
                        f"!! API ERROR at {job['suite']} t{job['tid']} init{job['init_idx']}: {ep.get('error')} "
                        f"-- ABORTING remaining queued episodes (resume after fixing endpoint)", flush=True,
                    )
                    for f in futs:
                        f.cancel()
                    break
                done_pending += 1
                if ep.get("success"):
                    succ_pending += 1
                elapsed = time.time() - t_all
                rate = done_pending / max(1e-9, elapsed)
                eta = (len(pending) - done_pending) / max(1e-9, rate)
                if not args.quiet_progress:
                    res = "SUCCESS" if ep.get("success") else "FAIL"
                    print(
                        f"[{done_pending}/{len(pending)}] {job['suite']} t{job['tid']} init{job['init_idx']} "
                        f"{res} steps={ep.get('steps')} turns={ep.get('turns')} wall={ep.get('wall_s')}s "
                        f"| pending_succ={succ_pending}/{done_pending} elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m",
                        flush=True,
                    )
                if done_pending % 5 == 0 or done_pending == len(pending):
                    s = build_summary(out_root, all_jobs, inits)
                    write_summary(out_root, s)
                    with open(out_root / "progress.jsonl", "a") as pf:
                        pf.write(json.dumps({
                            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "pending_done": done_pending, "pending_total": len(pending),
                            "elapsed_s": round(elapsed, 1),
                            "done": s["done"], "success": s["success"],
                            "rate_done": s["success_rate_done"],
                        }) + "\n")
        finally:
            ex.shutdown(wait=True, cancel_futures=True)
    summary = build_summary(out_root, all_jobs, inits)
    write_summary(out_root, summary)
    print(f"\nFINAL: {summary['success']}/{summary['done']} = {summary['success_rate_done']}% "
          f"({summary['success']}/{summary['num_episodes']} = {summary['success_rate_over_all']}% of all)", flush=True)
    for suite in SUITES:
        x = summary["per_suite"][suite]
        print(f"  {suite}: {x['success']}/{x['done']} = {x['rate']}%", flush=True)
    if api_abort:
        print("ABORTED due to API connection error; completed valid episodes are saved.", flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
