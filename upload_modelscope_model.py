#!/usr/bin/env python3
"""Upload retrained open_solved_jepa checkpoints + eval results to ModelScope model repo.

Token via env MS_TOKEN (never hardcoded):
    MS_TOKEN=... python upload_modelscope_model.py \
        --repo-id CandyMa/open_solved_jepa-agent2jepa-Qwen4-35B-A3B --folder /tmp/ms_model_stage
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from modelscope.hub.api import HubApi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="CandyMa/open_solved_jepa-agent2jepa-Qwen4-35B-A3B")
    ap.add_argument("--folder", default="/tmp/ms_model_stage")
    ap.add_argument("--token", default=None)
    args = ap.parse_args()

    token = args.token or os.environ.get("MS_TOKEN")
    if not token:
        print("NO TOKEN")
        return 1
    api = HubApi()
    api.login(token)
    print("login ok", flush=True)

    desc = (
        "open_solved_jepa 重训模型：主干 platonic_intact + visual_intact + frame_align + "
        "side-head，训练数据来自 https://github.com/Ma-Dan/agent2jepa（VLM 蒸馏的 1173 条 LIBERO 成功轨迹），"
        "含 40 任务 × 3 留出演示的闭环节评测结果。详见仓库 README。"
    )
    try:
        u = api.update_model(args.repo_id, description=desc, license="Apache License 2.0")
        print("update_model:", u, flush=True)
    except Exception as e:  # noqa: BLE001
        print("update_model err:", type(e).__name__, str(e)[:200], flush=True)

    r = api.upload_folder(
        repo_id=args.repo_id,
        repo_type="model",
        folder_path=str(Path(args.folder).resolve()),
        path_in_repo="",
        commit_message="Upload retrained checkpoints + closed-loop eval results (data from Ma-Dan/agent2jepa)",
    )
    print("upload_folder:", r, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
