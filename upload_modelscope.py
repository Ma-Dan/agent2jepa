#!/usr/bin/env python3
"""Upload agent2jepa distilled LIBERO training data to ModelScope dataset.

Reads token from env MS_TOKEN or --token (never hardcoded). Usage:
    MS_TOKEN=... python upload_modelscope.py --repo-id CandyMa/agent2jepa-Qwen4-35B-A3B \
        --folder /tmp/ms_stage --readme /tmp/ms_stage/README.md
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from modelscope.hub.api import HubApi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="CandyMa/agent2jepa-Qwen4-35B-A3B")
    ap.add_argument("--folder", default="/tmp/ms_stage")
    ap.add_argument("--readme", default="/tmp/ms_stage/README.md")
    ap.add_argument("--token", default=None)
    ap.add_argument("--skip-folder", action="store_true", help="only login + README + description")
    args = ap.parse_args()

    token = args.token or os.environ.get("MS_TOKEN")
    if not token:
        print("NO TOKEN: set MS_TOKEN or pass --token")
        return 1

    api = HubApi()
    api.login(token)
    print("login ok", flush=True)

    desc = (
        "LIBERO 蒸馏训练数据集：由 agent2jepa（https://github.com/Ma-Dan/agent2jepa）的 "
        "VLM 智能体在 LIBERO 仿真中采集的 1173 条成功演示轨迹（40 任务，open_solved_jepa HDF5 格式），"
        "另含可复现回放的逐步动作。详见仓库 README。"
    )
    try:
        u = api.update_dataset(
            args.repo_id,
            description=desc,
            license="Apache License 2.0",
            chinese_name="agent2jepa-Qwen4-35B-A3B LIBERO 蒸馏数据",
        )
        print("update_dataset:", u, flush=True)
    except Exception as e:  # noqa: BLE001
        print("update_dataset err:", type(e).__name__, str(e)[:300], flush=True)

    r = api.upload_file(
        repo_id=args.repo_id,
        path_or_fileobj=str(Path(args.readme).resolve()),
        path_in_repo="README.md",
        repo_type="dataset",
        commit_message="Add README with data source and GitHub link",
    )
    print("upload_file README:", r, flush=True)

    if (not args.skip_folder) and args.folder and Path(args.folder).is_dir():
        r2 = api.upload_folder(
            repo_id=args.repo_id,
            repo_type="dataset",
            folder_path=str(Path(args.folder).resolve()),
            path_in_repo="",
            commit_message="Upload distilled LIBERO training data (HDF5 + replay actions + summary)",
        )
        print("upload_folder:", r2, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
