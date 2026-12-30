#!/usr/bin/env python3
"""Continuous idle-run queue executor for loss-term tmux.

Reads `runs/idle_queue.json`, picks the first `pending` entry (skipping completed
ones), ensures HDD symlinks exist under `/mnt/depo1/ai-playground/runs/`, executes
the training command in the foreground so live logs stream in `loss-term`, prunes
redundant periodic `ckpt_XXXXXX.pt` snapshots on completion (keeping best `ckpt.pt`,
`metrics.jsonl`, `summary.json`, and `sample.txt`), rebuilds `play.tunapro.xyz`, and
loops until the queue is empty or interrupted.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUEUE_PATH = ROOT / "runs" / "idle_queue.json"
HDD_RUNS = Path("/mnt/depo1/ai-playground/runs")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_queue() -> list[dict]:
    if not QUEUE_PATH.exists():
        return []
    return json.loads(QUEUE_PATH.read_text(encoding="utf-8"))


def save_queue(items: list[dict]) -> None:
    tmp = QUEUE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")
    tmp.replace(QUEUE_PATH)


def ensure_hdd_run_dir(run_dir_rel: str) -> Path:
    local_link = ROOT / run_dir_rel
    if local_link.exists() or local_link.is_symlink():
        local_link.mkdir(parents=True, exist_ok=True)
        return local_link
    local_link.parent.mkdir(parents=True, exist_ok=True)
    if str(local_link.parent.resolve()).startswith(str(HDD_RUNS.resolve())):
        local_link.mkdir(parents=True, exist_ok=True)
        return local_link
    rel = Path(run_dir_rel)
    if rel.parts and rel.parts[0] == "runs":
        rel = Path(*rel.parts[1:])
    hdd_target = HDD_RUNS / rel
    hdd_target.mkdir(parents=True, exist_ok=True)
    local_link.symlink_to(hdd_target)
    return local_link


def prune_intermediate_snapshots(run_dir: Path) -> None:
    """After a run finishes cleanly with summary.json + ckpt.pt, remove intermediate snapshots."""
    if not (run_dir / "summary.json").exists() or not (run_dir / "ckpt.pt").exists():
        return
    for snap in sorted(run_dir.glob("ckpt_[0-9]*.pt")):
        try:
            snap.unlink()
            print(f"[idle-runner] pruned intermediate snapshot {snap.name}")
        except OSError:
            pass


def rebuild_site() -> None:
    try:
        subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "site/build.py")], cwd=ROOT, check=False)
    except Exception as exc:
        print(f"[idle-runner] site rebuild warning: {exc}")


def main() -> int:
    env = os.environ.copy()
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", "/mnt/depo1/ai-playground/.inductor_cache")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

    print(f"[idle-runner] started at {utc_now()} | queue={QUEUE_PATH}")
    while True:
        queue = load_queue()
        next_idx = None
        for i, item in enumerate(queue):
            status = item.get("status", "pending")
            run_dir = ROOT / item["run_dir"]
            if status == "pending":
                if (run_dir / "summary.json").exists():
                    item["status"] = "done"
                    item["finished_at"] = utc_now()
                    save_queue(queue)
                    continue
                next_idx = i
                break

        if next_idx is None:
            print(f"[idle-runner] no pending runs left at {utc_now()}. Exiting cleanly.")
            return 0

        item = queue[next_idx]
        run_id = item["id"]
        run_dir = ensure_hdd_run_dir(item["run_dir"])
        cmd = item["cmd"]

        # Reload fresh queue before mutating status in case external edits added items
        queue = load_queue()
        for q in queue:
            if q["id"] == run_id:
                q["status"] = "running"
                q["started_at"] = utc_now()
        save_queue(queue)

        print(f"\n{'=' * 72}")
        print(f"[idle-runner] LAUNCHING {run_id} ({utc_now()})")
        print(f"[idle-runner] CMD: {' '.join(cmd)}")
        print(f"{'=' * 72}\n", flush=True)

        t0 = time.time()
        try:
            proc = subprocess.run(cmd, cwd=ROOT, env=env)
            rc = proc.returncode
        except KeyboardInterrupt:
            print(f"\n[idle-runner] interrupted by user during {run_id}; marking paused.")
            queue = load_queue()
            for q in queue:
                if q["id"] == run_id:
                    q["status"] = "paused"
                    q["paused_at"] = utc_now()
            save_queue(queue)
            return 130

        dt = time.time() - t0
        summary_ok = (run_dir / "summary.json").exists()
        queue = load_queue()
        for q in queue:
            if q["id"] == run_id:
                q["returncode"] = rc
                q["elapsed_sec"] = round(dt, 1)
                q["finished_at"] = utc_now()
                if rc == 0 and summary_ok:
                    q["status"] = "done"
                else:
                    q["status"] = "failed"
        save_queue(queue)

        if rc == 0 and summary_ok:
            prune_intermediate_snapshots(run_dir)
            print(f"[idle-runner] COMPLETED {run_id} in {dt / 3600:.2f}h")
        else:
            print(f"[idle-runner] FAILED {run_id} (rc={rc}, summary={summary_ok}) after {dt:.1f}s")

        rebuild_site()
        time.sleep(2)


if __name__ == "__main__":
    sys.exit(main())
