#!/usr/bin/env python3
"""Portable hybrid trainer for Kaggle, Google Colab, and Local GPUs.

Automatically:
1. Pulls the latest checkpoint from Git (if --git-sync is enabled).
2. Detects available GPUs/VRAM to pick safe num_envs and GPU IDs.
3. Resumes training from checkpoints/<task_slug>/latest_model.pt if present.
4. Periodically mirrors the latest checkpoint + policy.onnx into checkpoints/
   and pushes them to Git so sessions can move freely across Kaggle/Colab/Local.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

TASK_META = {
    "Unitree-G1-Flat": {
        "slug": "g1_flat",
        "experiment": "g1_velocity",
        "deploy_onnx": REPO_ROOT
        / "deploy/robots/g1/config/policy/velocity/v0/exported/policy.onnx",
    },
    "Unitree-G1-Rough": {
        "slug": "g1_rough",
        "experiment": "g1_velocity",
        "deploy_onnx": REPO_ROOT
        / "deploy/robots/g1/config/policy/velocity/v0/exported/policy.onnx",
    },
    "Unitree-G1-Drummer": {
        "slug": "g1_drummer",
        "experiment": "g1_drummer",
        "deploy_onnx": REPO_ROOT
        / "deploy/robots/g1/config/policy/drummer/v0/exported/policy.onnx",
    },
}

MODEL_RE = re.compile(r"^model_(\d+)\.pt$")


def detect_gpu_profile() -> tuple[list[int], int]:
    """Return (gpu_ids, recommended_num_envs) based on available CUDA VRAM."""
    try:
        import torch

        if not torch.cuda.is_available():
            return [], 128
        count = torch.cuda.device_count()
        vrams_gb = [
            torch.cuda.get_device_properties(i).total_memory / (1024**3)
            for i in range(count)
        ]
    except Exception:
        return [0], 512

    min_vram = min(vrams_gb)
    if count >= 2 and min_vram >= 12.0:
        return list(range(count)), 2048
    if vrams_gb[0] >= 20.0:
        return [0], 4096
    if vrams_gb[0] >= 12.0:
        return [0], 2048
    if vrams_gb[0] >= 5.5:
        return [0], 512
    return [0], 256


def run_cmd(cmd: list[str], check: bool = False) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=REPO_ROOT, text=True, check=check)


def git_pull() -> None:
    print("[hybrid] Syncing from remote (git pull --rebase)...", flush=True)
    res = subprocess.run(
        ["git", "pull", "--rebase", "--autostash"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
    )
    if res.returncode != 0:
        print(f"[hybrid] Warning: git pull failed:\n{res.stderr}", flush=True)
    else:
        print(res.stdout.strip() or "[hybrid] Already up to date.", flush=True)


def git_push(checkpoint_dir: Path, message: str) -> None:
    rel_dir = checkpoint_dir.relative_to(REPO_ROOT)
    subprocess.run(["git", "add", str(rel_dir)], cwd=REPO_ROOT, check=False)
    status = subprocess.run(
        ["git", "status", "--porcelain", str(rel_dir)],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
    )
    if not status.stdout.strip():
        return
    subprocess.run(["git", "commit", "-m", message], cwd=REPO_ROOT, check=False)
    res = subprocess.run(
        ["git", "push"], cwd=REPO_ROOT, text=True, capture_output=True
    )
    if res.returncode != 0:
        # Retry once with rebase in case another machine pushed earlier.
        subprocess.run(
            ["git", "pull", "--rebase", "--autostash"],
            cwd=REPO_ROOT,
            check=False,
        )
        res = subprocess.run(
            ["git", "push"], cwd=REPO_ROOT, text=True, capture_output=True
        )
    if res.returncode == 0:
        print(f"[hybrid] Pushed checkpoint to Git: {message}", flush=True)
    else:
        print(f"[hybrid] Warning: git push failed:\n{res.stderr}", flush=True)


def find_latest_model(run_dir: Path) -> tuple[int, Path] | None:
    best: tuple[int, Path] | None = None
    if not run_dir.is_dir():
        return None
    for p in run_dir.iterdir():
        m = MODEL_RE.match(p.name)
        if m:
            it = int(m.group(1))
            if best is None or it > best[0]:
                best = (it, p)
    return best


def find_newest_run_dir(exp_root: Path, since_ts: float) -> Path | None:
    if not exp_root.is_dir():
        return None
    candidates = [
        d
        for d in exp_root.iterdir()
        if d.is_dir() and d.name != "hybrid_seed" and d.stat().st_mtime >= since_ts - 2.0
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda d: d.stat().st_mtime)


def sync_run_to_checkpoint_dir(
    run_dir: Path,
    checkpoint_dir: Path,
    task: str,
    deploy_onnx_path: Path | None,
    last_synced_iter: int,
    do_git_sync: bool,
) -> int:
    latest = find_latest_model(run_dir)
    if latest is None:
        return last_synced_iter
    iteration, model_path = latest
    if iteration <= last_synced_iter:
        return last_synced_iter

    # Give runner a moment to finish writing model_<N>.pt and policy.onnx.
    time.sleep(1.0)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(model_path, checkpoint_dir / "latest_model.pt")
    onnx_src = run_dir / "policy.onnx"
    if onnx_src.is_file():
        shutil.copy2(onnx_src, checkpoint_dir / "policy.onnx")
        if deploy_onnx_path is not None:
            deploy_onnx_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(onnx_src, deploy_onnx_path)

    params_src = run_dir / "params"
    params_dst = checkpoint_dir / "params"
    if params_src.is_dir():
        if params_dst.exists():
            shutil.rmtree(params_dst)
        shutil.copytree(params_src, params_dst)

    meta = {
        "task": task,
        "iteration": iteration,
        "source_run": run_dir.name,
        "source_file": model_path.name,
        "host": socket.gethostname(),
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    (checkpoint_dir / "state.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[hybrid] Saved iter {iteration} -> {checkpoint_dir.relative_to(REPO_ROOT)}",
        flush=True,
    )

    if do_git_sync:
        git_push(checkpoint_dir, f"checkpoint: {task} iter {iteration}")

    return iteration


def prepare_resume_seed(
    exp_root: Path, checkpoint_dir: Path
) -> tuple[bool, int]:
    latest_pt = checkpoint_dir / "latest_model.pt"
    if not latest_pt.is_file():
        return False, 0

    current_iter = 0
    state_file = checkpoint_dir / "state.json"
    if state_file.is_file():
        try:
            current_iter = int(json.loads(state_file.read_text()).get("iteration", 0))
        except Exception:
            current_iter = 0

    seed_dir = exp_root / "hybrid_seed"
    seed_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(latest_pt, seed_dir / "latest_model.pt")
    params_src = checkpoint_dir / "params"
    if params_src.is_dir():
        params_dst = seed_dir / "params"
        if params_dst.exists():
            shutil.rmtree(params_dst)
        shutil.copytree(params_src, params_dst)
    return True, current_iter


def main() -> int:
    parser = argparse.ArgumentParser(description="Hybrid Kaggle/Colab/Local RL trainer.")
    parser.add_argument(
        "--task",
        default="Unitree-G1-Flat",
        choices=sorted(TASK_META.keys()),
        help="Training task ID.",
    )
    parser.add_argument(
        "--target-iterations",
        type=int,
        default=5000,
        help="Total cumulative training iterations desired across all machines.",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=100,
        help="Checkpoint save interval (iterations).",
    )
    parser.add_argument(
        "--num-envs",
        type=int,
        default=None,
        help="Override auto-detected parallel environments.",
    )
    parser.add_argument(
        "--gpu-ids",
        type=str,
        default=None,
        help="Override auto-detected GPU IDs, e.g. '[0]' or '[0, 1]'.",
    )
    parser.add_argument(
        "--sync-interval-s",
        type=int,
        default=180,
        help="How often (seconds) to sync new checkpoints to checkpoints/ (and Git).",
    )
    parser.add_argument(
        "--git-sync",
        action="store_true",
        help="Pull checkpoints before training and push new checkpoints to Git.",
    )
    args, extra_args = parser.parse_known_args()

    meta = TASK_META[args.task]
    checkpoint_dir = REPO_ROOT / "checkpoints" / meta["slug"]
    exp_root = REPO_ROOT / "logs" / "rsl_rl" / meta["experiment"]

    if args.git_sync:
        git_pull()

    has_ckpt, current_iter = prepare_resume_seed(exp_root, checkpoint_dir)
    remaining = args.target_iterations - current_iter
    if has_ckpt and remaining <= 0:
        print(
            f"[hybrid] Already at iteration {current_iter} >= target {args.target_iterations}. Nothing to do."
        )
        return 0

    auto_gpus, auto_envs = detect_gpu_profile()
    num_envs = args.num_envs or auto_envs
    gpu_ids_arg = args.gpu_ids or (str(auto_gpus) if auto_gpus else "None")

    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "train.py"),
        args.task,
        f"--env.scene.num-envs={num_envs}",
        f"--agent.max-iterations={remaining if has_ckpt else args.target_iterations}",
        f"--agent.save-interval={args.save_interval}",
        f"--gpu-ids={gpu_ids_arg}",
    ]
    if has_ckpt:
        cmd.extend(
            [
                "--agent.resume=True",
                "--agent.load-run=hybrid_seed",
                "--agent.load-checkpoint=latest_model.pt",
            ]
        )
    cmd.extend(extra_args)

    print(
        f"[hybrid] Host={socket.gethostname()} | GPUs={gpu_ids_arg} | num_envs={num_envs} | "
        f"resume={has_ckpt} (iter {current_iter} -> {args.target_iterations})",
        flush=True,
    )
    print(f"[hybrid] Running: {' '.join(cmd)}", flush=True)

    start_ts = time.time()
    proc = subprocess.Popen(cmd, cwd=REPO_ROOT)

    stop_event = threading.Event()
    last_synced = current_iter if has_ckpt else -1
    sync_lock = threading.Lock()

    def watcher() -> None:
        nonlocal last_synced
        while not stop_event.wait(args.sync_interval_s):
            with sync_lock:
                run_dir = find_newest_run_dir(exp_root, start_ts)
                if run_dir is not None:
                    last_synced = sync_run_to_checkpoint_dir(
                        run_dir,
                        checkpoint_dir,
                        args.task,
                        meta["deploy_onnx"],
                        last_synced,
                        args.git_sync,
                    )

    thread = threading.Thread(target=watcher, daemon=True)
    thread.start()

    try:
        rc = proc.wait()
    except KeyboardInterrupt:
        print("\n[hybrid] Interrupted! Forwarding SIGINT and syncing latest checkpoint...", flush=True)
        proc.terminate()
        rc = proc.wait()
    finally:
        stop_event.set()
        thread.join(timeout=5.0)
        with sync_lock:
            run_dir = find_newest_run_dir(exp_root, start_ts)
            if run_dir is not None:
                sync_run_to_checkpoint_dir(
                    run_dir,
                    checkpoint_dir,
                    args.task,
                    meta["deploy_onnx"],
                    last_synced,
                    args.git_sync,
                )

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
