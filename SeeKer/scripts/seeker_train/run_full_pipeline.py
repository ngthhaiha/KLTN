#!/usr/bin/env python
"""Full pipeline: ReID track (osnet_x1_0) -> convert -> SeeKer train."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
VID_ROOT = Path(r"C:\Users\shion\Desktop\server\ShanghaiTech\ShangHaiTech")


def run(cmd: list[str], log_path: Path | None = None, cwd: Path | None = None) -> None:
    print(">>", " ".join(str(c) for c in cmd), flush=True)
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as logf:
            logf.write(f"\n>>> {' '.join(str(c) for c in cmd)}\n")
            proc = subprocess.run(
                cmd, cwd=str(cwd or REPO_ROOT), stdout=logf, stderr=subprocess.STDOUT
            )
    else:
        proc = subprocess.run(cmd, cwd=str(cwd or REPO_ROOT))
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def load_train_config(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "configs" / "seeker_train" / "v1_osnet_x1_0_reid_20ep.yaml"),
    )
    parser.add_argument("--skip-tracking", action="store_true")
    parser.add_argument("--skip-convert", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = load_train_config(cfg_path)
    version = cfg["version"]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = REPO_ROOT / cfg["paths"]["runs_dir"] / f"{version}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy(cfg_path, run_dir / "config.yaml")
    manifest = {
        "version": version,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": str(cfg_path.resolve()),
        "run_dir": str(run_dir.resolve()),
    }

    reid_cfg = REPO_ROOT / cfg["reid_tracking"]["config"]
    flat_base = REPO_ROOT / cfg["reid_tracking"]["tracked_flat_dir"]
    pose_train = REPO_ROOT / cfg["seeker_pose"]["train"]
    pose_test = REPO_ROOT / cfg["seeker_pose"]["test"]
    st = cfg["seeker_train"]

    pipeline_log = run_dir / "pipeline.log"

    # --- Step 1: ReID tracking (train + test) ---
    if not args.skip_tracking:
        for split in ("train", "test"):
            run(
                [
                    str(PYTHON), "scripts/run_reid_tracking.py",
                    "--config", str(reid_cfg),
                    "--split", split,
                    "--vid-root", str(VID_ROOT),
                    "--log-file", str(run_dir / f"tracking_{split}.log"),
                ],
                log_path=pipeline_log,
            )

    # --- Step 2: Convert to tracked_person.json ---
    if not args.skip_convert:
        for split in ("train", "test"):
            out_dir = pose_train if split == "train" else pose_test
            run(
                [
                    str(PYTHON), "scripts/reid_tracking/convert_to_tracked_person.py",
                    "--input-dir", str(flat_base / split),
                    "--output-dir", str(out_dir),
                ],
                log_path=pipeline_log,
            )

    # --- Step 3: SeeKer train ---
    train_log = run_dir / "train.log"
    if not args.skip_train:
        train_cmd = [
            str(PYTHON), "seeker.py",
            "--dataset", st["dataset"],
            "--pose_path_train", str(pose_train),
            "--pose_path_test", str(pose_test),
            "--epochs", str(st["epochs"]),
            "--model_lr", str(st["model_lr"]),
            "--batch_size", str(st["batch_size"]),
            "--seg_len", str(st["seg_len"]),
            "--seg_stride", str(st["seg_stride"]),
            "--model_optimizer", st["model_optimizer"],
            "--n_layers", str(st["n_layers"]),
            "--expansion_factor", str(st["expansion_factor"]),
            "--droppout", str(st["droppout"]),
            "--filter_conf", str(st["filter_conf"]),
            "--train_seg_conf_th", str(st["train_seg_conf_th"]),
            "--device", st["device"],
            "--num_workers", str(st["num_workers"]),
            "--seed", str(st["seed"]),
            "--exp_dir", str(REPO_ROOT / cfg["paths"]["exp_dir"]),
        ]
        run(train_cmd, log_path=train_log)

        # Find latest exp_dir checkpoint folder
        exp_root = REPO_ROOT / cfg["paths"]["exp_dir"] / st["dataset"]
        exp_dirs = sorted(exp_root.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if exp_dirs:
            latest_exp = exp_dirs[0]
            manifest["checkpoint_dir"] = str(latest_exp.resolve())
            ckpt_link = run_dir / "checkpoints"
            if ckpt_link.exists():
                if ckpt_link.is_symlink():
                    ckpt_link.unlink()
                elif ckpt_link.is_dir():
                    shutil.rmtree(ckpt_link)
            try:
                os.symlink(latest_exp, ckpt_link, target_is_directory=True)
            except OSError:
                shutil.copytree(latest_exp, ckpt_link, dirs_exist_ok=True)

    manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    with open(run_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"\n=== Pipeline done ===")
    print(f"Run dir : {run_dir}")
    if "checkpoint_dir" in manifest:
        print(f"Checkpoints: {manifest['checkpoint_dir']}")


if __name__ == "__main__":
    main()
