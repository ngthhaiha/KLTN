#!/usr/bin/env python
"""Track + visualize + CSV for the 13-clip evaluation set (v2 osnet_ain_x1_0)."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
CONFIG = REPO_ROOT / "configs" / "reid_tracking" / "v2_osnet_ain_x1_0_multi_source.yaml"
VID_ROOT = Path(r"C:\Users\shion\Desktop\server\ShanghaiTech\ShangHaiTech")

CLIPS = [
    "01_0129", "01_0014", "08_0158",
    "08_0058", "08_0159", "02_0164", "10_0038", "08_0077",
    "10_0074", "01_0052", "10_0042", "08_0156", "02_0128",
]

REID_DIR = REPO_ROOT / "data" / "ShanghaiTech" / "pose_reid_tracked" / "v2_osnet_ain_x1_0_multi_source" / "test"
VIS_DIR = REID_DIR / "visualizations"
CSV_OUT = REPO_ROOT / "data" / "ShanghaiTech" / "pose" / "test" / "tracking_comparison_v2_ain_vs_stgnf.csv"


def run(cmd: list[str]) -> None:
    print(">>", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=str(REPO_ROOT))


def main() -> None:
    files = [
        str(REPO_ROOT / "data" / "ShanghaiTech" / "pose" / "test" / f"{c}_alphapose-results.json")
        for c in CLIPS
    ]

    run([
        str(PYTHON), "scripts/run_reid_tracking.py",
        "--config", str(CONFIG),
        "--split", "test",
        "--files", *files,
    ])

    VIS_DIR.mkdir(parents=True, exist_ok=True)
    for clip in CLIPS:
        tracked = REID_DIR / f"{clip}_alphapose-results-reid-tracked.json"
        mp4 = VIS_DIR / f"{clip}_reid_tracked.mp4"
        metrics = VIS_DIR / f"{clip}_metrics.json"
        run([
            str(PYTHON), "scripts/visualize_reid_tracking.py",
            "--tracked-json", str(tracked),
            "--split", "test",
            "--vid-root", str(VID_ROOT),
            "--output-video", str(mp4),
            "--metrics-json", str(metrics),
        ])

    run([
        str(PYTHON), "scripts/export_tracking_comparison.py",
        "--split", "test",
        "--reid-dir", str(REID_DIR),
        "--output", str(CSV_OUT),
        "--clips", *CLIPS,
    ])

    print("\n=== Done ===")
    print(f"Tracked JSON : {REID_DIR}")
    print(f"Videos       : {VIS_DIR}")
    print(f"CSV          : {CSV_OUT}")


if __name__ == "__main__":
    main()
