#!/usr/bin/env python
"""Convert flat *_alphapose-results-reid-tracked.json to SeeKer tracked_person format."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR.parent))

from reid_tracker import image_id_to_frame_idx  # noqa: E402


def flat_to_tracked_person(detections: list) -> dict:
    """STG-NF / SeeKer nested format: {person_id: {frame_id: {keypoints, scores}}}."""
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for det in detections:
        pid = str(int(det["person_id"]))
        fid = f"{image_id_to_frame_idx(det['image_id']):04d}"
        out[pid][fid] = {
            "keypoints": det["keypoints"],
            "scores": det.get("score", 0.0),
        }
    return {k: dict(v) for k, v in sorted(out.items(), key=lambda x: int(x[0]))}


def convert_file(input_path: str, output_path: str) -> dict:
    with open(input_path, "r", encoding="utf-8") as f:
        detections = json.load(f)
    tracked = flat_to_tracked_person(detections)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(tracked, f)
    return {
        "input": input_path,
        "output": output_path,
        "persons": len(tracked),
        "detections": len(detections),
    }


def clip_name_from_reid(path: str) -> str:
    base = os.path.basename(path)
    return base.replace("_alphapose-results-reid-tracked.json", "")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True, help="Dir with *_reid-tracked.json")
    parser.add_argument("--output-dir", required=True, help="Dir for *_tracked_person.json")
    parser.add_argument("--files", nargs="*", default=None)
    args = parser.parse_args()

    if args.files:
        inputs = [os.path.abspath(p) for p in args.files]
    else:
        pattern = os.path.join(args.input_dir, "*_alphapose-results-reid-tracked.json")
        inputs = sorted(glob.glob(pattern))

    os.makedirs(args.output_dir, exist_ok=True)
    stats = []
    for inp in inputs:
        clip = clip_name_from_reid(inp)
        out = os.path.join(args.output_dir, f"{clip}_alphapose_tracked_person.json")
        stats.append(convert_file(inp, out))

    summary = {"converted": len(stats), "output_dir": args.output_dir, "files": stats}
    summary_path = os.path.join(args.output_dir, "_convert_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Converted {len(stats)} files -> {args.output_dir}")


if __name__ == "__main__":
    main()
