#!/usr/bin/env python
"""Visualize BoT-SORT tracked JSON (frame_id / bbox xyxy / keypoints nested)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from reid_tracker import DEFAULT_VID_ROOT, FrameSource, resolve_frame_source  # noqa: E402
from visualize_reid_tracking import (  # noqa: E402
    PALETTE,
    analyze_tracking,
    color_for_id,
    draw_skeleton,
)


def group_botsort_by_frame(records: List[dict]) -> Dict[int, List[dict]]:
    grouped: Dict[int, List[dict]] = defaultdict(list)
    for rec in records:
        grouped[rec["frame_id"]].append(rec)
    return dict(grouped)


def records_for_metrics(records: List[dict]) -> List[dict]:
    """Adapt BoT-SORT output to analyze_tracking() (needs image_id, box xywh, person_id)."""
    adapted = []
    for rec in records:
        x1, y1, x2, y2 = rec["bbox"]
        flat_kpts = [c for pt in rec["keypoints"] for c in pt]
        adapted.append(
            {
                "image_id": f"{rec['frame_id']:03d}.jpg",
                "person_id": rec["person_id"],
                "box": [x1, y1, x2 - x1, y2 - y1],
                "keypoints": flat_kpts,
            }
        )
    return adapted


def render_video(
    tracked_path: str,
    split: str,
    alphapose_path: str,
    output_path: str,
    vid_root: str = DEFAULT_VID_ROOT,
    max_frames: int = 0,
    fps: int = 10,
) -> None:
    with open(tracked_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    grouped = group_botsort_by_frame(records)
    frame_indices = sorted(grouped.keys())
    if max_frames > 0:
        frame_indices = frame_indices[:max_frames]

    frame_source = resolve_frame_source(alphapose_path, split, vid_root=vid_root)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    writer = None
    try:
        for fi in frame_indices:
            frame = frame_source.get_frame(fi).copy()
            for rec in grouped[fi]:
                pid = rec["person_id"]
                color = color_for_id(pid)
                x1, y1, x2, y2 = map(int, rec["bbox"])
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                flat_kpts = [c for pt in rec["keypoints"] for c in pt]
                draw_skeleton(frame, flat_kpts, color)
                cv2.putText(
                    frame,
                    f"ID:{pid}",
                    (x1, max(y1 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(
                    output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
                )
            writer.write(frame)
    finally:
        frame_source.close()
        if writer is not None:
            writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize BoT-SORT tracking output")
    parser.add_argument("--tracked-json", required=True)
    parser.add_argument("--alphapose-json", required=True)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--output-video", required=True)
    parser.add_argument("--vid-root", default=DEFAULT_VID_ROOT)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--metrics-json", default=None)
    args = parser.parse_args()

    with open(args.tracked_json, "r", encoding="utf-8") as f:
        records = json.load(f)

    metrics = analyze_tracking(records_for_metrics(records))
    print(json.dumps(metrics, indent=2))

    if args.metrics_json:
        os.makedirs(os.path.dirname(args.metrics_json) or ".", exist_ok=True)
        with open(args.metrics_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

    render_video(
        args.tracked_json,
        args.split,
        args.alphapose_json,
        args.output_video,
        vid_root=args.vid_root,
        max_frames=args.max_frames,
        fps=args.fps,
    )
    print(f"Wrote video: {args.output_video}")


if __name__ == "__main__":
    main()
