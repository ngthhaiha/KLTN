#!/usr/bin/env python
"""Visualize STG-NF PoseFlow tracked_person.json on original video frames."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Tuple

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from reid_tracker import DEFAULT_VID_ROOT, resolve_frame_source  # noqa: E402
from tracking_metrics import group_by_frame, stgnf_to_flat  # noqa: E402
from visualize_reid_tracking import PALETTE, draw_skeleton  # noqa: E402


def color_for_id(person_id: int) -> Tuple[int, int, int]:
    return PALETTE[(person_id - 1) % len(PALETTE)]


def bbox_from_keypoints(keypoints: List[float]) -> Tuple[int, int, int, int]:
    pts = np.array(keypoints, dtype=np.float32).reshape(-1, 3)
    valid = pts[pts[:, 2] > 0.1]
    if len(valid) == 0:
        return 0, 0, 0, 0
    x1, y1 = int(valid[:, 0].min()), int(valid[:, 1].min())
    x2, y2 = int(valid[:, 0].max()), int(valid[:, 1].max())
    return x1, y1, x2, y2


def render_stgnf_video(
    tracked_person_path: str,
    split: str,
    output_path: str,
    vid_root: str = DEFAULT_VID_ROOT,
    fps: int = 10,
) -> None:
    with open(tracked_person_path, "r", encoding="utf-8") as f:
        clip_dict = json.load(f)

    detections = stgnf_to_flat(clip_dict)
    grouped = group_by_frame(detections)
    frame_indices = sorted(grouped.keys())

    clip = os.path.basename(tracked_person_path).replace(
        "_alphapose_tracked_person.json", ""
    )
    alphapose_path = os.path.join(
        REPO_ROOT, "data", "ShanghaiTech", "pose", split,
        f"{clip}_alphapose-results.json",
    )
    frame_source = resolve_frame_source(alphapose_path, split, vid_root=vid_root)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    writer = None
    try:
        for fi in frame_indices:
            frame = frame_source.get_frame(fi).copy()
            for det in grouped[fi]:
                pid = int(det["person_id"])
                color = color_for_id(pid)
                x1, y1, x2, y2 = bbox_from_keypoints(det["keypoints"])
                if x2 > x1 and y2 > y1:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    label_y = max(y1 - 5, 12)
                else:
                    label_y = 12
                draw_skeleton(frame, det["keypoints"], color)
                cv2.putText(
                    frame,
                    f"ID:{pid}",
                    (x1 if x2 > x1 else 10, label_y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )
            if writer is None:
                h, w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
            writer.write(frame)
    finally:
        frame_source.close()
        if writer is not None:
            writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize STG-NF PoseFlow tracking")
    parser.add_argument("--tracked-json", required=True)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--output-video", required=True)
    parser.add_argument("--vid-root", default=DEFAULT_VID_ROOT)
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()

    render_stgnf_video(
        args.tracked_json,
        args.split,
        args.output_video,
        vid_root=args.vid_root,
        fps=args.fps,
    )
    print(f"Wrote video: {args.output_video}")


if __name__ == "__main__":
    main()
