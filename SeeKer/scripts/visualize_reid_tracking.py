#!/usr/bin/env python
"""Visualize ReID tracking results and compute ID stability metrics."""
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

from reid_tracker import (  # noqa: E402
    DEFAULT_VID_ROOT,
    FrameSource,
    box_xywh_to_xyxy,
    clip_id_from_alphapose_path,
    image_id_to_frame_idx,
    resolve_frame_source,
)

# Distinct BGR colors for person IDs 1..20
PALETTE = [
    (0, 255, 0),
    (255, 0, 0),
    (0, 0, 255),
    (0, 255, 255),
    (255, 0, 255),
    (255, 255, 0),
    (128, 255, 0),
    (255, 128, 0),
    (0, 128, 255),
    (128, 0, 255),
    (255, 128, 128),
    (128, 255, 128),
    (128, 128, 255),
    (200, 200, 0),
    (0, 200, 200),
    (200, 0, 200),
    (100, 255, 100),
    (255, 100, 100),
    (100, 100, 255),
    (180, 180, 180),
]


def color_for_id(person_id: int) -> Tuple[int, int, int]:
    return PALETTE[(person_id - 1) % len(PALETTE)]


def group_by_frame(detections: List[dict]) -> Dict[int, List[dict]]:
    grouped: Dict[int, List[dict]] = defaultdict(list)
    for det in detections:
        grouped[image_id_to_frame_idx(det["image_id"])].append(det)
    return dict(grouped)


def analyze_tracking(detections: List[dict]) -> dict:
    """Compute ID stability metrics from tracked detections."""
    grouped = group_by_frame(detections)
    frame_indices = sorted(grouped.keys())

    # Per person: list of frame indices where seen
    person_frames: Dict[int, List[int]] = defaultdict(list)
    for fi in frame_indices:
        for det in grouped[fi]:
            person_frames[det["person_id"]].append(fi)

    # ID switches: when same spatial slot (by idx order) gets different person_id
    # between consecutive frames — proxy via Hungarian on box centers
    id_switches = 0
    broken_tracks = []
    prev_assignments: Dict[int, int] = {}  # det_slot -> person_id

    for i, fi in enumerate(frame_indices):
        dets = sorted(grouped[fi], key=lambda d: d.get("idx", 0))
        curr = {j: d["person_id"] for j, d in enumerate(dets)}
        if i > 0 and prev_assignments and len(dets) == len(prev_assignments):
            for slot in curr:
                if slot in prev_assignments and prev_assignments[slot] != curr[slot]:
                    id_switches += 1
        prev_assignments = curr

    for pid, frames in person_frames.items():
        frames_sorted = sorted(frames)
        if len(frames_sorted) < 2:
            continue
        gaps = []
        for a, b in zip(frames_sorted, frames_sorted[1:]):
            gap = b - a - 1
            if gap > 0:
                gaps.append(gap)
        if gaps:
            max_gap = max(gaps)
            if max_gap >= 5:
                broken_tracks.append(
                    {
                        "person_id": pid,
                        "num_gaps": len(gaps),
                        "max_gap_frames": max_gap,
                        "total_frames_seen": len(frames_sorted),
                        "span": frames_sorted[-1] - frames_sorted[0] + 1,
                    }
                )

    return {
        "num_detections": len(detections),
        "num_frames": len(frame_indices),
        "num_person_ids": len(person_frames),
        "person_frame_counts": {
            str(k): len(v) for k, v in sorted(person_frames.items())
        },
        "id_switches_by_idx_slot": id_switches,
        "broken_tracks_gap_ge_5": broken_tracks,
    }


def draw_skeleton(img: np.ndarray, keypoints: List[float], color: Tuple[int, int, int]) -> None:
    pts = np.array(keypoints).reshape(-1, 3)
    for x, y, conf in pts:
        if conf > 0.3:
            cv2.circle(img, (int(x), int(y)), 2, color, -1)
    # COCO-17 limbs (simplified)
    pairs = [
        (0, 1), (0, 2), (1, 3), (2, 4),  # head
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # arms
        (5, 11), (6, 12), (11, 12),  # torso
        (11, 13), (13, 15), (12, 14), (14, 16),  # legs
    ]
    for a, b in pairs:
        if pts[a, 2] > 0.3 and pts[b, 2] > 0.3:
            cv2.line(
                img,
                (int(pts[a, 0]), int(pts[a, 1])),
                (int(pts[b, 0]), int(pts[b, 1])),
                color,
                1,
            )


def render_video(
    tracked_path: str,
    split: str,
    output_path: str,
    vid_root: str = DEFAULT_VID_ROOT,
    max_frames: int = 0,
    fps: int = 10,
) -> None:
    with open(tracked_path, "r", encoding="utf-8") as f:
        detections = json.load(f)

    # Derive alphapose input path from tracked filename
    base = os.path.basename(tracked_path).replace(
        "-reid-tracked.json", ".json"
    )
    alphapose_path = os.path.join(
        REPO_ROOT, "data", "ShanghaiTech", "pose", split, base
    )
    frame_source = resolve_frame_source(alphapose_path, split, vid_root=vid_root)
    grouped = group_by_frame(detections)
    frame_indices = sorted(grouped.keys())
    if max_frames > 0:
        frame_indices = frame_indices[:max_frames]

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    writer = None
    try:
        for fi in frame_indices:
            frame = frame_source.get_frame(fi).copy()
            for det in grouped[fi]:
                pid = det["person_id"]
                color = color_for_id(pid)
                x1, y1, x2, y2 = map(int, box_xywh_to_xyxy(det["box"]))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                draw_skeleton(frame, det["keypoints"], color)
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
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
            writer.write(frame)
    finally:
        frame_source.close()
        if writer is not None:
            writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize ReID tracking")
    parser.add_argument("--tracked-json", required=True)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--output-video", required=True)
    parser.add_argument("--vid-root", default=DEFAULT_VID_ROOT)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--metrics-json", default=None)
    args = parser.parse_args()

    with open(args.tracked_json, "r", encoding="utf-8") as f:
        detections = json.load(f)

    metrics = analyze_tracking(detections)
    print(json.dumps(metrics, indent=2))

    if args.metrics_json:
        os.makedirs(os.path.dirname(args.metrics_json) or ".", exist_ok=True)
        with open(args.metrics_json, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

    render_video(
        args.tracked_json,
        args.split,
        args.output_video,
        vid_root=args.vid_root,
        max_frames=args.max_frames,
        fps=args.fps,
    )
    print(f"Wrote video: {args.output_video}")


if __name__ == "__main__":
    main()
