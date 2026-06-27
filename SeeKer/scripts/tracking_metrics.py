"""Shared tracking metrics and format conversion."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List

import numpy as np
from scipy.optimize import linear_sum_assignment


def box_xywh_to_xyxy(box: List[float]) -> np.ndarray:
    x, y, w, h = box
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def image_id_to_frame_idx(image_id: str) -> int:
    import os

    return int(os.path.splitext(image_id)[0])


def stgnf_to_flat(clip_dict: dict) -> List[dict]:
    """Convert STG-NF tracked_person JSON to flat detection list."""
    flat: List[dict] = []
    for pid_str, frames in clip_dict.items():
        pid = int(pid_str)
        for fid_str, frame in frames.items():
            fi = int(fid_str)
            kp = frame["keypoints"]
            pts = np.array(kp, dtype=np.float32).reshape(-1, 3)
            valid = pts[pts[:, 2] > 0.1]
            if len(valid) == 0:
                box = [0.0, 0.0, 0.0, 0.0]
            else:
                x1, y1 = valid[:, 0].min(), valid[:, 1].min()
                x2, y2 = valid[:, 0].max(), valid[:, 1].max()
                box = [float(x1), float(y1), float(x2 - x1), float(y2 - y1)]
            flat.append(
                {
                    "image_id": f"{fi:03d}.jpg",
                    "person_id": pid,
                    "track_id": pid,
                    "keypoints": kp,
                    "box": box,
                    "score": frame.get("scores", 0.0),
                }
            )
    return flat


def group_by_frame(detections: List[dict]) -> Dict[int, List[dict]]:
    grouped: Dict[int, List[dict]] = defaultdict(list)
    for det in detections:
        grouped[image_id_to_frame_idx(det["image_id"])].append(det)
    return dict(grouped)


def max_people_per_frame(detections: List[dict]) -> tuple[int, float]:
    per_frame = Counter()
    for d in detections:
        per_frame[d["image_id"]] += 1
    counts = list(per_frame.values())
    return max(counts), sum(counts) / len(counts)


def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def id_switch_rate_iou(detections: List[dict], iou_thresh: float = 0.5) -> tuple[int, int, float]:
    grouped = group_by_frame(detections)
    frames = sorted(grouped.keys())
    switches = matched = 0
    for i in range(1, len(frames)):
        prev, curr = grouped[frames[i - 1]], grouped[frames[i]]
        n, m = len(prev), len(curr)
        if not n or not m:
            continue
        cost = np.ones((n, m), dtype=np.float32)
        for pi, p in enumerate(prev):
            pb = box_xywh_to_xyxy(p["box"])
            for ci, c in enumerate(curr):
                cb = box_xywh_to_xyxy(c["box"])
                cost[pi, ci] = 1.0 - compute_iou(pb, cb)
        ri, ci = linear_sum_assignment(cost)
        for pi, cj in zip(ri, ci):
            if cost[pi, cj] >= (1.0 - iou_thresh):
                continue
            matched += 1
            if prev[pi]["person_id"] != curr[cj]["person_id"]:
                switches += 1
    rate = switches / matched if matched else 0.0
    return switches, matched, rate


def person_detection_counts(detections: List[dict]) -> Dict[int, int]:
    counts: Dict[int, int] = defaultdict(int)
    for d in detections:
        counts[int(d["person_id"])] += 1
    return dict(counts)


def short_lived_ids(detections: List[dict], max_dets: int = 3) -> int:
    counts = person_detection_counts(detections)
    return sum(1 for c in counts.values() if c <= max_dets)


def broken_tracks_count(detections: List[dict], min_gap: int = 5) -> int:
    grouped = group_by_frame(detections)
    person_frames: Dict[int, List[int]] = defaultdict(list)
    for fi, dets in grouped.items():
        for d in dets:
            person_frames[int(d["person_id"])].append(fi)

    broken = 0
    for frames in person_frames.values():
        frames_sorted = sorted(frames)
        if len(frames_sorted) < 2:
            continue
        for a, b in zip(frames_sorted, frames_sorted[1:]):
            if b - a - 1 >= min_gap:
                broken += 1
                break
    return broken


def track_length_stats(detections: List[dict]) -> tuple[float, float, int, int]:
    counts = person_detection_counts(detections)
    if not counts:
        return 0.0, 0.0, 0, 0
    lengths = list(counts.values())
    return float(np.mean(lengths)), float(np.median(lengths)), min(lengths), max(lengths)


def compute_metrics(detections: List[dict], tracker_name: str) -> dict:
    switches, matched, switch_rate = id_switch_rate_iou(detections)
    max_ppl, avg_ppl = max_people_per_frame(detections)
    grouped = group_by_frame(detections)
    avg_len, med_len, min_len, max_len = track_length_stats(detections)
    num_ids = len(person_detection_counts(detections))

    return {
        "tracker": tracker_name,
        "num_detections": len(detections),
        "num_frames": len(grouped),
        "max_people_per_frame": max_ppl,
        "avg_people_per_frame": round(avg_ppl, 2),
        "num_person_ids": num_ids,
        "short_lived_ids_le3": short_lived_ids(detections),
        "id_switches_iou": switches,
        "iou_matched_pairs": matched,
        "id_switch_rate_pct": round(100 * switch_rate, 2),
        "broken_tracks_gap_ge5": broken_tracks_count(detections),
        "avg_track_length": round(avg_len, 1),
        "median_track_length": round(med_len, 1),
        "min_track_length": min_len,
        "max_track_length": max_len,
    }
