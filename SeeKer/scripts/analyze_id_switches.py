"""IoU-based ID switch analysis between consecutive frames."""
import json
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, "scripts")
from reid_tracker import box_xywh_to_xyxy, image_id_to_frame_idx


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0


def analyze(path):
    with open(path) as f:
        data = json.load(f)
    by_frame = defaultdict(list)
    for d in data:
        by_frame[image_id_to_frame_idx(d["image_id"])].append(d)
    frames = sorted(by_frame)

    switches = 0
    matched_pairs = 0
    for i in range(1, len(frames)):
        prev = by_frame[frames[i - 1]]
        curr = by_frame[frames[i]]
        n, m = len(prev), len(curr)
        if n == 0 or m == 0:
            continue
        cost = np.ones((n, m))
        for pi, p in enumerate(prev):
            pb = box_xywh_to_xyxy(p["box"])
            for ci, c in enumerate(curr):
                cb = box_xywh_to_xyxy(c["box"])
                cost[pi, ci] = 1 - iou(pb, cb)
        ri, ci = linear_sum_assignment(cost)
        for pi, cj in zip(ri, ci):
            if cost[pi, cj] >= 0.5:
                continue
            matched_pairs += 1
            if prev[pi]["person_id"] != curr[cj]["person_id"]:
                switches += 1

    rate = switches / matched_pairs if matched_pairs else 0
    print(f"{path}")
    print(f"  IoU-matched pairs (consecutive frames): {matched_pairs}")
    print(f"  ID switches on matched pairs: {switches} ({100*rate:.1f}%)")


for clip in sys.argv[1:]:
    p = f"data/ShanghaiTech/pose_reid_tracked/test/{clip}_alphapose-results-reid-tracked.json"
    analyze(p)
