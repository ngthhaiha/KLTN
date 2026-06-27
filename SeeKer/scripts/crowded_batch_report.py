"""Batch compare ReID vs STG-NF for crowded clips."""
import json
import os
from collections import defaultdict

clips = [
    "08_0058", "08_0159", "02_0164", "10_0038", "08_0077",
    "10_0074", "01_0052", "10_0042", "08_0156", "02_0128",
]
root = "data/ShanghaiTech"

print(f"{'clip':<10} {'max_ppl':>7} {'reid_ids':>8} {'stgnf_ids':>9} {'short_reid':>10} {'iou_sw%':>8}")
print("-" * 60)

import sys
sys.path.insert(0, "scripts")
from analyze_id_switches import analyze as iou_analyze
from reid_tracker import box_xywh_to_xyxy, image_id_to_frame_idx
import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_rate(path):
    with open(path) as f:
        data = json.load(f)
    by_frame = defaultdict(list)
    for d in data:
        by_frame[image_id_to_frame_idx(d["image_id"])].append(d)
    frames = sorted(by_frame)
    switches = matched = 0
    for i in range(1, len(frames)):
        prev, curr = by_frame[frames[i - 1]], by_frame[frames[i]]
        n, m = len(prev), len(curr)
        if not n or not m:
            continue
        cost = np.ones((n, m))
        for pi, p in enumerate(prev):
            pb = box_xywh_to_xyxy(p["box"])
            for ci, c in enumerate(curr):
                cb = box_xywh_to_xyxy(c["box"])
                x1, y1 = max(pb[0], cb[0]), max(pb[1], cb[1])
                x2, y2 = min(pb[2], cb[2]), min(pb[3], cb[3])
                inter = max(0, x2 - x1) * max(0, y2 - y1)
                union = (pb[2]-pb[0])*(pb[3]-pb[1]) + (cb[2]-cb[0])*(cb[3]-cb[1]) - inter
                cost[pi, ci] = 1 - (inter / union if union > 0 else 0)
        ri, ci = linear_sum_assignment(cost)
        for pi, cj in zip(ri, ci):
            if cost[pi, cj] >= 0.5:
                continue
            matched += 1
            if prev[pi]["person_id"] != curr[cj]["person_id"]:
                switches += 1
    return 100 * switches / matched if matched else 0


for clip in clips:
    reid_path = f"{root}/pose_reid_tracked/test/{clip}_alphapose-results-reid-tracked.json"
    stg_path = f"{root}/pose/test/{clip}_alphapose_tracked_person.json"
    orig_path = f"{root}/pose/test/{clip}_alphapose-results.json"

    with open(reid_path) as f:
        reid = json.load(f)
    with open(stg_path) as f:
        stg = json.load(f)
    with open(orig_path) as f:
        orig = json.load(f)

    from collections import Counter
    per_frame = Counter()
    for d in orig:
        per_frame[d["image_id"]] += 1
    max_ppl = max(per_frame.values())

    reid_counts = defaultdict(int)
    for d in reid:
        reid_counts[d["person_id"]] += 1
    short = sum(1 for c in reid_counts.values() if c <= 3)
    sw = iou_rate(reid_path)

    print(
        f"{clip:<10} {max_ppl:>7} {len(reid_counts):>8} {len(stg):>9} {short:>10} {sw:>7.1f}%"
    )
