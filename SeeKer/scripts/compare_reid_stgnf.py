"""Compare ReID tracking vs STG-NF PoseFlow tracked_person JSON."""
import json
import os
import sys

clips = ["01_0129", "01_0014", "08_0158"]
root = "data/ShanghaiTech"

for clip in clips:
    reid_path = f"{root}/pose_reid_tracked/test/{clip}_alphapose-results-reid-tracked.json"
    stg_path = f"{root}/pose/test/{clip}_alphapose_tracked_person.json"
    with open(reid_path) as f:
        reid = json.load(f)
    with open(stg_path) as f:
        stg = json.load(f)

    reid_ids = {d["person_id"] for d in reid}
    stg_ids = {int(k) for k in stg.keys()}

    # STG-NF frame counts per person
    stg_counts = {int(k): len(v) for k, v in stg.items()}
    from collections import defaultdict

    reid_counts = defaultdict(int)
    for d in reid:
        reid_counts[d["person_id"]] += 1

    print(f"\n=== {clip} ===")
    print(f"ReID person IDs: {len(reid_ids)}  |  STG-NF person IDs: {len(stg_ids)}")
    print(f"ReID detections: {len(reid)}  |  STG-NF detections: {sum(stg_counts.values())}")
    print("STG-NF per-person frame counts:", dict(sorted(stg_counts.items())))
    print("ReID per-person det counts:", dict(sorted(reid_counts.items())))

    # Short-lived ReID IDs (<=3 detections) — likely ID fragmentation
    short = [pid for pid, c in reid_counts.items() if c <= 3]
    print(f"ReID short-lived IDs (<=3 dets): {len(short)} -> {short}")
