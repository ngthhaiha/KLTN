"""Temporary script to inspect alphapose-results.json structure."""
import json
from pathlib import Path
from collections import Counter

sample = Path("data/ShanghaiTech/pose/test/01_0014_alphapose-results.json")
with open(sample) as f:
    data = json.load(f)

print("=== Top-level type:", type(data).__name__)
if isinstance(data, dict):
    print("Top-level keys:", list(data.keys()))
elif isinstance(data, list):
    print("List length:", len(data))
    item = data[0]
    print("First item keys:", list(item.keys()))
    print("First item sample:")
    print(json.dumps(item, indent=2)[:3000])

    all_keys = Counter()
    for d in data[:50]:
        all_keys.update(d.keys())
    print("\nKeys in first 50 items:", dict(all_keys))

    for name in ["keypoints", "pose_keypoints_2d", "kp", "keypoint"]:
        if name in item:
            kp = item[name]
            print(f"\n{name}: type={type(kp).__name__}, len={len(kp)}")
            print(f"  first 12 values: {kp[:12]}")

    frame_fields = [
        k for k in item.keys()
        if any(x in k.lower() for x in ["frame", "img", "image", "idx"])
    ]
    print("\nFrame/image related fields:", frame_fields)
    for k in frame_fields:
        vals = [d[k] for d in data[:5]]
        print(f"  {k}: {vals}")

    bbox_fields = [k for k in item.keys() if "box" in k.lower() or "bbox" in k.lower()]
    print("\nBBox related fields:", bbox_fields)
    for k in bbox_fields:
        print(f"  {k} example: {item[k]}")

    id_fields = [k for k in item.keys() if "id" in k.lower() or "track" in k.lower()]
    print("\nID related fields:", id_fields)
    for k in id_fields:
        unique = len({d[k] for d in data})
        print(f"  {k}: unique values={unique}, sample={list({d[k] for d in data[:10]})}")

    frames = set()
    for d in data:
        for k in ["image_id", "img_id", "frame_id", "idx", "image_idx"]:
            if k in d:
                frames.add(d[k])
                break
    print(f"\nUnique frame identifiers: {len(frames)}")
    print(f"Sample frames: {sorted(frames)[:10]}")
    print(f"Total detections: {len(data)}")

    # per-frame detection count
    from collections import defaultdict
    per_frame = defaultdict(int)
    for d in data:
        for k in ["image_id", "img_id", "frame_id", "idx", "image_idx"]:
            if k in d:
                per_frame[d[k]] += 1
                break
    counts = list(per_frame.values())
    print(f"Detections per frame: min={min(counts)}, max={max(counts)}, avg={sum(counts)/len(counts):.1f}")
