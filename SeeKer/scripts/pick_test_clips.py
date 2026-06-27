"""Pick test clips with few vs many people per frame."""
import glob
import json
import os
from collections import defaultdict

files = sorted(glob.glob("data/ShanghaiTech/pose/test/*_alphapose-results.json"))
stats = []
for fp in files:
    with open(fp) as f:
        data = json.load(f)
    per_frame = defaultdict(int)
    for d in data:
        per_frame[d["image_id"]] += 1
    counts = list(per_frame.values())
    stats.append(
        {
            "file": os.path.basename(fp),
            "avg": sum(counts) / len(counts),
            "max": max(counts),
            "frames": len(counts),
        }
    )
stats.sort(key=lambda x: x["max"])
print("=== FEW PEOPLE ===")
for s in stats[:6]:
    print(f"{s['file']}: max={s['max']}, avg={s['avg']:.1f}")
print("=== MANY PEOPLE ===")
for s in stats[-6:]:
    print(f"{s['file']}: max={s['max']}, avg={s['avg']:.1f}")
