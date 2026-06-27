"""List top crowded test clips by max people per frame."""
import glob
import json
import os
from collections import defaultdict

exclude = set(os.environ.get("EXCLUDE", "").split(",")) - {""}
files = sorted(glob.glob("data/ShanghaiTech/pose/test/*_alphapose-results.json"))
stats = []
for fp in files:
    clip = os.path.basename(fp).replace("_alphapose-results.json", "")
    if clip in exclude:
        continue
    with open(fp) as f:
        data = json.load(f)
    per_frame = defaultdict(int)
    for d in data:
        per_frame[d["image_id"]] += 1
    counts = list(per_frame.values())
    stats.append((max(counts), sum(counts) / len(counts), clip))
stats.sort(reverse=True)
for mx, avg, clip in stats[:15]:
    print(f"{clip}\tmax={mx}\tavg={avg:.1f}")
