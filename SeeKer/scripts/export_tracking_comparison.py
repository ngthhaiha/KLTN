#!/usr/bin/env python
"""Export ReID vs STG-NF tracking quality comparison CSV."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)

from tracking_metrics import compute_metrics, stgnf_to_flat  # noqa: E402

CLIPS_13 = [
    "01_0129", "01_0014", "08_0158",
    "08_0058", "08_0159", "02_0164", "10_0038", "08_0077",
    "10_0074", "01_0052", "10_0042", "08_0156", "02_0128",
]


def load_reid_flat(clip: str, split: str, reid_dir: str | None = None) -> list:
    if reid_dir:
        base = reid_dir
    else:
        base = os.path.join(REPO_ROOT, "data", "ShanghaiTech", "pose_reid_tracked", split)
    path = os.path.join(base, f"{clip}_alphapose-results-reid-tracked.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_stgnf_flat(clip: str, split: str) -> list:
    path = os.path.join(
        REPO_ROOT, "data", "ShanghaiTech", "pose", split,
        f"{clip}_alphapose_tracked_person.json",
    )
    with open(path, "r", encoding="utf-8") as f:
        return stgnf_to_flat(json.load(f))


def build_rows(clips: list[str], split: str, reid_dir: str | None = None) -> list[dict]:
    rows = []
    for clip in clips:
        reid_dets = load_reid_flat(clip, split, reid_dir=reid_dir)
        stg_dets = load_stgnf_flat(clip, split)
        reid_m = compute_metrics(reid_dets, "ReID_OSNet_AIN_x1_0_multi_source")
        stg_m = compute_metrics(stg_dets, "STG-NF_PoseFlow")

        row = {
            "clip": clip,
            "max_people_per_frame": reid_m["max_people_per_frame"],
            "num_frames": reid_m["num_frames"],
            "num_detections": reid_m["num_detections"],
            # ReID
            "reid_num_person_ids": reid_m["num_person_ids"],
            "reid_short_lived_ids_le3": reid_m["short_lived_ids_le3"],
            "reid_id_switch_rate_pct": reid_m["id_switch_rate_pct"],
            "reid_broken_tracks_gap_ge5": reid_m["broken_tracks_gap_ge5"],
            "reid_avg_track_length": reid_m["avg_track_length"],
            "reid_median_track_length": reid_m["median_track_length"],
            # STG-NF
            "stgnf_num_person_ids": stg_m["num_person_ids"],
            "stgnf_short_lived_ids_le3": stg_m["short_lived_ids_le3"],
            "stgnf_id_switch_rate_pct": stg_m["id_switch_rate_pct"],
            "stgnf_broken_tracks_gap_ge5": stg_m["broken_tracks_gap_ge5"],
            "stgnf_avg_track_length": stg_m["avg_track_length"],
            "stgnf_median_track_length": stg_m["median_track_length"],
            # Comparison
            "id_count_delta_reid_minus_stgnf": reid_m["num_person_ids"] - stg_m["num_person_ids"],
            "id_fragmentation_ratio_reid_over_stgnf": round(
                reid_m["num_person_ids"] / stg_m["num_person_ids"], 3
            ) if stg_m["num_person_ids"] else None,
            "better_fewer_short_lived_ids": (
                "ReID" if reid_m["short_lived_ids_le3"] < stg_m["short_lived_ids_le3"]
                else "STG-NF" if stg_m["short_lived_ids_le3"] < reid_m["short_lived_ids_le3"]
                else "tie"
            ),
            "better_lower_id_switch_rate": (
                "ReID" if reid_m["id_switch_rate_pct"] < stg_m["id_switch_rate_pct"]
                else "STG-NF" if stg_m["id_switch_rate_pct"] < reid_m["id_switch_rate_pct"]
                else "tie"
            ),
            "better_fewer_broken_tracks": (
                "ReID" if reid_m["broken_tracks_gap_ge5"] < stg_m["broken_tracks_gap_ge5"]
                else "STG-NF" if stg_m["broken_tracks_gap_ge5"] < reid_m["broken_tracks_gap_ge5"]
                else "tie"
            ),
        }
        rows.append(row)
    return rows


def write_csv(rows: list[dict], output_path: str) -> None:
    if not rows:
        return
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Summary row
    summary_path = output_path.replace(".csv", "_summary.csv")
    n = len(rows)
    summary = {
        "metric": "mean_or_total",
        "clips_compared": n,
        "reid_mean_person_ids": round(sum(r["reid_num_person_ids"] for r in rows) / n, 2),
        "stgnf_mean_person_ids": round(sum(r["stgnf_num_person_ids"] for r in rows) / n, 2),
        "reid_mean_short_lived": round(sum(r["reid_short_lived_ids_le3"] for r in rows) / n, 2),
        "stgnf_mean_short_lived": round(sum(r["stgnf_short_lived_ids_le3"] for r in rows) / n, 2),
        "reid_mean_id_switch_pct": round(sum(r["reid_id_switch_rate_pct"] for r in rows) / n, 3),
        "stgnf_mean_id_switch_pct": round(sum(r["stgnf_id_switch_rate_pct"] for r in rows) / n, 3),
        "reid_total_broken_tracks": sum(r["reid_broken_tracks_gap_ge5"] for r in rows),
        "stgnf_total_broken_tracks": sum(r["stgnf_broken_tracks_gap_ge5"] for r in rows),
        "reid_wins_fewer_short_lived": sum(1 for r in rows if r["better_fewer_short_lived_ids"] == "ReID"),
        "stgnf_wins_fewer_short_lived": sum(1 for r in rows if r["better_fewer_short_lived_ids"] == "STG-NF"),
        "reid_wins_lower_switch": sum(1 for r in rows if r["better_lower_id_switch_rate"] == "ReID"),
        "stgnf_wins_lower_switch": sum(1 for r in rows if r["better_lower_id_switch_rate"] == "STG-NF"),
        "reid_wins_fewer_broken": sum(1 for r in rows if r["better_fewer_broken_tracks"] == "ReID"),
        "stgnf_wins_fewer_broken": sum(1 for r in rows if r["better_fewer_broken_tracks"] == "STG-NF"),
    }
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)
    print(f"Wrote summary: {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test")
    parser.add_argument(
        "--output",
        default=os.path.join(
            REPO_ROOT, "data", "ShanghaiTech", "pose", "test",
            "tracking_comparison_reid_vs_stgnf.csv",
        ),
    )
    parser.add_argument("--clips", nargs="*", default=CLIPS_13)
    parser.add_argument(
        "--reid-dir",
        type=str,
        default=None,
        help="Directory with *_reid-tracked.json (default: pose_reid_tracked/{split})",
    )
    args = parser.parse_args()

    rows = build_rows(args.clips, args.split, reid_dir=args.reid_dir)
    write_csv(rows, args.output)
    print(f"Wrote {len(rows)} rows -> {args.output}")


if __name__ == "__main__":
    main()
