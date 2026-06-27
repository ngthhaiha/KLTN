#!/usr/bin/env python
"""Convert BoT-SORT flat JSON to SeeKer *_alphapose_tracked_person.json format."""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]


def nested_keypoints_to_flat(keypoints) -> list:
    if not keypoints:
        return []
    if isinstance(keypoints[0], (list, tuple)):
        return [float(c) for pt in keypoints for c in pt]
    return [float(c) for c in keypoints]


def botsort_records_to_tracked_person(records: list) -> dict:
    """{person_id: {frame_id: {keypoints, scores}}} — STG-NF / SeeKer format."""
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for rec in records:
        pid = str(int(rec["person_id"]))
        fid = f"{int(rec['frame_id']):04d}"
        flat_kpts = nested_keypoints_to_flat(rec["keypoints"])
        if len(flat_kpts) != 51:
            raise ValueError(
                f"person={pid} frame={fid}: expected 51 keypoint values, got {len(flat_kpts)}"
            )
        score = float(rec.get("keypoints_score", rec.get("scores", 1.0)))
        out[pid][fid] = {"keypoints": flat_kpts, "scores": score}
    return {k: dict(v) for k, v in sorted(out.items(), key=lambda x: int(x[0]))}


def clip_name_from_botsort(path: str) -> str:
    return Path(path).stem


def convert_file(input_path: str, output_path: str) -> dict:
    with open(input_path, "r", encoding="utf-8") as f:
        records = json.load(f)
    if isinstance(records, dict):
        raise ValueError(f"Expected flat BoT-SORT list, got dict: {input_path}")
    tracked = botsort_records_to_tracked_person(records)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(tracked, f)
    return {
        "input": input_path,
        "output": output_path,
        "persons": len(tracked),
        "records": len(records),
    }


def collect_inputs(input_dir: str, files: list[str] | None) -> list[str]:
    if files:
        return [os.path.abspath(p) for p in files]
    pattern = os.path.join(input_dir, "*.json")
    return sorted(
        p
        for p in glob.glob(pattern)
        if not os.path.basename(p).startswith("_")
        and "alphapose" not in os.path.basename(p)
        and "tracked" not in os.path.basename(p)
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True, help="Dir with BoT-SORT {clip}.json")
    parser.add_argument("--output-dir", required=True, help="Dir for *_alphapose_tracked_person.json")
    parser.add_argument("--files", nargs="*", default=None)
    args = parser.parse_args()

    inputs = collect_inputs(args.input_dir, args.files)
    if not inputs:
        raise SystemExit(f"No BoT-SORT JSON files found in {args.input_dir}")

    os.makedirs(args.output_dir, exist_ok=True)
    stats, errors = [], []
    for inp in inputs:
        clip = clip_name_from_botsort(inp)
        out = os.path.join(args.output_dir, f"{clip}_alphapose_tracked_person.json")
        try:
            stats.append(convert_file(inp, out))
        except Exception as exc:
            errors.append({"input": inp, "error": str(exc)})

    summary = {
        "converted": len(stats),
        "failed": len(errors),
        "output_dir": args.output_dir,
        "files": stats,
        "errors": errors,
    }
    summary_path = os.path.join(args.output_dir, "_convert_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Converted {len(stats)} files, {len(errors)} failed -> {args.output_dir}")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
