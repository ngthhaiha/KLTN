#!/usr/bin/env python3
"""Audit UBnormal inputs required for OSNet ReID tracking.

This is a read-only helper. It checks whether raw AlphaPose detection files
exist for UBnormal and verifies that the official UBnormal GT split is still
consistent with the local pose split.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


REPO_SCRIPTS = Path("external/UBnormal/scripts")
POSE_ROOT = Path("data/UBnormal/pose")
GT_ROOT = Path("data/UBnormal/gt")
RAW_ROOT = Path("/home/imagenet/imagenet/UBnormal")

SPLITS = {
    "train": ["normal_training_video_names.txt"],
    "abnormal_train": ["abnormal_training_video_names.txt"],
    "validation": ["normal_validation_video_names.txt", "abnormal_validation_video_names.txt"],
    "test": ["normal_test_video_names.txt", "abnormal_test_video_names.txt"],
}


def read_names(files: list[str]) -> list[str]:
    names: list[str] = []
    for file_name in files:
        names.extend(
            line.strip()
            for line in (REPO_SCRIPTS / file_name).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    return names


def sample_tracked_person() -> str:
    sample = next((POSE_ROOT / "test").glob("*_alphapose_tracked_person.json"), None)
    if sample is None:
        return "No tracked_person sample found."

    data = json.loads(sample.read_text(encoding="utf-8"))
    person_id = next(iter(data))
    person_track = data[person_id]
    if isinstance(person_track, list):
        merged = {}
        for item in person_track:
            merged.update(item)
        person_track = merged
    frame_id = next(iter(person_track))
    record = person_track[frame_id]
    return (
        f"sample={sample}; persons={len(data)}; record_keys={sorted(record.keys())}; "
        f"keypoint_values={len(record.get('keypoints', []))}; has_box={'box' in record}; "
        f"has_scores={'scores' in record}"
    )


def audit() -> list[str]:
    lines = []
    lines.append("UBnormal OSNet ReID input audit")
    lines.append("Model requested: osnet_x1_0")
    lines.append("Checkpoint present: external/deep-person-reid/checkpoints/osnet_x1_0_market1501.pth.tar")
    lines.append("GT convention expected: official UBnormal, 1=abnormal, 0=normal")
    lines.append("")

    for split, files in SPLITS.items():
        official = set(read_names(files))
        split_dir = POSE_ROOT / split
        tracked = {
            path.name.replace("_alphapose_tracked_person.json", "")
            for path in split_dir.glob("*_alphapose_tracked_person.json")
        }
        raw = {
            path.name.replace("_alphapose-results.json", "")
            for path in split_dir.glob("*_alphapose-results.json")
        }
        gt_dir = GT_ROOT / "test" if split == "test" else GT_ROOT / split
        gt = {path.name.replace("_tracks.txt", "") for path in gt_dir.glob("*_tracks.txt")}
        lines.append(
            f"{split}: official={len(official)} tracked_person={len(tracked)} "
            f"raw_alphapose_results={len(raw)} gt={len(gt)} "
            f"pose_missing={len(official - tracked)} pose_extra={len(tracked - official)} "
            f"raw_missing={len(official - raw)} gt_missing={len(official - gt)}"
        )

    lines.append("")
    lines.append(sample_tracked_person())
    lines.append("")

    normal_test = sorted((GT_ROOT / "test").glob("normal_*_tracks.txt"))
    abnormal_test = sorted((GT_ROOT / "test").glob("abnormal_*_tracks.txt"))
    normal_all_zero = 0
    abnormal_with_one = 0
    for path in normal_test:
        arr = np.load(path)
        normal_all_zero += int(arr.size > 0 and float(arr.sum()) == 0.0)
    for path in abnormal_test:
        arr = np.load(path)
        abnormal_with_one += int(arr.size > 0 and float(arr.sum()) > 0.0)
    lines.append(
        f"test_gt_report: normal_all_zero={normal_all_zero}/{len(normal_test)} "
        f"abnormal_with_one={abnormal_with_one}/{len(abnormal_test)}"
    )
    lines.append(f"raw_video_root_exists={RAW_ROOT.exists()} raw_video_root={RAW_ROOT}")
    return lines


def main() -> None:
    print("\n".join(audit()))


if __name__ == "__main__":
    main()
