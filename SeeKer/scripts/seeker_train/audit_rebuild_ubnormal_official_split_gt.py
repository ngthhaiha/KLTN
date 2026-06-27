#!/usr/bin/env python3
"""Audit and rebuild UBnormal split/GT files for SeeKer.

Official UBnormal frame-level convention:
- 1 = abnormal frame
- 0 = normal frame

SeeKer loads these files with np.load, so this script writes NumPy binary
arrays even though the filenames end with *_tracks.txt.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np


SPLIT_FILES = {
    "train": ["normal_training_video_names.txt"],
    "abnormal_train": ["abnormal_training_video_names.txt"],
    "validation": [
        "normal_validation_video_names.txt",
        "abnormal_validation_video_names.txt",
    ],
    "test": ["normal_test_video_names.txt", "abnormal_test_video_names.txt"],
}


def read_names(repo_scripts: Path, file_names: list[str]) -> list[str]:
    names: list[str] = []
    for file_name in file_names:
        split_file = repo_scripts / file_name
        names.extend(
            line.strip()
            for line in split_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    return names


def scene_id(video_name: str) -> str:
    return video_name.split("_")[2]


def frame_count(raw_root: Path, video_name: str) -> int:
    video_path = raw_root / f"Scene{scene_id(video_name)}" / f"{video_name}.mp4"
    cap = cv2.VideoCapture(str(video_path))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if count <= 0:
        raise RuntimeError(f"Cannot read frame count: {video_path}")
    return count


def build_official_gt(raw_root: Path, video_name: str) -> np.ndarray:
    gt = np.zeros(frame_count(raw_root, video_name), dtype=np.float32)
    if not video_name.startswith("abnormal_"):
        return gt

    tracks_path = (
        raw_root
        / f"Scene{scene_id(video_name)}"
        / f"{video_name}_annotations"
        / f"{video_name}_tracks.txt"
    )
    tracks = np.loadtxt(tracks_path, delimiter=",")
    if tracks.ndim == 1:
        tracks = [tracks]

    for track in tracks:
        start = max(int(float(track[1])), 0)
        end = min(int(float(track[2])), len(gt) - 1)
        if end >= start:
            gt[start : end + 1] = 1.0
    return gt


def save_npy_with_txt_name(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        np.save(f, arr)


def backup_gt(gt_root: Path) -> Path:
    backup_base = gt_root.parent / "gt_local_inverted_backup_before_official_fix"
    run_id = 1
    while True:
        backup_path = Path(f"{backup_base}_run{run_id:02d}")
        if not backup_path.exists():
            break
        run_id += 1
    shutil.copytree(gt_root, backup_path, symlinks=True)
    return backup_path


def write_official_gt(repo_scripts: Path, raw_root: Path, gt_root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for split, files in SPLIT_FILES.items():
        names = read_names(repo_scripts, files)
        counts[split] = len(names)
        for video_name in names:
            gt = build_official_gt(raw_root, video_name)
            gt_file = f"{video_name}_tracks.txt"
            if split == "test":
                save_npy_with_txt_name(gt_root / gt_file, gt)
                test_link = gt_root / "test" / gt_file
                test_link.parent.mkdir(parents=True, exist_ok=True)
                if not test_link.exists():
                    test_link.symlink_to(Path("..") / gt_file)
            else:
                save_npy_with_txt_name(gt_root / split / gt_file, gt)
    return counts


def pose_names(pose_root: Path, split: str) -> set[str]:
    split_dir = pose_root / split
    return {
        path.name.replace("_alphapose_tracked_person.json", "")
        for path in split_dir.glob("*_alphapose_tracked_person.json")
    }


def max_pose_frame(path: Path) -> int | None:
    data = json.loads(path.read_text(encoding="utf-8"))
    max_frame = -1
    for person in data.values():
        if isinstance(person, list):
            merged = {}
            for item in person:
                merged.update(item)
            person = merged
        for frame_key in person:
            max_frame = max(max_frame, int(frame_key))
    return None if max_frame < 0 else max_frame


def audit_split(repo_scripts: Path, pose_root: Path) -> list[str]:
    lines: list[str] = []
    for split, files in SPLIT_FILES.items():
        official = set(read_names(repo_scripts, files))
        local = pose_names(pose_root, split)
        lines.append(
            "POSE {split}: official={official_count} local={local_count} "
            "missing={missing} extra={extra}".format(
                split=split,
                official_count=len(official),
                local_count=len(local),
                missing=len(official - local),
                extra=len(local - official),
            )
        )
    return lines


def audit_gt(repo_scripts: Path, raw_root: Path, pose_root: Path, gt_root: Path) -> list[str]:
    lines: list[str] = []
    for split, files in SPLIT_FILES.items():
        names = read_names(repo_scripts, files)
        gt_dir = gt_root / "test" if split == "test" else gt_root / split
        missing = 0
        bad_load = 0
        mismatch = 0
        non_binary = 0
        short_vs_pose = 0

        for video_name in names:
            gt_path = gt_dir / f"{video_name}_tracks.txt"
            if not gt_path.exists():
                missing += 1
                continue
            try:
                gt = np.load(gt_path)
            except Exception:
                bad_load += 1
                continue
            values = set(np.unique(gt).astype(int).tolist())
            if not values <= {0, 1}:
                non_binary += 1
            expected = build_official_gt(raw_root, video_name)
            if len(gt) != len(expected) or not np.array_equal(
                gt.astype(int), expected.astype(int)
            ):
                mismatch += 1

            pose_path = pose_root / split / f"{video_name}_alphapose_tracked_person.json"
            if pose_path.exists():
                max_frame = max_pose_frame(pose_path)
                if max_frame is not None and max_frame >= len(gt):
                    short_vs_pose += 1

        lines.append(
            "GT {split}: official={official_count} missing={missing} "
            "bad_load={bad_load} mismatch={mismatch} non_binary={non_binary} "
            "short_vs_pose={short_vs_pose}".format(
                split=split,
                official_count=len(names),
                missing=missing,
                bad_load=bad_load,
                mismatch=mismatch,
                non_binary=non_binary,
                short_vs_pose=short_vs_pose,
            )
        )
    return lines


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--repo-scripts",
        type=Path,
        default=Path("external/UBnormal/scripts"),
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=Path("/home/imagenet/imagenet/UBnormal"),
    )
    parser.add_argument("--pose-root", type=Path, default=Path("data/UBnormal/pose"))
    parser.add_argument("--gt-root", type=Path, default=Path("data/UBnormal/gt"))
    parser.add_argument(
        "--write",
        action="store_true",
        help="Rebuild official GT files in-place after creating a backup.",
    )
    parser.add_argument(
        "--no-backup",
        action="store_true",
        help="Only valid with --write. Skip copying the old GT folder.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.write:
        if not args.no_backup:
            backup_path = backup_gt(args.gt_root)
            print(f"backup={backup_path}")
        counts = write_official_gt(args.repo_scripts, args.raw_root, args.gt_root)
        print("written=" + ", ".join(f"{k}:{v}" for k, v in counts.items()))

    print("Official convention: 1=abnormal, 0=normal")
    for line in audit_split(args.repo_scripts, args.pose_root):
        print(line)
    for line in audit_gt(args.repo_scripts, args.raw_root, args.pose_root, args.gt_root):
        print(line)


if __name__ == "__main__":
    main()
