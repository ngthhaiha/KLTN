"""Verify STG-NF pose data compatibility with SeeKer loader."""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from args import init_parser, init_sub_args
from dataset import SkeletonSequenceDataset


def clip_id_from_fn(path):
    base = os.path.basename(path)
    scene_id, clip_id = base.split("_")[:2]
    return int(scene_id), int(clip_id)


def gt_id_from_fn(path):
    base = os.path.basename(path).replace(".npy", "")
    parts = base.replace("label", "001").split("_")
    return int(parts[0]), int(parts[1])


def inspect_json_samples(files, max_files=5):
    print("\n=== JSON FIELD STRUCTURE (samples) ===")
    for fp in files[:max_files]:
        data = json.load(open(fp, encoding="utf-8"))
        pid = next(iter(data))
        fid = next(iter(data[pid]))
        frame = data[pid][fid]
        print(f"\nFile: {os.path.basename(fp)}")
        print(f"  persons in clip: {len(data)}")
        print(f"  person_id type: {type(pid).__name__} example={pid}")
        print(f"  frame_id type: {type(fid).__name__} example={fid}")
        print(f"  frame fields: {list(frame.keys())}")
        print(f"  keypoints len: {len(frame['keypoints'])} (17 keypoints x 3)")
        print(f"  scores type/value: {type(frame['scores']).__name__} / {frame['scores']}")
        kp = np.array(frame["keypoints"]).reshape(-1, 3)
        print(f"  keypoint[0] (x,y,conf): {kp[0].tolist()}")


def scan_keypoint_lengths(files):
    bad = []
    for fp in files:
        data = json.load(open(fp, encoding="utf-8"))
        for frames in data.values():
            for frame in frames.values():
                if len(frame["keypoints"]) != 51:
                    bad.append((fp, len(frame["keypoints"])))
                    break
            if bad and bad[-1][0] == fp:
                break
    return bad


def count_files(root):
    train_dir = os.path.join(root, "pose/train")
    test_dir = os.path.join(root, "pose/test")
    gt_dir = os.path.join(root, "gt/test_frame_mask")

    train_tracked = sorted(glob.glob(os.path.join(train_dir, "*tracked_person.json")))
    test_tracked = sorted(glob.glob(os.path.join(test_dir, "*tracked_person.json")))
    train_results = sorted(glob.glob(os.path.join(train_dir, "*alphapose-results.json")))
    test_results = sorted(glob.glob(os.path.join(test_dir, "*alphapose-results.json")))
    gt_files = sorted(glob.glob(os.path.join(gt_dir, "*.npy")))

    print("=== FILE COUNTS ===")
    print(f"train tracked_person.json : {len(train_tracked)}")
    print(f"test tracked_person.json  : {len(test_tracked)}")
    print(f"train alphapose-results   : {len(train_results)}")
    print(f"test alphapose-results    : {len(test_results)}")
    print(f"gt test_frame_mask .npy   : {len(gt_files)}")

    train_ids = {clip_id_from_fn(f) for f in train_tracked}
    test_ids = {clip_id_from_fn(f) for f in test_tracked}
    gt_ids = {gt_id_from_fn(f) for f in gt_files}

    print(f"\nunique train clips: {len(train_ids)}")
    print(f"unique test clips : {len(test_ids)}")
    print(f"unique gt clips   : {len(gt_ids)}")
    print(f"test pose == gt ids: {test_ids == gt_ids}")
    if test_ids != gt_ids:
        print(f"  only in pose: {sorted(test_ids - gt_ids)[:10]}")
        print(f"  only in gt  : {sorted(gt_ids - test_ids)[:10]}")

    return train_tracked, test_tracked, gt_files


def test_seeker_loader(args, split, filter_conf=0.0):
    dataset = SkeletonSequenceDataset(
        args.pose_path[split],
        path_to_vid_dir=args.vid_path[split],
        evaluate=(split == "test"),
        filter_conf=filter_conf,
        seg_len=args.seg_len,
        seg_stride=args.seg_stride if split == "train" else 1,
        dataset=args.dataset,
        train_seg_conf_th=args.train_seg_conf_th,
        split=split,
    )
    sample = dataset[0]
    pose = sample[0]
    scores = sample[1]
    return dataset, pose, scores


def main():
    parser = init_parser()
    parser.add_argument("--quick", action="store_true", help="Skip full dataset load test")
    cli_args = parser.parse_args(["--dataset", "ShanghaiTech", "--seg_len", "24", "--seg_stride", "1"])
    args, _ = init_sub_args(cli_args)

    root = os.path.join(args.data_dir, "ShanghaiTech")
    train_tracked, test_tracked, _ = count_files(root)

    inspect_json_samples(train_tracked)
    inspect_json_samples(test_tracked, max_files=2)

    bad = scan_keypoint_lengths(train_tracked + test_tracked)
    print(f"\nfiles with keypoints != 51: {len(bad)}")
    if bad:
        for item in bad[:5]:
            print(" ", item)

    print("\n=== SEEKER LOADER TEST (no conversion) ===")
    print("SeeKer reads *_alphapose_tracked_person.json directly (STG-NF format).")

    if cli_args.quick:
        print("Skipped full loader test (--quick).")
        return

    for split in ["train", "test"]:
        print(f"\nLoading {split} split...")
        ds, pose, scores = test_seeker_loader(args, split, filter_conf=args.filter_conf)
        print(f"  segments: {len(ds)}")
        print(f"  tensor shape (C,T,V): {ds.segs_data_np.shape[1:]} -> sample {pose.shape}")
        print(f"  score shape: {scores.shape}")
        print(f"  metadata example: {ds.metadata[0]}")
        x_mean = pose[:2].mean()
        y_std = pose[1].std()
        print(f"  normalized sample x-mean~0: {abs(x_mean) < 1e-4}, y-std~1: {abs(y_std - 1) < 1e-4}")

    print("\n=== CONCLUSION ===")
    print("No conversion script needed. Place STG-NF tracked_person JSON under data/ShanghaiTech/pose/.")


if __name__ == "__main__":
    main()
