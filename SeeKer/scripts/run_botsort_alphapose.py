#!/usr/bin/env python
"""Feed AlphaPose detections into BoT-SORT-ReID (MOT20-SBS-S50) for ShanghaiTech."""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import sys
import time
from argparse import Namespace
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
BOTSORT_ROOT = REPO_ROOT / "external" / "BoT-SORT"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(BOTSORT_ROOT))

from reid_tracker import (  # noqa: E402
    DEFAULT_VID_ROOT,
    FrameSource,
    box_xywh_to_xyxy,
    compute_iou,
    group_detections_by_frame,
    image_id_to_frame_idx,
    resolve_frame_source,
)
from tracker.bot_sort import BoTSORT  # noqa: E402

DEFAULT_REID_CONFIG = BOTSORT_ROOT / "fast_reid" / "configs" / "MOT20" / "sbs_S50.yml"
DEFAULT_REID_WEIGHTS = BOTSORT_ROOT / "pretrained" / "mot20_sbs_S50.pth"

# AlphaPose pose scores are not detector confidences (~0.6–3.2). Map to [0, 1] for BoT-SORT.
SCORE_SCALE = 3.5
SCORE_FLOOR = 0.15

# Tracker defaults from prompt (initial assumptions, may need tuning).
TRACKER_DEFAULTS = {
    "track_high_thresh": 0.5,
    "track_low_thresh": 0.1,
    "new_track_thresh": 0.6,
    "track_buffer": 30,
    "match_thresh": 0.8,
    "proximity_thresh": 0.5,
    "appearance_thresh": 0.25,
    "frame_rate": 25,
    "mot20": True,
    "cmc_method": "none",
    "device": "cuda",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="BoT-SORT-ReID tracking on AlphaPose JSON")
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--input-dir", type=str, default=None)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Default: data/ShanghaiTech/pose_reid_tracked/{split}/",
    )
    parser.add_argument("--vid-root", type=str, default=DEFAULT_VID_ROOT)
    parser.add_argument("--files", nargs="*", default=None)
    parser.add_argument("--reid-config", type=str, default=str(DEFAULT_REID_CONFIG))
    parser.add_argument("--reid-weights", type=str, default=str(DEFAULT_REID_WEIGHTS))
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--iou-match-thresh", type=float, default=0.9)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--log-file", type=str, default=None)
    for key, val in TRACKER_DEFAULTS.items():
        if key in ("mot20", "cmc_method", "device", "frame_rate"):
            continue
        parser.add_argument(f"--{key.replace('_', '-')}", type=type(val), default=val)
    return parser.parse_args()


def normalize_det_score(raw_score: float) -> float:
    return float(np.clip(raw_score / SCORE_SCALE, SCORE_FLOOR, 1.0))


def flat_keypoints_to_nested(flat: List[float]) -> List[List[float]]:
    pts = np.asarray(flat, dtype=np.float32).reshape(-1, 3)
    return pts.tolist()


def mean_keypoint_conf(flat: List[float]) -> float:
    pts = np.asarray(flat, dtype=np.float32).reshape(-1, 3)
    return float(np.mean(pts[:, 2]))


def build_tracker_args(args: argparse.Namespace) -> Namespace:
    return Namespace(
        track_high_thresh=args.track_high_thresh,
        track_low_thresh=args.track_low_thresh,
        new_track_thresh=args.new_track_thresh,
        track_buffer=args.track_buffer,
        match_thresh=args.match_thresh,
        proximity_thresh=args.proximity_thresh,
        appearance_thresh=args.appearance_thresh,
        with_reid=True,
        mot20=TRACKER_DEFAULTS["mot20"],
        cmc_method=TRACKER_DEFAULTS["cmc_method"],
        name="shanghai",
        ablation=False,
        fast_reid_config=args.reid_config,
        fast_reid_weights=args.reid_weights,
        device=args.device,
    )


def match_tracks_to_detections(
    tracks,
    det_boxes_xyxy: List[np.ndarray],
    iou_thresh: float,
) -> Dict[int, int]:
    """Map detection index -> track_id via IoU on tlbr vs original boxes."""
    assignment: Dict[int, int] = {}
    used_tracks = set()
    for di, det_box in enumerate(det_boxes_xyxy):
        best_iou, best_tid = 0.0, None
        for track in tracks:
            if track.track_id in used_tracks:
                continue
            iou = compute_iou(det_box, track.tlbr.astype(np.float32))
            if iou > best_iou:
                best_iou, best_tid = iou, track.track_id
        if best_tid is not None and best_iou >= iou_thresh:
            assignment[di] = best_tid
            used_tracks.add(best_tid)
    return assignment


def clip_stem_from_path(path: str) -> str:
    base = os.path.basename(path).replace("_alphapose-results.json", "")
    return base


def track_alphapose_file(
    input_path: str,
    output_path: str,
    split: str,
    tracker: BoTSORT,
    frame_source: Optional[FrameSource] = None,
    vid_root: str = DEFAULT_VID_ROOT,
    iou_match_thresh: float = 0.9,
) -> dict:
    with open(input_path, "r", encoding="utf-8") as f:
        detections = json.load(f)

    grouped = group_detections_by_frame(detections)
    frame_indices = sorted(grouped.keys())
    own_source = frame_source is None
    if own_source:
        frame_source = resolve_frame_source(input_path, split, vid_root=vid_root)

    output: List[dict] = []
    unmatched_total = 0

    try:
        for frame_idx in frame_indices:
            frame_dets = grouped[frame_idx]
            frame_bgr = frame_source.get_frame(frame_idx)
            det_boxes_xyxy = [box_xywh_to_xyxy(d["box"]) for d in frame_dets]
            det_scores = [normalize_det_score(d.get("score", 1.0)) for d in frame_dets]

            if det_boxes_xyxy:
                dets = np.column_stack(
                    [
                        np.stack(det_boxes_xyxy),
                        np.asarray(det_scores, dtype=np.float32),
                    ]
                )
            else:
                dets = np.empty((0, 5), dtype=np.float32)

            online_targets = tracker.update(dets, frame_bgr)
            assignment = match_tracks_to_detections(
                online_targets, det_boxes_xyxy, iou_match_thresh
            )

            for di, det in enumerate(frame_dets):
                person_id = assignment.get(di)
                if person_id is None:
                    unmatched_total += 1
                    continue
                kpts = det["keypoints"]
                output.append(
                    {
                        "frame_id": frame_idx,
                        "person_id": int(person_id),
                        "bbox": det_boxes_xyxy[di].tolist(),
                        "keypoints": flat_keypoints_to_nested(kpts),
                        "keypoints_score": mean_keypoint_conf(kpts),
                    }
                )
    finally:
        if own_source:
            frame_source.close()

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f)

    unique_ids = {r["person_id"] for r in output}
    return {
        "input": input_path,
        "output": output_path,
        "num_records": len(output),
        "num_frames": len(frame_indices),
        "num_person_ids": len(unique_ids),
        "unmatched_detections": unmatched_total,
    }


def reset_tracker(tracker: BoTSORT) -> None:
    from tracker.basetrack import BaseTrack

    tracker.tracked_stracks = []
    tracker.lost_stracks = []
    tracker.removed_stracks = []
    tracker.frame_id = 0
    BaseTrack.clear_count()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or os.path.join(
        REPO_ROOT, "data", "ShanghaiTech", "pose_reid_tracked", args.split
    )
    os.makedirs(output_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            *(
                [logging.FileHandler(args.log_file, encoding="utf-8")]
                if args.log_file
                else []
            ),
        ],
    )

    if not os.path.isfile(args.reid_weights):
        logging.error("ReID weights not found: %s", args.reid_weights)
        raise SystemExit(1)

    if args.files:
        input_files = [os.path.abspath(p) for p in args.files]
    else:
        input_dir = args.input_dir or os.path.join(
            REPO_ROOT, "data", "ShanghaiTech", "pose", args.split
        )
        input_files = sorted(glob.glob(os.path.join(input_dir, "*_alphapose-results.json")))

    if not input_files:
        raise SystemExit("No input files found.")

    logging.info("BoT-SORT-ReID MOT20-SBS-S50 | split=%s | files=%d", args.split, len(input_files))
    logging.info("Config: %s", json.dumps(TRACKER_DEFAULTS | {
        "track_high_thresh": args.track_high_thresh,
        "track_low_thresh": args.track_low_thresh,
        "new_track_thresh": args.new_track_thresh,
        "track_buffer": args.track_buffer,
        "match_thresh": args.match_thresh,
        "score_norm": f"clip(score/{SCORE_SCALE}, {SCORE_FLOOR}, 1.0)",
        "reid_config": args.reid_config,
        "reid_weights": args.reid_weights,
    }, indent=2))

    tracker = BoTSORT(build_tracker_args(args), frame_rate=TRACKER_DEFAULTS["frame_rate"])
    t0 = time.time()
    stats, errors = [], []

    for input_path in input_files:
        stem = clip_stem_from_path(input_path)
        out_path = os.path.join(output_dir, f"{stem}.json")
        if args.skip_existing and os.path.isfile(out_path):
            continue
        try:
            reset_tracker(tracker)
            st = track_alphapose_file(
                input_path=input_path,
                output_path=out_path,
                split=args.split,
                tracker=tracker,
                vid_root=args.vid_root,
                iou_match_thresh=args.iou_match_thresh,
            )
            stats.append(st)
            logging.info(
                "%s: %d IDs, %d frames, %d records, %d unmatched",
                stem,
                st["num_person_ids"],
                st["num_frames"],
                st["num_records"],
                st["unmatched_detections"],
            )
        except Exception as exc:
            logging.exception("Failed %s: %s", input_path, exc)
            errors.append({"input": input_path, "error": str(exc)})

    elapsed = time.time() - t0
    summary = {
        "tracker": "BoT-SORT-ReID",
        "reid_model": "MOT20-SBS-S50",
        "split": args.split,
        "processed": len(stats),
        "failed": len(errors),
        "elapsed_sec": round(elapsed, 2),
        "output_dir": output_dir,
        "assumptions": {
            "score_normalization": f"clip(alphapose_score/{SCORE_SCALE}, {SCORE_FLOOR}, 1.0)",
            "bbox_format_input": "[x, y, w, h] from AlphaPose field 'box'",
            "cmc_method": "none (no GMC files for ShanghaiTech)",
            "frame_rate": TRACKER_DEFAULTS["frame_rate"],
            "iou_backmatch_thresh": args.iou_match_thresh,
        },
        "stats": stats,
        "errors": errors,
    }
    summary_path = os.path.join(output_dir, "_botsort_tracking_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logging.info("Done: %d ok, %d failed, %.1fs -> %s", len(stats), len(errors), elapsed, summary_path)


if __name__ == "__main__":
    main()
