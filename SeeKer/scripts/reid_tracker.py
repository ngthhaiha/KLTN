"""
OSNet-based online person tracker for AlphaPose detections (ShanghaiTech).

Tracker hyperparameters and model checkpoint are loaded from YAML configs under
configs/reid_tracking/ (see scripts/reid_tracking/run_tracking.ps1).

Default technical assumptions when using bundled configs:
  - Match score: 0.7 * cosine_sim + 0.3 * IoU
  - Accept match when score >= 0.55 and cosine_sim >= 0.50
  - Hungarian assignment per frame, track memory 30 frames, EMA momentum 0.9
"""
from __future__ import annotations

import json
import logging
import os
import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torchreid.utils import FeatureExtractor

logger = logging.getLogger(__name__)

DEFAULT_VID_ROOT = os.path.join(
    os.path.expanduser("~"),
    "Desktop",
    "server",
    "ShanghaiTech",
    "ShangHaiTech",
)


@dataclass
class TrackerConfig:
    model_name: str = "osnet_ain_x1_0"
    model_path: str = ""
    device: str = "cuda"
    batch_size: int = 32
    # Matching
    match_score_thresh: float = 0.55
    cosine_thresh: float = 0.50
    appearance_weight: float = 0.7
    iou_weight: float = 0.3
    iou_gate: float = 0.05
    center_dist_ratio: float = 0.5
    # Track lifecycle
    max_age: int = 30
    feature_momentum: float = 0.9
    # Cropping
    crop_margin: float = 0.10


@dataclass
class Track:
    person_id: int
    embedding: np.ndarray
    last_box: np.ndarray
    last_frame_idx: int
    frames_since_seen: int = 0


@dataclass
class FrameSource:
    """Lazy frame reader for ShanghaiTech train (.avi) or test (image folder)."""

    mode: str  # "video" or "frames"
    path: str
    _cap: Optional[cv2.VideoCapture] = field(default=None, repr=False)
    _cache: Dict[int, np.ndarray] = field(default_factory=dict, repr=False)

    def get_frame(self, frame_idx: int) -> np.ndarray:
        if frame_idx in self._cache:
            return self._cache[frame_idx]
        if self.mode == "frames":
            img_path = os.path.join(self.path, f"{frame_idx:03d}.jpg")
            if not os.path.isfile(img_path):
                raise FileNotFoundError(f"Frame image not found: {img_path}")
            img = cv2.imread(img_path)
        else:
            if self._cap is None:
                self._cap = cv2.VideoCapture(self.path)
                if not self._cap.isOpened():
                    raise FileNotFoundError(f"Cannot open video: {self.path}")
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, img = self._cap.read()
            if not ok or img is None:
                raise FileNotFoundError(
                    f"Cannot read frame {frame_idx} from video: {self.path}"
                )
        self._cache[frame_idx] = img
        return img

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def clip_id_from_alphapose_path(path: str) -> Tuple[str, str]:
    base = os.path.basename(path)
    m = re.match(r"(\d+)_(\d+)_alphapose-results\.json$", base)
    if not m:
        raise ValueError(f"Unexpected alphapose filename: {base}")
    return m.group(1), m.group(2)


def resolve_frame_source(
    alphapose_path: str, split: str, vid_root: str = DEFAULT_VID_ROOT
) -> FrameSource:
    scene_id, clip_id = clip_id_from_alphapose_path(alphapose_path)
    if split == "test":
        clip_key = f"{scene_id}_{int(clip_id):04d}"
        frames_dir = os.path.join(vid_root, "testing", "frames", clip_key)
        if not os.path.isdir(frames_dir):
            raise FileNotFoundError(f"Test frames directory not found: {frames_dir}")
        return FrameSource(mode="frames", path=frames_dir)

    clip_key = f"{scene_id}_{int(clip_id):03d}"
    video_path = os.path.join(vid_root, "training", "videos", f"{clip_key}.avi")
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Training video not found: {video_path}")
    return FrameSource(mode="video", path=video_path)


def image_id_to_frame_idx(image_id: str) -> int:
    return int(os.path.splitext(image_id)[0])


def box_xywh_to_xyxy(box: List[float]) -> np.ndarray:
    x, y, w, h = box
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def expand_box_xywh(box: List[float], margin: float, img_w: int, img_h: int) -> np.ndarray:
    x, y, w, h = box
    pad_w = w * margin
    pad_h = h * margin
    x1 = max(0.0, x - pad_w)
    y1 = max(0.0, y - pad_h)
    x2 = min(float(img_w), x + w + pad_w)
    y2 = min(float(img_h), y + h + pad_h)
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def center_distance(box_a: np.ndarray, box_b: np.ndarray) -> float:
    ca = np.array([(box_a[0] + box_a[2]) * 0.5, (box_a[1] + box_a[3]) * 0.5])
    cb = np.array([(box_b[0] + box_b[2]) * 0.5, (box_b[1] + box_b[3]) * 0.5])
    return float(np.linalg.norm(ca - cb))


def normalize_embedding(vec: torch.Tensor) -> np.ndarray:
    arr = vec.detach().cpu().numpy().reshape(-1).astype(np.float32)
    norm = np.linalg.norm(arr)
    if norm > 0:
        arr /= norm
    return arr


def group_detections_by_frame(detections: List[dict]) -> Dict[int, List[dict]]:
    grouped: Dict[int, List[dict]] = defaultdict(list)
    for det in detections:
        frame_idx = image_id_to_frame_idx(det["image_id"])
        grouped[frame_idx].append(det)
    return dict(grouped)


class ReIDTracker:
    def __init__(self, config: Optional[TrackerConfig] = None):
        self.config = config or TrackerConfig()
        if not self.config.model_path:
            raise ValueError(
                "model_path is required. Pass a TrackerConfig with model_path set, "
                "or use --config with scripts/run_reid_tracking.py."
            )
        self.extractor = FeatureExtractor(
            model_name=self.config.model_name,
            model_path=self.config.model_path,
            device=self.config.device,
            verbose=False,
        )
        self.tracks: Dict[int, Track] = {}
        self.next_person_id = 1

    def _extract_embeddings(
        self, frame_bgr: np.ndarray, detections: List[dict]
    ) -> List[np.ndarray]:
        if not detections:
            return []
        img_h, img_w = frame_bgr.shape[:2]
        crops = []
        valid_idx = []
        for i, det in enumerate(detections):
            box_xyxy = expand_box_xywh(
                det["box"], self.config.crop_margin, img_w, img_h
            )
            x1, y1, x2, y2 = map(int, box_xyxy)
            if x2 <= x1 or y2 <= y1:
                continue
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            valid_idx.append(i)

        embeddings: List[Optional[np.ndarray]] = [None] * len(detections)
        if not crops:
            return [np.zeros(512, dtype=np.float32) for _ in detections]

        feats: List[np.ndarray] = []
        bs = self.config.batch_size
        for start in range(0, len(crops), bs):
            batch = crops[start : start + bs]
            with torch.no_grad():
                batch_feat = self.extractor(batch)
            for row in batch_feat:
                feats.append(normalize_embedding(row))

        for idx, emb in zip(valid_idx, feats):
            embeddings[idx] = emb

        fallback = np.zeros(512, dtype=np.float32)
        return [emb if emb is not None else fallback for emb in embeddings]

    def _match_score(
        self,
        track: Track,
        det_emb: np.ndarray,
        det_box_xyxy: np.ndarray,
        frame_idx: int,
    ) -> float:
        cos_sim = float(np.clip(np.dot(track.embedding, det_emb), -1.0, 1.0))
        iou = compute_iou(track.last_box, det_box_xyxy)
        return self.config.appearance_weight * cos_sim + self.config.iou_weight * iou

    def _passes_spatial_gate(
        self, track: Track, det_box_xyxy: np.ndarray, frame_idx: int
    ) -> bool:
        if track.frames_since_seen > 0:
            return True
        iou = compute_iou(track.last_box, det_box_xyxy)
        if iou >= self.config.iou_gate:
            return True
        tw = track.last_box[2] - track.last_box[0]
        th = track.last_box[3] - track.last_box[1]
        dw = det_box_xyxy[2] - det_box_xyxy[0]
        dh = det_box_xyxy[3] - det_box_xyxy[1]
        max_side = max(tw, th, dw, dh)
        return center_distance(track.last_box, det_box_xyxy) <= (
            self.config.center_dist_ratio * max_side
        )

    def _assign(
        self,
        frame_idx: int,
        detections: List[dict],
        det_embeddings: List[np.ndarray],
        det_boxes_xyxy: List[np.ndarray],
    ) -> List[Optional[int]]:
        candidate_ids = [
            pid
            for pid, track in self.tracks.items()
            if track.frames_since_seen <= self.config.max_age
        ]
        if not candidate_ids or not detections:
            return [None] * len(detections)

        n_tracks = len(candidate_ids)
        n_dets = len(detections)
        cost = np.full((n_tracks, n_dets), 1e6, dtype=np.float32)

        for ti, pid in enumerate(candidate_ids):
            track = self.tracks[pid]
            for di in range(n_dets):
                if not self._passes_spatial_gate(track, det_boxes_xyxy[di], frame_idx):
                    continue
                score = self._match_score(
                    track, det_embeddings[di], det_boxes_xyxy[di], frame_idx
                )
                cos_sim = float(
                    np.clip(np.dot(track.embedding, det_embeddings[di]), -1.0, 1.0)
                )
                if (
                    score >= self.config.match_score_thresh
                    and cos_sim >= self.config.cosine_thresh
                ):
                    cost[ti, di] = 1.0 - score

        row_ind, col_ind = linear_sum_assignment(cost)
        assignment: List[Optional[int]] = [None] * n_dets
        for ti, di in zip(row_ind, col_ind):
            if cost[ti, di] >= 1e5:
                continue
            assignment[di] = candidate_ids[ti]
        return assignment

    def update_frame(
        self,
        frame_idx: int,
        detections: List[dict],
        det_embeddings: List[np.ndarray],
    ) -> List[int]:
        for track in self.tracks.values():
            track.frames_since_seen += 1

        det_boxes_xyxy = [box_xywh_to_xyxy(det["box"]) for det in detections]
        assignment = self._assign(
            frame_idx, detections, det_embeddings, det_boxes_xyxy
        )

        person_ids: List[int] = []
        matched_track_ids = set()
        mom = self.config.feature_momentum

        for det, emb, box_xyxy, pid in zip(
            detections, det_embeddings, det_boxes_xyxy, assignment
        ):
            if pid is not None and pid in self.tracks:
                track = self.tracks[pid]
                track.embedding = mom * track.embedding + (1.0 - mom) * emb
                norm = np.linalg.norm(track.embedding)
                if norm > 0:
                    track.embedding /= norm
                track.last_box = box_xyxy
                track.last_frame_idx = frame_idx
                track.frames_since_seen = 0
                matched_track_ids.add(pid)
                person_ids.append(pid)
            else:
                new_id = self.next_person_id
                self.next_person_id += 1
                self.tracks[new_id] = Track(
                    person_id=new_id,
                    embedding=emb.copy(),
                    last_box=box_xyxy,
                    last_frame_idx=frame_idx,
                    frames_since_seen=0,
                )
                person_ids.append(new_id)

        stale = [
            pid
            for pid, track in self.tracks.items()
            if track.frames_since_seen > self.config.max_age
        ]
        for pid in stale:
            del self.tracks[pid]

        return person_ids

    def track_video(
        self, detections: List[dict], frame_source: FrameSource
    ) -> List[dict]:
        grouped = group_detections_by_frame(detections)
        frame_indices = sorted(grouped.keys())
        output: List[dict] = []

        try:
            for frame_idx in frame_indices:
                frame_dets = grouped[frame_idx]
                frame_bgr = frame_source.get_frame(frame_idx)
                embeddings = self._extract_embeddings(frame_bgr, frame_dets)
                person_ids = self.update_frame(frame_idx, frame_dets, embeddings)

                for det, person_id in zip(frame_dets, person_ids):
                    tracked = dict(det)
                    tracked["person_id"] = person_id
                    tracked["track_id"] = person_id
                    output.append(tracked)
        finally:
            frame_source.close()

        return output


def track_alphapose_file(
    input_path: str,
    output_path: str,
    split: str,
    vid_root: str = DEFAULT_VID_ROOT,
    config: Optional[TrackerConfig] = None,
    tracker: Optional["ReIDTracker"] = None,
) -> dict:
    with open(input_path, "r", encoding="utf-8") as f:
        detections = json.load(f)

    frame_source = resolve_frame_source(input_path, split, vid_root=vid_root)
    if tracker is None:
        tracker = ReIDTracker(config=config)
    else:
        tracker.tracks = {}
        tracker.next_person_id = 1
    tracked = tracker.track_video(detections, frame_source)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(tracked, f)

    unique_ids = {d["person_id"] for d in tracked}
    frames = {image_id_to_frame_idx(d["image_id"]) for d in tracked}
    stats = {
        "input": input_path,
        "output": output_path,
        "num_detections": len(tracked),
        "num_frames": len(frames),
        "num_person_ids": len(unique_ids),
    }
    logger.info(
        "Tracked %s -> %d detections, %d frames, %d person IDs",
        os.path.basename(input_path),
        stats["num_detections"],
        stats["num_frames"],
        stats["num_person_ids"],
    )
    return stats
