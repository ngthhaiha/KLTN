#!/usr/bin/env python3
"""Chunked SeeKer pose dataset.

This module is intentionally separate from dataset.py. It mirrors the original
ShanghaiTech tracked_person JSON behavior, but stores each full person track
once and slices training/eval segments on demand instead of materializing every
overlapping segment in memory.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import Dataset
from tqdm import tqdm

from utils.data_utils import normalize_pose, shanghaitech_hr_skip
from utils.sequence_utils import impute_missing_frames, is_seg_continuous


def keypoints17_to_coco18(kps: np.ndarray) -> np.ndarray:
    kp_np = np.array(kps)
    neck_kp_vec = 0.5 * (kp_np[..., 5, :] + kp_np[..., 6, :])
    kp_np = np.concatenate([kp_np, neck_kp_vec[..., None, :]], axis=-2)
    opp_order = np.array([0, 17, 6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3], dtype=np.int64)
    return kp_np[..., opp_order, :]


def parse_scene_clip(json_name: str, dataset: str) -> tuple[int, int]:
    if dataset == "UBnormal":
        raise ValueError("ChunkedSkeletonSequenceDataset currently targets ShanghaiTech-style filenames")
    scene_id, clip_id = json_name.split("_")[:2]
    return int(scene_id), int(clip_id)


def person_to_arrays(frames_dict: dict[str, Any], filter_conf: float | None, seg_len: int) -> tuple[np.ndarray, list[int], np.ndarray]:
    keys_str = sorted(frames_dict.keys())
    keys = [int(k) for k in keys_str]
    poses = []
    scores = []
    for k in keys_str:
        frame = frames_dict[k]
        poses.append(np.array(frame["keypoints"], dtype=np.float32).reshape(-1, 3))
        scores.append(float(frame.get("scores", 0.0)))
    pose_np = np.stack(poses, axis=0)
    score_np = np.array(scores, dtype=np.float32)

    if filter_conf:
        certain_frames = pose_np.mean(axis=1)[:, 2] > filter_conf
        pose_np = pose_np[certain_frames]
        score_np = score_np[certain_frames]
        keys = np.array(keys)[certain_frames].astype(int).tolist()

    if len(keys) > 1 and not np.all(np.diff(keys) == 1):
        pose_np, keys = impute_missing_frames(pose_np, keys, seg_len)
        # Matches split_person_sequence_to_segments: after interpolation, scores
        # are taken from the first joint confidence.
        score_np = pose_np[..., -1][:, 0].astype(np.float32)

    return pose_np.astype(np.float32), [int(k) for k in keys], score_np.astype(np.float32)


class StreamingSkeletonSequenceDataset(Dataset):
    def __init__(
        self,
        path_to_json_dir: str | os.PathLike[str],
        evaluate: bool = False,
        filter_conf: float = 0,
        cache_size: int = 2,
        **dataset_args: Any,
    ) -> None:
        super().__init__()
        self.path_to_json = Path(path_to_json_dir)
        self.eval = evaluate
        self.args = dataset_args
        self.seg_len = int(dataset_args.get("seg_len", 24))
        self.seg_stride = int(dataset_args.get("seg_stride", 1))
        self.start_ofst = int(dataset_args.get("start_ofst", 0))
        self.dataset = dataset_args.get("dataset", "ShanghaiTech")
        self.split = dataset_args.get("split", "test" if evaluate else "train")
        self.filter_conf = 0 if evaluate else filter_conf
        self.train_seg_conf_th = float(dataset_args.get("train_seg_conf_th", 0.0))

        self.tracks: list[dict[str, Any]] = []
        self.samples: list[tuple[int, int]] = []
        self.metadata: list[list[int]] = []
        self._build_index()
        self.metadata = np.array(self.metadata)
        self.num_samples = len(self.samples)
        self.C, self.T, self.V = 3, self.seg_len, 18

    def _add_track_segments(
        self,
        pose_np: np.ndarray,
        keys: list[int],
        score_np: np.ndarray,
        scene_id: int,
        clip_id: int,
        person_id: int,
    ) -> None:
        clip_t = pose_np.shape[0]
        if clip_t < self.seg_len:
            return
        num_segs = int(np.ceil((clip_t - self.seg_len) / self.seg_stride))
        if num_segs <= 0:
            return

        valid_starts: list[int] = []
        valid_meta: list[list[int]] = []
        for seg_ind in range(num_segs):
            start_ind = self.start_ofst + seg_ind * self.seg_stride
            if start_ind + self.seg_len > len(keys):
                continue
            start_key = int(keys[start_ind])
            if not is_seg_continuous(keys, start_key, self.seg_len):
                continue
            if self.train_seg_conf_th > 0.0:
                if float(score_np[start_ind:start_ind + self.seg_len].mean()) <= self.train_seg_conf_th:
                    continue
            valid_starts.append(start_ind)
            valid_meta.append([scene_id, clip_id, person_id, start_key])

        if not valid_starts:
            return

        pose_coco18 = keypoints17_to_coco18(pose_np)
        data_ctv = np.transpose(pose_coco18, (2, 0, 1)).astype(np.float32)
        track_idx = len(self.tracks)
        self.tracks.append({"data": data_ctv, "scores": score_np.astype(np.float32)})
        self.samples.extend((track_idx, start_ind) for start_ind in valid_starts)
        self.metadata.extend(valid_meta)

    def _build_index(self) -> None:
        json_list = sorted(fn for fn in os.listdir(self.path_to_json) if fn.endswith("tracked_person.json"))
        for fn in tqdm(json_list, desc=f"Indexing {self.split}"):
            scene_id, clip_id = parse_scene_clip(fn, self.dataset)
            if shanghaitech_hr_skip(self.dataset == "ShanghaiTech-HR", scene_id, clip_id):
                continue
            with (self.path_to_json / fn).open("r", encoding="utf-8") as f:
                clip_dict = json.load(f)
            for pid_str in sorted(clip_dict.keys(), key=lambda x: int(x)):
                person_id = int(pid_str)
                pose_np, keys, score_np = person_to_arrays(clip_dict[pid_str], self.filter_conf, self.seg_len)
                self._add_track_segments(pose_np, keys, score_np, scene_id, clip_id, person_id)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int):
        track_idx, start = self.samples[index]
        track = self.tracks[track_idx]
        data_ctv = track["data"][:, start:start + self.seg_len, :]
        score_segment = track["scores"][start:start + self.seg_len]
        data_norm = normalize_pose(
            data_ctv.transpose((1, 2, 0))[None, ...],
            **self.args,
        ).squeeze(axis=0).transpose(2, 0, 1).astype(np.float32)
        return [data_norm, score_segment.astype(np.float32)]
