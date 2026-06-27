"""Load ReID tracking experiment configs (YAML) and build TrackerConfig."""
from __future__ import annotations

import copy
import json
import os
import subprocess
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "reid_tracking" / "v2_osnet_ain_x1_0_multi_source.yaml"


def resolve_path(path: str | Path, base: Path | None = None) -> str:
    p = Path(path)
    if p.is_absolute():
        return str(p)
    root = base or REPO_ROOT
    return str((root / p).resolve())


def load_yaml_config(config_path: str | Path) -> dict:
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict) or "version" not in cfg:
        raise ValueError(f"Invalid config (missing version): {path}")
    return cfg


def build_tracker_config(cfg: dict, repo_root: Path | None = None) -> "TrackerConfig":
    import sys

    root = repo_root or REPO_ROOT
    scripts_dir = root / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    from reid_tracker import TrackerConfig
    model = cfg.get("model", {})
    tracker = cfg.get("tracker", {})
    return TrackerConfig(
        model_name=model.get("name", "osnet_ain_x1_0"),
        model_path=resolve_path(model["checkpoint"], root),
        device=tracker.get("device", "cuda"),
        batch_size=int(tracker.get("batch_size", 32)),
        match_score_thresh=float(tracker.get("match_score_thresh", 0.55)),
        cosine_thresh=float(tracker.get("cosine_thresh", 0.50)),
        appearance_weight=float(tracker.get("appearance_weight", 0.7)),
        iou_weight=float(tracker.get("iou_weight", 0.3)),
        iou_gate=float(tracker.get("iou_gate", 0.05)),
        center_dist_ratio=float(tracker.get("center_dist_ratio", 0.5)),
        max_age=int(tracker.get("max_age", 30)),
        feature_momentum=float(tracker.get("feature_momentum", 0.9)),
        crop_margin=float(tracker.get("crop_margin", 0.10)),
    )


def output_dir_for_config(cfg: dict, split: str, repo_root: Path | None = None) -> str:
    root = repo_root or REPO_ROOT
    paths = cfg.get("paths", {})
    base = resolve_path(paths.get("output_base", "data/ShanghaiTech/pose_reid_tracked"), root)
    version = cfg["version"]
    return str(Path(base) / version / split)


def vid_root_from_config(cfg: dict, repo_root: Path | None = None) -> str:
    root = repo_root or REPO_ROOT
    return resolve_path(
        cfg.get("paths", {}).get(
            "vid_root",
            "C:/Users/shion/Desktop/server/ShanghaiTech/ShangHaiTech",
        ),
        root,
    )


def git_revision(repo_root: Path | None = None) -> str:
    root = repo_root or REPO_ROOT
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def create_run_manifest(
    cfg: dict,
    config_path: Path,
    run_dir: Path,
    split: str,
    extra: Optional[dict] = None,
) -> dict:
    run_dir.mkdir(parents=True, exist_ok=True)
    config_copy = run_dir / "config.yaml"
    with open(config_copy, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)

    manifest = {
        "version": cfg["version"],
        "description": cfg.get("description", ""),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_source": str(config_path.resolve()),
        "config_copy": str(config_copy.resolve()),
        "split": split,
        "output_dir": output_dir_for_config(cfg, split),
        "vid_root": vid_root_from_config(cfg),
        "model": cfg.get("model", {}),
        "tracker": cfg.get("tracker", {}),
        "git_revision": git_revision(),
    }
    if extra:
        manifest.update(extra)

    manifest_path = run_dir / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def print_config_summary(cfg: dict) -> None:
    model = cfg.get("model", {})
    tracker = cfg.get("tracker", {})
    print("=== ReID Tracking Config ===")
    print(f"version     : {cfg['version']}")
    print(f"description : {cfg.get('description', '')}")
    print(f"model       : {model.get('name')} -> {model.get('checkpoint')}")
    print(f"checkpoint  : {model.get('checkpoint_note', '')}")
    print(f"match       : score>={tracker.get('match_score_thresh')} cos>={tracker.get('cosine_thresh')}")
    print(f"max_age     : {tracker.get('max_age')} frames")
    print("============================")
