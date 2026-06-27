#!/usr/bin/env python
"""Run OSNet ReID tracking on ShanghaiTech AlphaPose results."""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import List

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR / "reid_tracking"))

from reid_tracker import ReIDTracker, TrackerConfig, track_alphapose_file  # noqa: E402
from load_config import (  # noqa: E402
    DEFAULT_CONFIG,
    build_tracker_config,
    create_run_manifest,
    load_yaml_config,
    output_dir_for_config,
    print_config_summary,
    vid_root_from_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OSNet ReID tracking for AlphaPose JSON")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="YAML config (default: configs/reid_tracking/v2_osnet_ain_x1_0_multi_source.yaml)",
    )
    parser.add_argument(
        "--split",
        choices=["train", "test"],
        required=True,
        help="Dataset split (affects video/frame path resolution)",
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default=None,
        help="Directory with *_alphapose-results.json",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Override output directory from config",
    )
    parser.add_argument(
        "--vid-root",
        type=str,
        default=None,
        help="Override video root from config",
    )
    parser.add_argument(
        "--files",
        nargs="*",
        default=None,
        help="Optional explicit list of alphapose JSON paths to process",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Optional log file path",
    )
    parser.add_argument(
        "--no-run-dir",
        action="store_true",
        help="Skip creating runs/reid_tracking/{version}_{timestamp}/ manifest",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip input files whose reid-tracked output JSON already exists",
    )
    return parser.parse_args()


def collect_input_files(args: argparse.Namespace) -> List[str]:
    if args.files:
        return [os.path.abspath(p) for p in args.files]
    input_dir = args.input_dir or os.path.join(
        REPO_ROOT, "data", "ShanghaiTech", "pose", args.split
    )
    pattern = os.path.join(input_dir, "*_alphapose-results.json")
    return sorted(glob.glob(pattern))


def main() -> None:
    args = parse_args()
    config_path = Path(args.config) if args.config else DEFAULT_CONFIG
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path

    cfg = load_yaml_config(config_path)
    print_config_summary(cfg)

    tracker_config = build_tracker_config(cfg, REPO_ROOT)
    vid_root = args.vid_root or vid_root_from_config(cfg, REPO_ROOT)
    output_dir = args.output_dir or output_dir_for_config(cfg, args.split, REPO_ROOT)
    os.makedirs(output_dir, exist_ok=True)

    run_dir = None
    if not args.no_run_dir:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        run_dir = REPO_ROOT / "runs" / "reid_tracking" / f"{cfg['version']}_{stamp}"
        manifest = create_run_manifest(
            cfg,
            config_path,
            run_dir,
            args.split,
            extra={"command_argv": sys.argv},
        )
        log_default = str(run_dir / "tracking.log")
    else:
        manifest = None
        log_default = None

    log_file = args.log_file or log_default
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(),
            *(
                [logging.FileHandler(log_file, encoding="utf-8")]
                if log_file
                else []
            ),
        ],
    )

    if not os.path.isfile(tracker_config.model_path):
        logging.error(
            "Checkpoint not found: %s\nRun: python scripts/reid_tracking/download_checkpoint.py --config %s",
            tracker_config.model_path,
            config_path,
        )
        raise SystemExit(1)

    input_files = collect_input_files(args)
    if not input_files:
        raise SystemExit("No input *_alphapose-results.json files found.")

    logging.info("version=%s", cfg["version"])
    logging.info("model=%s path=%s", tracker_config.model_name, tracker_config.model_path)
    logging.info("Processing %d files -> %s", len(input_files), output_dir)
    if run_dir:
        logging.info("Run manifest: %s", run_dir / "manifest.json")

    t0 = time.time()
    all_stats = []
    errors = []
    shared_tracker = ReIDTracker(config=tracker_config)

    skipped = 0
    for input_path in input_files:
        base = os.path.basename(input_path).replace(
            "_alphapose-results.json", "_alphapose-results-reid-tracked.json"
        )
        out_path = os.path.join(output_dir, base)
        if args.skip_existing and os.path.isfile(out_path):
            skipped += 1
            continue
        try:
            stats = track_alphapose_file(
                input_path=input_path,
                output_path=out_path,
                split=args.split,
                vid_root=vid_root,
                config=tracker_config,
                tracker=shared_tracker,
            )
            stats["config_version"] = cfg["version"]
            all_stats.append(stats)
        except Exception as exc:
            logging.exception("Failed on %s: %s", input_path, exc)
            errors.append({"input": input_path, "error": str(exc)})

    elapsed = time.time() - t0
    summary = {
        "version": cfg["version"],
        "config": str(config_path),
        "split": args.split,
        "skipped_existing": skipped,
        "processed": len(all_stats),
        "failed": len(errors),
        "elapsed_sec": round(elapsed, 2),
        "output_dir": output_dir,
        "run_dir": str(run_dir) if run_dir else None,
        "stats": all_stats,
        "errors": errors,
    }
    summary_path = os.path.join(output_dir, "_tracking_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    if run_dir:
        with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    logging.info(
        "Done: %d ok, %d skipped, %d failed, %.1fs. Summary: %s",
        len(all_stats),
        skipped,
        len(errors),
        elapsed,
        summary_path,
    )


if __name__ == "__main__":
    main()
