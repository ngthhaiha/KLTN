#!/usr/bin/env python
"""Download ReID checkpoint defined in a tracking config YAML."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(SCRIPT_DIR))

from load_config import REPO_ROOT, load_yaml_config, resolve_path  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Download checkpoint from config")
    parser.add_argument(
        "--config",
        default=str(REPO_ROOT / "configs" / "reid_tracking" / "v2_osnet_ain_x1_0_multi_source.yaml"),
    )
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    model = cfg["model"]
    dest = resolve_path(model["checkpoint"], REPO_ROOT)
    url = model.get("checkpoint_url")
    if not url:
        raise SystemExit("No checkpoint_url in config.")

    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.isfile(dest):
        print(f"Already exists: {dest}")
        return

    try:
        import gdown
    except ImportError as exc:
        raise SystemExit("gdown required: pip install gdown") from exc

    print(f"Downloading {cfg['version']} checkpoint...")
    print(f"  url : {url}")
    print(f"  dest: {dest}")
    gdown.download(url, dest, quiet=False)
    print("Done.")


if __name__ == "__main__":
    main()
