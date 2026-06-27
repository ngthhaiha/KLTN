#!/usr/bin/env python3
"""Train/evaluate SeeKer on ShanghaiTech STG-NF/PoseFlow pose data.

This runner intentionally avoids modifying seeker.py defaults. It creates a
versioned run directory containing the exact config, command, logs, checkpoint,
manifest, and AUC/AP/FPR@95 metrics for fair comparison with ReID/BoT-SORT runs.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SCRIPT_DIR))

from args import init_parser, init_sub_args  # noqa: E402
from models.partial_autoregressive import PartialAutoregressiveFC  # noqa: E402
from training import SeeKerTrainer  # noqa: E402
from streaming_pose_dataset import StreamingSkeletonSequenceDataset  # noqa: E402
from utils.training_utils import init_optimizer  # noqa: E402


def metric_bundle(gt: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    fpr, tpr, _ = roc_curve(gt, scores)
    idx = (tpr >= 0.95).argmax()
    return {
        "auc": float(roc_auc_score(gt, scores)),
        "average_precision": float(average_precision_score(gt, scores)),
        "fpr_at_95": float(fpr[idx]),
    }


def build_seeker_args(cfg: dict, checkpoint: Path | None = None) -> argparse.Namespace:
    st = cfg["seeker_train"]
    pose = cfg["seeker_pose"]
    argv = [
        "--dataset", st["dataset"],
        "--pose_path_train", str(REPO_ROOT / pose["train"]),
        "--pose_path_test", str(REPO_ROOT / pose["test"]),
        "--pose_path_validate", str(REPO_ROOT / pose["test"]),
        "--epochs", str(st["epochs"]),
        "--model_lr", str(st["model_lr"]),
        "--batch_size", str(st["batch_size"]),
        "--seg_len", str(st["seg_len"]),
        "--seg_stride", str(st["seg_stride"]),
        "--model_optimizer", st["model_optimizer"],
        "--n_layers", str(st["n_layers"]),
        "--expansion_factor", str(st["expansion_factor"]),
        "--droppout", str(st["droppout"]),
        "--filter_conf", str(st["filter_conf"]),
        "--train_seg_conf_th", str(st["train_seg_conf_th"]),
        "--device", st["device"],
        "--num_workers", str(st["num_workers"]),
        "--seed", str(st["seed"]),
        "--sigma", str(st.get("sigma", 0)),
    ]
    if checkpoint is not None:
        argv += ["--checkpoint", str(checkpoint)]
    parser = init_parser()
    args = parser.parse_args(argv)
    args, _ = init_sub_args(args)
    return args


def seed_everything(args: argparse.Namespace) -> None:
    if args.seed == 999:
        args.seed = torch.initial_seed()
        np.random.seed(0)
    else:
        random.seed(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True
        torch.manual_seed(args.seed)
        np.random.seed(0)


def make_train_only_trainer(args: argparse.Namespace, run_dir: Path) -> SeeKerTrainer:
    dataset_args = {
        "seg_len": args.seg_len,
        "seg_stride": args.seg_stride,
        "dataset": args.dataset,
        "train_seg_conf_th": args.train_seg_conf_th,
        "vid_path": args.vid_path["train"],
        "split": "train",
    }
    train_dataset = StreamingSkeletonSequenceDataset(
        args.pose_path["train"],
        evaluate=False,
        filter_conf=args.filter_conf,
        cache_size=2,
        **dataset_args,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        shuffle=True,
    )
    in_dim = 2 * 18 * args.seg_len
    model = PartialAutoregressiveFC(
        dim=in_dim,
        hidden_dims=args.n_layers * [args.expansion_factor * (in_dim - 2)],
        droppout=args.droppout,
    )
    print(model)
    print(f"Train samples: {len(train_dataset)}")
    print("ShanghaiTech training skips validation; test split is loaded only during eval.")
    model.to(args.device)
    writer = SummaryWriter(log_dir=str(run_dir / "tensorboard"))
    return SeeKerTrainer(
        args,
        model,
        train_loader,
        test_loader=None,
        val_loader=None,
        val_metadata=[],
        test_metadata=[],
        optimizer_f=init_optimizer(args.model_optimizer, lr=args.model_lr),
        log_writer=writer,
        dataset=args.dataset,
    )


def make_eval_trainer(args: argparse.Namespace, run_dir: Path) -> SeeKerTrainer:
    dataset_args = {
        "seg_len": args.seg_len,
        "seg_stride": args.seg_stride,
        "dataset": args.dataset,
        "train_seg_conf_th": args.train_seg_conf_th,
        "vid_path": args.vid_path["test"],
        "split": "test",
    }
    test_dataset = StreamingSkeletonSequenceDataset(
        args.pose_path["test"],
        evaluate=True,
        filter_conf=args.filter_conf,
        cache_size=2,
        **dataset_args,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        shuffle=False,
    )
    in_dim = 2 * 18 * args.seg_len
    model = PartialAutoregressiveFC(
        dim=in_dim,
        hidden_dims=args.n_layers * [args.expansion_factor * (in_dim - 2)],
        droppout=args.droppout,
    )
    print(model)
    print(f"Test samples: {len(test_dataset)}")
    model.to(args.device)
    return SeeKerTrainer(
        args,
        model,
        train_loader=None,
        test_loader=test_loader,
        val_loader=None,
        val_metadata=[],
        test_metadata=test_dataset.metadata,
        optimizer_f=init_optimizer(args.model_optimizer, lr=args.model_lr),
        log_writer=None,
        dataset=args.dataset,
    )


def main() -> None:
    outer = argparse.ArgumentParser()
    outer.add_argument(
        "--config",
        default=str(REPO_ROOT / "configs/seeker_train/stgnf_poseflow_20ep.yaml"),
    )
    outer.add_argument("--run-dir", default=None)
    outer.add_argument("--skip-train", action="store_true")
    args = outer.parse_args()

    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.run_dir) if args.run_dir else REPO_ROOT / cfg["paths"]["runs_dir"] / f"{cfg['version']}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)

    shutil.copy(cfg_path, run_dir / "config.yaml")
    command_text = " ".join([sys.executable, __file__, "--config", str(cfg_path)])
    (run_dir / "command.sh").write_text(command_text + "\n", encoding="utf-8")

    manifest = {
        "version": cfg["version"],
        "description": cfg.get("description", ""),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": str(cfg_path.resolve()),
        "run_dir": str(run_dir.resolve()),
        "checkpoint_dir": str(ckpt_dir.resolve()),
        "pose_train": str((REPO_ROOT / cfg["seeker_pose"]["train"]).resolve()),
        "pose_test": str((REPO_ROOT / cfg["seeker_pose"]["test"]).resolve()),
        "dataset_loader": "scripts/seeker_train/streaming_pose_dataset.py",
        "loader_note": "Original dataset.py is not modified; this run uses a track-level chunked cache and slices segments on demand.",
    }

    train_log = run_dir / "train.log"
    if not args.skip_train:
        with train_log.open("w", encoding="utf-8") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
            train_args = build_seeker_args(cfg)
            seed_everything(train_args)
            train_args.ckpt_dir = str(ckpt_dir)
            trainer = make_train_only_trainer(train_args, run_dir)
            trainer.train()
            if trainer.log_writer is not None:
                trainer.log_writer.close()

    ckpt = ckpt_dir / f"checkpoint_epoch_{cfg['seeker_train']['epochs']}.pth"
    if not ckpt.exists():
        best = ckpt_dir / "checkpoint_best.pth"
        if best.exists():
            ckpt = best
        else:
            raise SystemExit(f"No checkpoint found in {ckpt_dir}")

    eval_log = run_dir / "eval.log"
    with eval_log.open("w", encoding="utf-8") as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
        eval_args = build_seeker_args(cfg, checkpoint=ckpt)
        seed_everything(eval_args)
        trainer = make_eval_trainer(eval_args, run_dir)
        trainer.load_checkpoint(str(ckpt))
        auc, scores_np, gt_np = trainer.test(ret_all=True, sigma=eval_args.sigma)
        metrics = metric_bundle(gt_np, scores_np)
        print("=== ShanghaiTech STG-NF/PoseFlow TEST METRICS ===")
        print(f"AUC: {metrics['auc']}")
        print(f"Average Precision: {metrics['average_precision']}")
        print(f"FPR@95: {metrics['fpr_at_95']}")

    result = {
        "checkpoint": str(ckpt),
        "dataset": cfg["seeker_train"]["dataset"],
        "tracking_input": "STG-NF/PoseFlow",
        "split": "test",
        "metrics": metrics,
    }
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    manifest["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    manifest["checkpoint"] = str(ckpt.resolve())
    manifest["metrics"] = metrics
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Run dir: {run_dir}")
    print(f"Checkpoint: {ckpt}")
    print(f"Metrics: {run_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
