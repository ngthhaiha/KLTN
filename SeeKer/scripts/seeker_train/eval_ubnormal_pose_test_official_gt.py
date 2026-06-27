#!/usr/bin/env python3
"""Evaluate SeeKer on UBnormal test with official UBnormal GT labels."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from args import init_parser, init_sub_args
from dataset import get_dataset_and_loader
from models.partial_autoregressive import PartialAutoregressiveFC
from training import SeeKerTrainer
from utils.training_utils import init_optimizer


def metric_bundle(gt: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    fpr, tpr, _ = roc_curve(gt, scores)
    idx = (tpr >= 0.95).argmax()
    return {
        "auc": float(roc_auc_score(gt, scores)),
        "average_precision": float(average_precision_score(gt, scores)),
        "fpr_at_95": float(fpr[idx]),
    }


def ubnormal_gt_report() -> dict[str, object]:
    gt_dir = Path("data/UBnormal/gt/test")
    normal_ratios = []
    abnormal_ratios = []
    total_zeros = 0
    total_ones = 0
    files = 0

    for gt_file in sorted(gt_dir.glob("*_tracks.txt")):
        arr = np.load(gt_file)
        files += 1
        total_zeros += int((arr == 0).sum())
        total_ones += int((arr == 1).sum())
        ratio = float((arr == 1).mean()) if arr.size else 0.0
        if gt_file.name.startswith("normal_"):
            normal_ratios.append(ratio)
        else:
            abnormal_ratios.append(ratio)

    return {
        "test_gt_files": files,
        "gt_zeros": total_zeros,
        "gt_ones": total_ones,
        "normal_files": len(normal_ratios),
        "normal_files_all_zero": sum(1 for ratio in normal_ratios if ratio == 0.0),
        "abnormal_files": len(abnormal_ratios),
        "abnormal_files_with_one": sum(1 for ratio in abnormal_ratios if ratio > 0.0),
    }


def main() -> None:
    outer_parser = argparse.ArgumentParser()
    outer_parser.add_argument("--run_dir", required=True)
    known_args, seeker_argv = outer_parser.parse_known_args()

    parser = init_parser()
    args = parser.parse_args(seeker_argv)
    if not args.checkpoint:
        raise SystemExit("--checkpoint is required")

    if args.seed == 999:
        args.seed = torch.initial_seed()
        np.random.seed(0)
    else:
        random.seed(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = True
        torch.manual_seed(args.seed)
        np.random.seed(0)

    args, _ = init_sub_args(args)
    dataset, loader = get_dataset_and_loader(args, only_test=True)

    in_dim = 2 * 18 * args.seg_len
    model = PartialAutoregressiveFC(
        dim=in_dim,
        hidden_dims=args.n_layers * [args.expansion_factor * (in_dim - 2)],
        droppout=args.droppout,
    )
    model.to(args.device)

    trainer = SeeKerTrainer(
        args,
        model,
        train_loader=None,
        test_loader=loader["test"],
        val_loader=loader["validate"],
        val_metadata=dataset["validate"].metadata,
        test_metadata=dataset["test"].metadata,
        optimizer_f=init_optimizer(args.model_optimizer, lr=args.model_lr),
        log_writer=None,
        dataset=args.dataset,
    )
    trainer.load_checkpoint(args.checkpoint)
    auc, scores_np, gt_np = trainer.test(ret_all=True, sigma=args.sigma)

    metrics = metric_bundle(gt_np, scores_np)
    gt_report = ubnormal_gt_report()

    result = {
        "checkpoint": args.checkpoint,
        "dataset": args.dataset,
        "split": "test",
        "gt_convention": "official UBnormal, 1=abnormal, 0=normal",
        "auc": float(auc),
        "metrics": metrics,
        "gt_report": gt_report,
    }

    run_dir = Path(known_args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics_official.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("=== OFFICIAL UBnormal TEST METRICS ===")
    print(f"AUC official: {metrics['auc']}")
    print(f"FPR@95 official: {metrics['fpr_at_95']}")
    print(f"Average Precision official: {metrics['average_precision']}")
    print("=== UBnormal GT REPORT ===")
    print("GT convention: official UBnormal, 1=abnormal, 0=normal")
    print(f"test_gt_files: {gt_report['test_gt_files']}")
    print(f"normal_files_all_zero: {gt_report['normal_files_all_zero']} / {gt_report['normal_files']}")
    print(f"abnormal_files_with_one: {gt_report['abnormal_files_with_one']} / {gt_report['abnormal_files']}")
    print(f"gt_zeros: {gt_report['gt_zeros']}")
    print(f"gt_ones: {gt_report['gt_ones']}")


if __name__ == "__main__":
    main()
