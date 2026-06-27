#!/usr/bin/env python
"""Train SeeKer on UBnormal pose data without validation during epochs.

This keeps the original source files untouched. The wrapper uses the same
model, optimizer, and dataset classes as seeker.py, but only builds the train
loader because the local UBnormal validation GT split is not available.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from args import init_parser, init_sub_args
from dataset import SkeletonSequenceDataset
from models.partial_autoregressive import PartialAutoregressiveFC
from training import SeeKerTrainer
from utils.training_utils import init_optimizer


def build_train_loader(args):
    dataset_args = {
        "seg_len": args.seg_len,
        "dataset": args.dataset,
        "train_seg_conf_th": args.train_seg_conf_th,
        "seg_stride": args.seg_stride,
        "vid_path": args.vid_path["train"],
        "split": "train",
    }
    train_dataset = SkeletonSequenceDataset(
        args.pose_path["train"],
        path_to_vid_dir=args.vid_path["train"],
        evaluate=False,
        filter_conf=args.filter_conf,
        **dataset_args,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        shuffle=True,
    )
    return train_dataset, train_loader


def main() -> None:
    parser = init_parser()
    parser.add_argument("--run_dir", default=None, help="Run directory for TensorBoard logs")
    parser.add_argument("--output_ckpt_dir", default=None, help="Exact checkpoint directory")
    args = parser.parse_args()

    if args.checkpoint:
        raise SystemExit("train_ubnormal_pose_train_only.py is train-only; do not pass --checkpoint")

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

    ckpt_dir = Path(args.output_ckpt_dir or Path("exp_dir") / args.dataset)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt_dir = str(ckpt_dir)

    train_dataset, train_loader = build_train_loader(args)

    in_dim = 2 * 18 * args.seg_len
    model = PartialAutoregressiveFC(
        dim=in_dim,
        hidden_dims=args.n_layers * [args.expansion_factor * (in_dim - 2)],
        droppout=args.droppout,
    )
    print(model)
    print(f"Train samples: {len(train_dataset)}")
    print(f"Checkpoint dir: {args.ckpt_dir}")
    model.to(args.device)

    tb_dir = None
    if args.run_dir:
        tb_dir = os.path.join(args.run_dir, "tensorboard")
    writer = SummaryWriter(log_dir=tb_dir)

    trainer = SeeKerTrainer(
        args,
        model,
        train_loader,
        test_loader=None,
        val_loader=None,
        val_metadata=None,
        test_metadata=None,
        optimizer_f=init_optimizer(args.model_optimizer, lr=args.model_lr),
        log_writer=writer,
        dataset="ShanghaiTech",
    )
    trainer.train()
    writer.close()


if __name__ == "__main__":
    main()
