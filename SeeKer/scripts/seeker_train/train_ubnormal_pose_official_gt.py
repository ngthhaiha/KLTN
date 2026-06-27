#!/usr/bin/env python3
"""Train SeeKer on UBnormal pose data with official UBnormal GT labels.

The GT files are expected to follow the official UBnormal frame-level
convention: 1 = abnormal frame, 0 = normal frame.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from args import init_parser, init_sub_args
from dataset import get_dataset_and_loader
from models.partial_autoregressive import PartialAutoregressiveFC
from training import SeeKerTrainer
from utils.training_utils import init_optimizer


def main() -> None:
    parser = init_parser()
    parser.add_argument("--run_dir", default=None, help="Run directory for TensorBoard logs")
    parser.add_argument("--output_ckpt_dir", default=None, help="Exact checkpoint directory")
    args = parser.parse_args()

    if args.checkpoint:
        raise SystemExit("train_ubnormal_pose_official_gt.py trains from scratch; do not pass --checkpoint")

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

    dataset, loader = get_dataset_and_loader(args, only_test=False)

    in_dim = 2 * 18 * args.seg_len
    model = PartialAutoregressiveFC(
        dim=in_dim,
        hidden_dims=args.n_layers * [args.expansion_factor * (in_dim - 2)],
        droppout=args.droppout,
    )
    print(model)
    print(f"Train samples: {len(dataset['train'])}")
    print(f"Validation samples: {len(dataset['validate'])}")
    print(f"Test samples loaded for metadata: {len(dataset['test'])}")
    print(f"Checkpoint dir: {args.ckpt_dir}")
    print("GT convention: official UBnormal, 1=abnormal, 0=normal")
    model.to(args.device)

    tb_dir = os.path.join(args.run_dir, "tensorboard") if args.run_dir else None
    writer = SummaryWriter(log_dir=tb_dir)

    trainer = SeeKerTrainer(
        args,
        model,
        loader["train"],
        loader["test"],
        loader["validate"],
        dataset["validate"].metadata,
        dataset["test"].metadata,
        optimizer_f=init_optimizer(args.model_optimizer, lr=args.model_lr),
        log_writer=writer,
        dataset=args.dataset,
    )
    trainer.train()
    writer.close()


if __name__ == "__main__":
    main()
