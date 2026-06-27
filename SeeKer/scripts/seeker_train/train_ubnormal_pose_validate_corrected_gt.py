#!/usr/bin/env python
"""Train SeeKer on UBnormal pose data with validation using local GT direction.

The local UBnormal GT files use 1 for normal frames and 0 for abnormal frames,
so validation reports corrected metrics with 0 as the anomaly class.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from args import init_parser, init_sub_args
from dataset import get_dataset_and_loader
from models.partial_autoregressive import PartialAutoregressiveFC
from training import SeeKerTrainer
from utils.training_utils import init_optimizer
from validation import score_anomalies


def metric_bundle(gt: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    fpr, tpr, _ = roc_curve(gt, scores)
    idx = (tpr >= 0.95).argmax()
    return {
        "auc": float(roc_auc_score(gt, scores)),
        "average_precision": float(average_precision_score(gt, scores)),
        "fpr_at_95": float(fpr[idx]),
    }


class UBnormalCorrectedValidationTrainer(SeeKerTrainer):
    def validate(self):
        self.model.eval()
        self.model.to(self.args.device)
        pbar = tqdm(self.val_loader)
        probs = torch.empty(0).to(self.args.device)
        print("Starting Eval")
        for _, data_arr in enumerate(pbar):
            x = torch.permute(data_arr[0], (0, 2, 3, 1))[..., :2]
            x = x.to(self.args.device, non_blocking=True)

            conf = torch.permute(data_arr[0], (0, 2, 3, 1))[..., -1]
            bsz, time_len, n_nodes, _ = x.shape

            with torch.no_grad():
                lnp = self.joint_lnp(x.float())

                pad = torch.randn(bsz, (time_len - 1) * n_nodes).to(self.args.device)
                nll = -torch.cat((pad, lnp), dim=1)
                nll = nll.view(bsz, time_len, n_nodes) * conf.to(self.args.device)
                nll = nll.flatten(start_dim=1)

            probs = torch.cat((probs, nll), dim=0)

        anomaly_scores_kp = probs.cpu().detach().numpy().squeeze().copy(order="C")
        original_auc, scores_np, gt_np = score_anomalies(
            anomaly_scores_kp,
            self.val_metadata,
            args=self.args,
            split="validation",
            ret_gt=True,
        )

        original_metrics = metric_bundle(gt_np, scores_np)
        corrected_metrics = metric_bundle(1 - gt_np, scores_np)

        print("AUC on val original:", original_auc)
        print("FPR@95 on val original:", original_metrics["fpr_at_95"])
        print("Average Precision on val original:", original_metrics["average_precision"])
        print("AUC on val corrected:", corrected_metrics["auc"])
        print("FPR@95 on val corrected:", corrected_metrics["fpr_at_95"])
        print("Average Precision on val corrected:", corrected_metrics["average_precision"])
        return corrected_metrics["auc"]


def main() -> None:
    parser = init_parser()
    parser.add_argument("--run_dir", default=None, help="Run directory for TensorBoard logs")
    parser.add_argument("--output_ckpt_dir", default=None, help="Exact checkpoint directory")
    args = parser.parse_args()

    if args.checkpoint:
        raise SystemExit("train_ubnormal_pose_validate_corrected_gt.py trains from scratch; do not pass --checkpoint")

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
    model.to(args.device)

    tb_dir = os.path.join(args.run_dir, "tensorboard") if args.run_dir else None
    writer = SummaryWriter(log_dir=tb_dir)

    trainer = UBnormalCorrectedValidationTrainer(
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
