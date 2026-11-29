"""Optuna hyperparameter search for TwoComponentEclip (dilated CNN backbone).

Searches over model width, depth, dropout, learning rate, weight decay,
batch size, crop length, and affinity-head beta weight.

``--likelihood {nb,poisson}`` is fixed across all trials (changes model
architecture) and is saved in the checkpoint args so predict_two_component.py
can load the result directly.

The objective is ``val_spearman`` (distribution head Spearman vs normalised
counts).  Checkpoint selection within each trial uses the best Spearman epoch.

No ``mamba-ssm`` dependency — CPU-compatible.

Persistence: pass ``--storage sqlite:///tune_two_component.db`` to survive
restarts and inspect results with ``optuna-dashboard``.

Example
-------
    python src/tune_two_component.py \\
        --train data/train_SRR18281067_1.pp.to_genome.3UTR.all_chrs_except_chr10.tsv \\
        --val   data/test_SRR18281067_1.pp.to_genome.3UTR.only_chr10.tsv \\
        --n-trials 50 --epochs-per-trial 8
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import optuna
import torch
from torch.utils.data import DataLoader

from data import EclipDataset, dedup_records, iter_records, pad_collate
from train_two_component import (
    TwoComponentEclip,
    two_component_loss,
    evaluate_two_component,
)


# ---------------------------------------------------------------------------
# Best-params callback
# ---------------------------------------------------------------------------

class BestParamsCallback:
    """Write a JSON snapshot of the best trial after each improvement."""

    def __init__(self, best_ckpt: dict, json_path: Path) -> None:
        self._best = best_ckpt
        self._json_path = json_path

    def __call__(self, study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if trial.state != optuna.trial.TrialState.COMPLETE:
            return
        try:
            if study.best_trial.number != trial.number:
                return
        except ValueError:
            return
        record = {
            "trial":        trial.number,
            "spearman":     self._best["spearman"],
            "mi":           self._best["mi"],
            "loss":         self._best["loss"],
            "nll":          self._best["nll"],
            "affinity_nll": self._best["affinity_nll"],
            "params":       self._best["params"],
            "timestamp":    datetime.now(timezone.utc).isoformat(),
            "study_name":   study.study_name,
        }
        self._json_path.parent.mkdir(parents=True, exist_ok=True)
        self._json_path.write_text(json.dumps(record, indent=2))


# ---------------------------------------------------------------------------
# Optuna objective
# ---------------------------------------------------------------------------

def build_objective(train_records, val_records, args, device, best_ckpt):
    def objective(trial: optuna.Trial) -> float:
        channels     = trial.suggest_categorical("channels",     [32, 64, 128, 256])
        n_blocks     = trial.suggest_int(        "n_blocks",     4, 12)
        kernel_size  = trial.suggest_categorical("kernel_size",  [3, 5, 7, 9, 11])
        norm         = trial.suggest_categorical("norm",         ["batch", "layer"])
        dropout      = trial.suggest_float(      "dropout",      0.0, 0.5)
        beta         = trial.suggest_float(      "beta",         0.01, 1.0, log=True)
        lr           = trial.suggest_float(      "lr",           1e-4, 1e-2, log=True)
        weight_decay = trial.suggest_float(      "weight_decay", 1e-7, 1e-3, log=True)
        batch_size   = trial.suggest_categorical("batch_size",   [16, 32, 64])
        crop_len     = trial.suggest_categorical("crop_len",     [128, 256, 512, 1024])

        train_ds = EclipDataset.from_records(
            train_records, crop_len=crop_len, log_transform=False,
            count_weighted_crop=args.count_weighted_crop,
            crop_weight_alpha=args.crop_weight_alpha,
            tail_crop=args.tail_crop,
        )
        if len(train_ds) < batch_size:
            raise optuna.TrialPruned()
        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True,
            num_workers=args.num_workers, collate_fn=pad_collate,
            pin_memory=(device.type == "cuda"), drop_last=True,
        )
        if len(train_loader) == 0:
            raise optuna.TrialPruned()

        val_crop = args.val_crop_len if args.val_crop_len is not None else crop_len
        val_ds = EclipDataset.from_records(
            val_records,
            crop_len=val_crop if (args.val_count_weighted_crop or args.val_tail_crop) else None,
            count_weighted_crop=args.val_count_weighted_crop,
            tail_crop=args.val_tail_crop,
            crop_weight_alpha=args.crop_weight_alpha,
            log_transform=False,
        )
        val_loader = DataLoader(
            val_ds, batch_size=args.val_batch_size, shuffle=False,
            num_workers=args.num_workers, collate_fn=pad_collate,
            pin_memory=(device.type == "cuda"),
        )

        model = TwoComponentEclip(
            channels=channels,
            n_cnn_blocks=n_blocks,
            kernel_size=kernel_size,
            dropout=dropout,
            norm=norm,
            likelihood=args.likelihood,
            nb_theta=args.nb_theta,
        ).to(device)
        optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optim, T_max=args.epochs_per_trial * len(train_loader),
        )

        ckpt_metric    = args.checkpoint_metric
        best_val       = float("-inf")
        best_spearman  = float("nan")
        best_mi        = float("nan")
        best_loss      = float("nan")
        best_nll       = float("nan")
        best_aff_nll   = float("nan")
        best_state     = None

        for epoch in range(1, args.epochs_per_trial + 1):
            model.train()
            for x, y, m in train_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                m = m.to(device, non_blocking=True)
                dist_logits, affinity = model(x, m)
                loss = two_component_loss(
                    dist_logits, affinity, y, m,
                    beta=beta, log_theta=model.log_theta,
                )
                optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
                sched.step()

            metrics = evaluate_two_component(
                model, val_loader, device, beta=beta, log_theta=model.log_theta,
            )
            val          = metrics[ckpt_metric]
            spearman_val = metrics["spearman"]
            mi_val       = metrics["mi"]

            trial.report(
                val if not math.isnan(val) else float("-inf"), epoch,
            )
            if trial.should_prune():
                raise optuna.TrialPruned()

            if not math.isnan(val) and val > best_val:
                best_val      = val
                best_spearman = spearman_val
                best_mi       = mi_val
                best_loss     = metrics["loss"]
                best_nll      = metrics["nll"]
                best_aff_nll  = metrics["affinity_nll"]
                best_state    = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if best_val > best_ckpt["val_metric"] and best_state is not None:
            best_ckpt.update({
                "val_metric":  best_val,
                "spearman":    best_spearman,
                "mi":          best_mi,
                "loss":        best_loss,
                "nll":         best_nll,
                "affinity_nll": best_aff_nll,
                "state":       best_state,
                "params":      dict(trial.params),
            })

        return best_val

    return objective


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        description="Optuna hyperparameter search for TwoComponentEclip.",
    )
    p.add_argument("--train",            required=True)
    p.add_argument("--val",              required=True)
    p.add_argument("--out",              default="checkpoints/eclip_two_component_best.pt")
    p.add_argument("--n-trials",         type=int, default=50)
    p.add_argument("--epochs-per-trial", type=int, default=8)
    p.add_argument("--n-startup-trials", type=int, default=10)
    p.add_argument("--study-name",       default="eclip_two_component_tune")
    p.add_argument("--storage",          default="sqlite:///checkpoints/tune_two_component.db")
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--checkpoint-metric",
                   choices=["spearman", "pearson", "mi"], default="spearman",
                   help="Validation metric used to select the best checkpoint. "
                        "'mi' may be preferable when output vectors are used as "
                        "features for a downstream model.")
    p.add_argument("--num-workers",      type=int, default=2)
    p.add_argument("--val-batch-size",   type=int, default=4,
                   help="Keep small — full sequences forwarded in one pass for eval.")
    p.add_argument("--seed",             type=int, default=0)
    p.add_argument("--verbose",          action="store_true")
    p.add_argument("--likelihood",       choices=["nb", "poisson"], default="nb",
                   help="Count likelihood for the affinity head (fixed across all trials).")
    p.add_argument("--nb-theta",         type=float, default=None,
                   help="Fix the NB dispersion θ (fixed across all trials). "
                        "If omitted, θ is a learned parameter in each trial.")
    p.add_argument("--count-weighted-crop", action="store_true")
    p.add_argument("--crop-weight-alpha",   type=float, default=1.0)
    p.add_argument("--val-count-weighted-crop", action="store_true",
                   help="Use count-weighted crops on the validation set. "
                        "Requires --val-crop-len.")
    p.add_argument("--tail-crop",            action="store_true",
                   help="Always take the last crop-len bases of each transcript "
                        "(useful when input is full transcripts and the 3\' end "
                        "is the region of interest). Mutually exclusive with "
                        "--center-on-max and --count-weighted-crop.")
    p.add_argument("--val-tail-crop",        action="store_true",
                   help="Apply tail-crop on the validation/test set. "
                        "Mutually exclusive with --val-center-on-max and "
                        "--val-count-weighted-crop.")
    p.add_argument("--val-crop-len",        type=int, default=None,
                   help="Override the val crop length when --val-count-weighted-crop "
                        "or --val-tail-crop is used. Defaults to each trial's crop_len.")
    args = p.parse_args()

    if not args.verbose:
        optuna.logging.set_verbosity(optuna.logging.WARNING)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    print(f"Device: {device}  likelihood: {args.likelihood}")

    print("Loading training records …")
    train_records = dedup_records(list(iter_records(args.train)), label="train")
    print(f"  {len(train_records)} training records")

    val_records = dedup_records(list(iter_records(args.val)), label="val")
    print(f"  {len(val_records)} val records")

    best_ckpt: dict = {
        "val_metric": float("-inf"), "spearman": float("nan"), "mi": float("nan"),
        "loss": float("nan"),
        "nll": float("nan"), "affinity_nll": float("nan"),
        "state": None, "params": None,
    }

    study = optuna.create_study(
        direction="maximize",
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=args.n_startup_trials, n_warmup_steps=2,
        ),
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        study_name=args.study_name,
        storage=args.storage,
        load_if_exists=True,
    )

    json_path = Path(args.out).with_suffix(".json")
    callback = BestParamsCallback(best_ckpt, json_path)

    print(f"\nRunning {args.n_trials} trials × {args.epochs_per_trial} epochs …")
    print(f"Optuna study DB : {args.storage}")
    print(f"Best-params JSON: {json_path}")
    study.optimize(
        build_objective(train_records, val_records, args, device, best_ckpt),
        n_trials=args.n_trials,
        show_progress_bar=True,
        callbacks=[callback],
    )

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned    = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    print(f"\n{'=' * 60}")
    print(f"Trials: {len(completed)} completed, {len(pruned)} pruned")
    print(
        f"Best trial #{study.best_trial.number}  "
        f"val {args.checkpoint_metric} = {study.best_value:.4f}  "
        f"val loss = {best_ckpt['loss']:.4f}  "
        f"val NLL = {best_ckpt['nll']:.4f}  "
        f"affinity NLL = {best_ckpt['affinity_nll']:.4f}"
    )
    print("Best hyperparameters:")
    for k, v in study.best_params.items():
        print(f"  {k:20s} = {v}")

    if best_ckpt["state"] is not None:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        bp = best_ckpt["params"]
        torch.save(
            {
                "model_state": best_ckpt["state"],
                "args": {
                    "channels":    bp["channels"],
                    "n_blocks":    bp["n_blocks"],
                    "kernel_size": bp["kernel_size"],
                    "dropout":     bp["dropout"],
                    "norm":        bp["norm"],
                    "likelihood":  args.likelihood,
                    "nb_theta":    args.nb_theta,
                    "model_type":  "two_component",
                },
                "val_metrics": {
                    "spearman":    best_ckpt["spearman"],
                    "mi":          best_ckpt["mi"],
                    "loss":        best_ckpt["loss"],
                    "nll":         best_ckpt["nll"],
                    "affinity_nll": best_ckpt["affinity_nll"],
                },
                "epoch":         args.epochs_per_trial,
                "optuna_params": bp,
            },
            out_path,
        )
        print(f"\nBest checkpoint saved → {out_path}")
    else:
        print("\nNo checkpoint saved (all trials pruned or failed).")

    bp = study.best_params
    print(f"\npython src/train_two_component.py \\")
    print(f"    --train {args.train} \\")
    print(f"    --val   {args.val} \\")
    print(f"    --channels   {bp['channels']} \\")
    print(f"    --n-blocks   {bp['n_blocks']} \\")
    print(f"    --kernel-size {bp['kernel_size']} \\")
    print(f"    --norm       {bp['norm']} \\")
    print(f"    --dropout    {bp['dropout']:.4f} \\")
    print(f"    --beta       {bp['beta']:.4f} \\")
    print(f"    --lr         {bp['lr']:.2e} \\")
    print(f"    --weight-decay {bp['weight_decay']:.2e} \\")
    print(f"    --batch-size {bp['batch_size']} \\")
    print(f"    --crop-len   {bp['crop_len']} \\")
    print(f"    --likelihood {args.likelihood}", end="")
    if args.nb_theta is not None:
        print(f" \\\n    --nb-theta   {args.nb_theta}", end="")
    if args.count_weighted_crop:
        print(f" \\\n    --count-weighted-crop", end="")
        if args.crop_weight_alpha != 1.0:
            print(f" \\\n    --crop-weight-alpha {args.crop_weight_alpha}", end="")
    print()


if __name__ == "__main__":
    main()
