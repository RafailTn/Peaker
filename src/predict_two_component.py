"""Predict per-base AGO2-eCLIP profile with a TwoComponentEclip checkpoint.

Outputs a TSV with one row per input record and five columns:

    chrom  start  end  transcript  log_affinity  predicted_probs  predicted_counts

``log_affinity``      — scalar log-rate from the affinity head.
                        Total expected reads = exp(log_affinity).

``predicted_probs``   — comma-separated per-base probabilities (softmax of the
                        distribution head logits), summing to 1.0 per sequence.
                        Comparable to the output of all other predict scripts.

``predicted_counts``  — comma-separated absolute count predictions:
                        exp(log_affinity) * predicted_probs[i].
                        Represents the model's best estimate of read depth at
                        each position on an absolute (not relative) scale.

Deduplication is by nucleotide sequence (first occurrence kept), matching the
behaviour of EclipDataset during training.

Example
-------
    python src/predict_two_component.py \\
        --checkpoint checkpoints/eclip_two_component.pt \\
        --tsv data/test_SRR18281067_1.pp.to_genome.3UTR.only_chr10.tsv \\
        --out predictions/test_chr10_two_component.tsv
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data import SEQ_COL, VAL_COL, encode_sequence, parse_values
from train_two_component import TwoComponentEclip

csv.field_size_limit(sys.maxsize)


@torch.no_grad()
def predict_sequence(
    model: TwoComponentEclip,
    seq: str,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (log_affinity, probs, predicted_counts) for one sequence.

    The full sequence is forwarded in a single pass so the attention pool
    for the affinity head has complete context.  For very long sequences
    (> ~10 kb) you may need to reduce memory usage by processing on CPU.
    """
    x = torch.from_numpy(encode_sequence(seq)).unsqueeze(0).to(device)  # (1, 4, L)
    # mask: all ones — no padding in single-sequence inference
    mask = torch.ones(1, len(seq), device=device)

    dist_logits, affinity = model(x, mask)

    log_aff = float(affinity.squeeze())
    probs   = dist_logits.squeeze(0).softmax(dim=0).cpu().numpy()  # (L,)
    counts  = np.exp(log_aff) * probs                              # (L,)
    return log_aff, probs, counts


def main() -> None:
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tsv",        required=True)
    p.add_argument("--out",        required=True)
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--decimals", type=int, default=6,
                   help="Decimal places for predicted_probs and predicted_counts.")
    args = p.parse_args()

    device = torch.device(args.device)
    ckpt   = torch.load(args.checkpoint, map_location=device)
    margs  = ckpt.get("args", {})

    mtype = margs.get("model_type")
    if mtype != "two_component":
        raise SystemExit(
            f"This script only loads checkpoints with model_type='two_component'; "
            f"got model_type={mtype!r}."
        )

    model = TwoComponentEclip(
        channels=margs.get("channels",       128),
        n_cnn_blocks=margs.get("n_blocks",   8),
        kernel_size=margs.get("kernel_size", 7),
        norm=margs.get("norm",               "batch"),
        # Default Poisson for back-compat with checkpoints saved before NB was wired in;
        # new checkpoints save likelihood="nb" in args.
        likelihood=margs.get("likelihood",   "poisson"),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    if model.log_theta is not None:
        print(f"NB dispersion θ = {model.log_theta.exp().item():.3f}")
    print(f"Loaded checkpoint from epoch {ckpt.get('epoch')} "
          f"val_metrics={ckpt.get('val_metrics')}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    n_in = n_out = n_dup = 0
    seen_seqs: set[str] = set()
    fmt = f"%.{args.decimals}f"

    # Accumulators for reference metrics (distribution head, nonzero seqs)
    s_p = s_t = s_pp = s_tt = s_pt = 0.0
    n_pos = 0
    # Affinity Pearson accumulators
    aff_pred: list[float] = []
    aff_true: list[float] = []

    with open(args.tsv, "r", newline="") as fin, \
         open(args.out, "w", newline="") as fout:
        reader = csv.reader(fin, delimiter="\t")
        writer = csv.writer(fout, delimiter="\t")
        writer.writerow([
            "chrom", "start", "end", "transcript",
            "log_affinity", "predicted_probs", "predicted_counts",
        ])

        for row in reader:
            n_in += 1
            if len(row) <= SEQ_COL:
                continue
            seq = row[SEQ_COL]
            if not seq:
                continue
            if seq in seen_seqs:
                n_dup += 1
                continue
            seen_seqs.add(seq)

            log_aff, probs, counts = predict_sequence(model, seq, device)

            writer.writerow([
                row[0],
                row[1] if len(row) > 1 else "",
                row[2] if len(row) > 2 else "",
                row[3] if len(row) > 3 else "",
                f"{log_aff:.{args.decimals}f}",
                ",".join(fmt % v for v in probs),
                ",".join(fmt % v for v in counts),
            ])
            n_out += 1

            # Reference metrics when ground-truth counts are available
            if len(row) > VAL_COL and row[VAL_COL]:
                truth = parse_values(row[VAL_COL])
                if truth.shape[0] == probs.shape[0]:
                    N = float(truth.sum())
                    aff_pred.append(log_aff)
                    aff_true.append(math.log1p(N))

                    if N > 0:
                        truth_norm = truth / N
                        n_pos += truth.shape[0]
                        s_p   += float(probs.sum())
                        s_t   += float(truth_norm.sum())
                        s_pp  += float((probs * probs).sum())
                        s_tt  += float((truth_norm * truth_norm).sum())
                        s_pt  += float((probs * truth_norm).sum())

    if n_dup:
        print(f"  Skipped {n_dup} duplicate sequences (kept first occurrence).")
    print(f"Wrote {n_out}/{n_in} records → {args.out}")

    # ── distribution head Pearson ──────────────────────────────────────────
    if n_pos > 0:
        var_p   = s_pp / n_pos - (s_p / n_pos) ** 2
        var_t   = s_tt / n_pos - (s_t / n_pos) ** 2
        cov     = s_pt / n_pos - (s_p / n_pos) * (s_t / n_pos)
        pearson = cov / math.sqrt(max(var_p * var_t, 1e-12))
        print(f"Distribution head  — Pearson R vs normalised counts: {pearson:.4f}")

    # ── affinity head Pearson ──────────────────────────────────────────────
    if len(aff_pred) >= 2:
        ap = np.array(aff_pred);  at = np.array(aff_true)
        ap_c = ap - ap.mean();    at_c = at - at.mean()
        cov   = float((ap_c * at_c).mean())
        std_p = float(np.sqrt((ap_c ** 2).mean()))
        std_t = float(np.sqrt((at_c ** 2).mean()))
        aff_pearson = cov / max(std_p * std_t, 1e-12)
        print(f"Affinity head      — Pearson R (log-rate vs log1p(N)): {aff_pearson:.4f}")


if __name__ == "__main__":
    main()
