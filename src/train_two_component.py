"""Train a two-component eCLIP model on AGO2-eCLIP per-base counts.

Architecture: shared backbone → two heads.

  Distribution head  — per-position logits softmaxed to a probability
                       distribution over sequence positions.
                       Answers: *where* does AGO2 bind?

  Affinity head      — attention-pooled backbone → scalar log-rate ``a``,
                       so expected total reads = exp(a).
                       Answers: *how much* does AGO2 bind?

Joint prediction: expected counts at position i = exp(a) * softmax(d)[i].

The backbone is a pure dilated residual CNN tower (CPU-compatible, same
building blocks as ``train_simple.py``).

Loss decomposition
------------------
From the independent-Poisson product model (rate λ_i = exp(a) · p_i):

    L = Poisson_NLL(a, N) + multinomial_NLL(d, y)

where N = Σ y_i.  Summing independent-Poisson NLLs over positions gives
exactly this two-term factorisation.  Consequently:

  * Zero-count sequences contribute **zero gradient** to the distribution
    head (multinomial gradient = N·(p − y_norm), which is 0 when N = 0).
  * Zero-count sequences contribute **positive gradient** to the affinity
    head (Poisson gradient = exp(a) − 0 = exp(a), pushing a toward −∞,
    correctly predicting zero total binding).

No manual exclusion filter is needed — the structure of the loss handles
it automatically.

Example
-------
    python src/train_two_component.py \\
        --train data/train_SRR18281067_1.pp.to_genome.3UTR.all_chrs_except_chr10.tsv \\
        --val   data/test_SRR18281067_1.pp.to_genome.3UTR.only_chr10.tsv \\
        --out   checkpoints/eclip_two_component.pt

    # 5-fold chromosome CV:
    python src/train_two_component.py \\
        --train data/train_SRR18281067_1.pp.to_genome.3UTR.all_chrs_except_chr10.tsv \\
        --val   data/test_SRR18281067_1.pp.to_genome.3UTR.only_chr10.tsv \\
        --out   checkpoints/eclip_two_component.pt \\
        --kfold 5
"""

from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr as _spearmanr
from sklearn.feature_selection import mutual_info_regression as _mi_regression
from torch.utils.data import DataLoader

from data import EclipDataset, dedup_records, iter_records, pad_collate
from metrics import (
    batch_correlation_stats,
    multinomial_nll,
    nb_scalar_nll,
    _per_seq_pearson,
    _MIN_VALID_POSITIONS,
)


# ---------------------------------------------------------------------------
# Model building blocks (inline to avoid mamba_ssm dependency)
# ---------------------------------------------------------------------------

class _LayerNorm1d(nn.Module):
    """LayerNorm for (B, C, L) conv tensors: normalises over the channel dim."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class DilatedResBlock(nn.Module):
    """Pre-activation dilated residual block."""

    def __init__(self, channels: int, dilation: int, kernel_size: int = 3,
                 dropout: float = 0.1, norm: str = "batch") -> None:
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        norm_cls = _LayerNorm1d if norm == "layer" else nn.BatchNorm1d
        self.net = nn.Sequential(
            norm_cls(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size,
                      padding=pad, dilation=dilation),
            norm_cls(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, 1),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class AttentionPool(nn.Module):
    """Soft attention pooling over sequence positions: (B, C, L) → (B, C).

    Learns a scalar score per position from the backbone features, softmax-
    normalises over valid positions, and returns the weighted sum.  This lets
    the affinity head concentrate on the most binding-relevant positions when
    estimating total read count rather than averaging uniformly.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.score = nn.Conv1d(channels, 1, 1, bias=True)

    def forward(self, h: torch.Tensor,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        scores  = self.score(h).squeeze(1)                    # (B, L)
        if mask is not None:
            scores = scores.masked_fill(~mask.bool(), float("-inf"))
        weights = torch.nan_to_num(scores.softmax(dim=-1), nan=0.0)  # (B, L)
        return (h * weights.unsqueeze(1)).sum(dim=-1)         # (B, C)


class TwoComponentEclip(nn.Module):
    """Two-component eCLIP model: shared backbone + distribution head + affinity head.

    Distribution head: ``Conv1d(C→1)`` → per-position logits softmaxed to a
    probability distribution over positions.

    Affinity head: :class:`AttentionPool` → ``LayerNorm → GELU → Linear(C→1)``
    → scalar log-rate ``a``.  Expected total reads = ``exp(a)``.

    Joint absolute-count prediction: ``exp(a) * softmax(dist_logits)``.

    Backbone: stem Conv1d → N × :class:`DilatedResBlock` (dilations 1, 2, 4, …,
    2^(n-1)), CPU-compatible.

    Parameters
    ----------
    channels:
        Uniform channel width.
    n_cnn_blocks:
        Number of dilated CNN blocks.
    kernel_size:
        Stem convolution kernel size.
    dropout:
        Dropout in CNN blocks.
    norm:
        Normalisation in CNN blocks and the distribution head: ``"batch"``
        or ``"layer"``.  The affinity head always uses LayerNorm.
    """

    def __init__(
        self,
        channels: int = 128,
        n_cnn_blocks: int = 8,
        kernel_size: int = 7,
        dropout: float = 0.1,
        norm: str = "batch",
        likelihood: str = "nb",
        nb_theta: float | None = None,
    ) -> None:
        super().__init__()
        if likelihood not in ("nb", "poisson"):
            raise ValueError(f"likelihood must be 'nb' or 'poisson', got {likelihood!r}")
        norm_cls  = _LayerNorm1d if norm == "layer" else nn.BatchNorm1d
        self.stem = nn.Conv1d(4, channels, kernel_size, padding="same")

        self.tower = nn.ModuleList([
            DilatedResBlock(channels, dilation=2 ** i,
                            kernel_size=3, dropout=dropout, norm=norm)
            for i in range(n_cnn_blocks)
        ])

        # Distribution head — per-position logits
        self.dist_head = nn.Sequential(
            norm_cls(channels),
            nn.GELU(),
            nn.Conv1d(channels, 1, 1),
        )

        # Affinity head — scalar log-rate
        self.attn_pool     = AttentionPool(channels)
        self.affinity_head = nn.Sequential(
            nn.LayerNorm(channels),
            nn.GELU(),
            nn.Linear(channels, 1),
        )

        # Negative-Binomial dispersion (shared across sequences).  θ = exp(log_theta).
        # When nb_theta is given it is fixed (buffer); otherwise it is a learned
        # parameter initialised at log_theta=0 ⇒ θ=1 (heavily overdispersed).
        self.likelihood = likelihood
        if likelihood == "nb":
            if nb_theta is not None:
                self.register_buffer("log_theta", torch.tensor([math.log(nb_theta)]))
            else:
                self.log_theta = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("log_theta", None)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x: (B, 4, L), mask: (B, L) or None
        h = self.stem(x)
        for block in self.tower:
            h = block(h)

        dist_logits = self.dist_head(h).squeeze(1)            # (B, L)
        pooled      = self.attn_pool(h, mask)                 # (B, C)
        affinity    = self.affinity_head(pooled).squeeze(-1)  # (B,)
        return dist_logits, affinity


# ---------------------------------------------------------------------------
# Loss functions
# ---------------------------------------------------------------------------

def affinity_poisson_nll(
    affinity: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Poisson NLL for the scalar affinity head.

    Models total reads N ~ Poisson(exp(a)).  Includes all sequences
    (including zero-count) — for N=0 the loss is exp(a) + 0, pushing
    a toward −∞ (zero expected binding), which is the correct behaviour.

    Includes ``lgamma(N+1)`` so the loss is always ≥ 0 with its minimum
    at ``a = log(N)``.  The lgamma term is constant w.r.t. model
    parameters so gradients are unchanged.
    """
    N = (target * mask).sum(dim=-1)                           # (B,)
    per_seq = affinity.exp() - N * affinity + torch.lgamma(N + 1)
    return per_seq.mean()


def affinity_nb_nll(
    affinity: torch.Tensor,
    log_theta: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Negative-Binomial NLL for the scalar affinity head.

    Models N ~ NB(μ = exp(a), θ = exp(log_theta)) so that ``Var[N] = μ + μ²/θ``.
    This is the right likelihood for overdispersed sequencing counts; Poisson
    is the limit ``θ → ∞`` and is almost always too tight for eCLIP data.

    Zero-count sequences are handled naturally (NLL is finite and pushes
    ``a`` toward −∞ exactly as in the Poisson case).
    """
    N = (target * mask).sum(dim=-1)                           # (B,)
    return nb_scalar_nll(affinity, log_theta, N)


def two_component_loss(
    dist_logits: torch.Tensor,
    affinity: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    beta: float = 0.1,
    log_theta: torch.Tensor | None = None,
) -> torch.Tensor:
    """multinomial_nll(distribution) + beta * affinity_nll(affinity).

    The affinity term is Negative-Binomial when ``log_theta`` is provided
    (recommended for overdispersed counts) and Poisson otherwise.

    The multinomial term is normalised by total counts and naturally
    contributes zero gradient on zero-count sequences.  The affinity term
    covers all sequences and provides the only learning signal for the
    affinity head on zero-count inputs.

    Because the multinomial is the conditional likelihood of positions given
    the total count, switching the count likelihood (Poisson → NB) does not
    alter the multinomial term: the factorisation
    ``p(y) = p(N) · p(y | N)`` holds for any count distribution.
    """
    if log_theta is not None:
        aff = affinity_nb_nll(affinity, log_theta, target, mask)
    else:
        aff = affinity_poisson_nll(affinity, target, mask)
    return multinomial_nll(dist_logits, target, mask) + beta * aff


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_two_component(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    beta: float = 0.1,
    log_theta: torch.Tensor | None = None,
) -> dict:
    """Evaluate both heads on a full-sequence validation set.

    No tiling — the full sequence is forwarded in one pass so that the
    attention pool for the affinity head sees the complete context.  Use
    a small ``--val-batch-size`` (default 4) for long sequences.

    Parameters
    ----------
    log_theta : optional learnable log-dispersion (``θ = exp(log_theta)``)
        from the model.  When provided, the affinity NLL is Negative
        Binomial; otherwise it falls back to Poisson.

    Returns
    -------
    dict with keys:
        ``loss``             — primary metric (nll + beta * affinity_nll)
        ``nll``              — pure multinomial NLL (distribution head)
        ``affinity_nll``     — Poisson or NB NLL (affinity head, all sequences)
        ``pearson``          — per-sequence Pearson of probs vs y_norm
        ``spearman``         — per-sequence Spearman of probs vs y_norm
        ``affinity_pearson`` — Pearson of predicted log-rate vs log1p(N)
    """
    model.eval()
    total_nll     = 0.0;  n_seqs     = 0
    total_aff_nll = 0.0;  n_seqs_all = 0
    pearson_sum   = 0.0;  pearson_n  = 0
    spearman_sum  = 0.0;  spearman_n = 0
    mi_sum        = 0.0;  mi_n       = 0
    aff_pred: list[float] = []
    aff_true: list[float] = []

    for x, y, m in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        m = m.to(device, non_blocking=True)

        dist_logits, affinity = model(x, m)

        # ── distribution head ──────────────────────────────────────────────
        masked_dist = dist_logits.masked_fill(~m.bool(), float("-inf"))
        log_probs   = F.log_softmax(masked_dist, dim=-1)
        log_probs   = log_probs.masked_fill(~m.bool(), 0.0)
        probs       = log_probs.exp()

        total_weights = (y * m).sum(dim=-1)                   # (B,)
        valid         = total_weights > 0

        if valid.any():
            nll_per_seq  = -(y * log_probs).sum(dim=-1)
            total_nll   += float(
                (nll_per_seq[valid] / total_weights[valid].clamp_min(1e-8)).sum()
            )
            n_seqs += int(valid.sum())

            probs_v = probs[valid]
            y_v     = y[valid]
            m_v     = m[valid]
            y_norm  = y_v / total_weights[valid].unsqueeze(1).clamp_min(1e-8)

            sum_r, n_r = _per_seq_pearson(probs_v, y_norm, m_v)
            pearson_sum += sum_r
            pearson_n   += n_r

            for i in range(probs_v.shape[0]):
                vp = m_v[i].bool()
                if int(vp.sum()) < _MIN_VALID_POSITIONS:
                    continue
                p_i = probs_v[i][vp].cpu().numpy()
                y_i = y_norm[i][vp].cpu().numpy()
                r_s = float(_spearmanr(p_i, y_i)[0])
                if not math.isnan(r_s):
                    spearman_sum += r_s
                    spearman_n   += 1
                mi_val = float(_mi_regression(p_i.reshape(-1, 1), y_i,
                                              n_neighbors=3, random_state=0)[0])
                if not math.isnan(mi_val):
                    mi_sum += mi_val
                    mi_n   += 1

        # ── affinity head (NB if log_theta given, else Poisson) ────────────
        N = total_weights                                      # (B,) — reuse
        if log_theta is not None:
            theta  = log_theta.exp()
            log_tm = torch.log(theta + affinity.exp())
            per_seq_aff = -(
                torch.lgamma(N + theta)
                - torch.lgamma(theta)
                - torch.lgamma(N + 1)
                + theta * (log_theta - log_tm)
                + N     * (affinity  - log_tm)
            )
        else:
            per_seq_aff = affinity.exp() - N * affinity + torch.lgamma(N + 1)
        total_aff_nll += float(per_seq_aff.sum())
        n_seqs_all    += x.shape[0]

        aff_pred.extend(affinity.cpu().tolist())
        aff_true.extend(torch.log1p(N).cpu().tolist())

    if n_seqs == 0:
        nan = float("nan")
        return {"loss": nan, "nll": nan, "affinity_nll": nan,
                "pearson": nan, "spearman": nan, "affinity_pearson": nan}

    nll          = total_nll / n_seqs
    affinity_nll = total_aff_nll / max(n_seqs_all, 1)
    loss_val     = nll + beta * affinity_nll
    pearson      = pearson_sum  / pearson_n  if pearson_n  > 0 else float("nan")
    spearman     = spearman_sum / spearman_n if spearman_n > 0 else float("nan")
    mi           = mi_sum       / mi_n       if mi_n       > 0 else float("nan")

    # Affinity Pearson: predicted log-rate vs log1p(N)
    if len(aff_pred) >= 2:
        ap = np.array(aff_pred);    at = np.array(aff_true)
        ap_c = ap - ap.mean();      at_c = at - at.mean()
        cov   = float((ap_c * at_c).mean())
        std_p = float(np.sqrt((ap_c ** 2).mean()))
        std_t = float(np.sqrt((at_c ** 2).mean()))
        affinity_pearson = cov / max(std_p * std_t, 1e-12)
    else:
        affinity_pearson = float("nan")

    return {
        "loss":             loss_val,
        "nll":              nll,
        "affinity_nll":     affinity_nll,
        "pearson":          pearson,
        "spearman":         spearman,
        "mi":               mi,
        "affinity_pearson": affinity_pearson,
    }


# ---------------------------------------------------------------------------
# K-fold helper
# ---------------------------------------------------------------------------

def make_chromosome_folds(records, k):
    by_chrom = defaultdict(list)
    for r in records:
        by_chrom[r.chrom].append(r)
    chroms = sorted(by_chrom)
    folds = [[] for _ in range(k)]
    fold_chroms = [[] for _ in range(k)]
    for i, chrom in enumerate(chroms):
        folds[i % k].extend(by_chrom[chrom])
        fold_chroms[i % k].append(chrom)
    return folds, fold_chroms


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def run_training(model, train_loader, val_loader, args, device, out_path):
    """Full training loop; saves the best checkpoint by val Spearman."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(
        "  Note: train_loss uses softmax over the crop window "
        f"({args.crop_len} bp); val_nll uses softmax over the full "
        "sequence — scales differ. Use val_pearson for cross-epoch comparison."
    )

    optim = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    total_steps  = args.epochs * max(1, len(train_loader))
    warmup_steps = min(args.warmup_steps, total_steps - 1)
    if warmup_steps > 0:
        sched = torch.optim.lr_scheduler.SequentialLR(
            optim,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(
                    optim, start_factor=1e-8, end_factor=1.0,
                    total_iters=warmup_steps,
                ),
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    optim, T_max=total_steps - warmup_steps,
                ),
            ],
            milestones=[warmup_steps],
        )
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            optim, T_max=total_steps,
        )

    ckpt_metric = getattr(args, "checkpoint_metric", "spearman")
    best_val    = float("-inf")
    best_metrics = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0;  seen = 0
        tr_pearson_sum  = 0.0;  tr_pearson_n  = 0
        tr_spearman_sum = 0.0;  tr_spearman_n = 0

        for step, (x, y, m) in enumerate(train_loader, 1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)

            dist_logits, affinity = model(x, m)
            loss = two_component_loss(
                dist_logits, affinity, y, m,
                beta=args.beta, log_theta=model.log_theta,
            )

            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            sched.step()

            running += loss.item() * x.size(0)
            seen    += x.size(0)

            # Correlation stats on the distribution head only
            ps, pn, ss, sn = batch_correlation_stats(dist_logits, y, m)
            tr_pearson_sum  += ps;  tr_pearson_n  += pn
            tr_spearman_sum += ss;  tr_spearman_n += sn

            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{len(train_loader)} "
                      f"loss={running / seen:.4f}")

        train_loss     = running / max(seen, 1)
        train_pearson  = tr_pearson_sum  / tr_pearson_n  if tr_pearson_n  > 0 else float("nan")
        train_spearman = tr_spearman_sum / tr_spearman_n if tr_spearman_n > 0 else float("nan")

        metrics = evaluate_two_component(
            model, val_loader, device,
            beta=args.beta, log_theta=model.log_theta,
        )
        dt = time.time() - t0

        log = (
            f"[epoch {epoch:02d}] "
            f"train_loss={train_loss:.4f} "
            f"train_pearson={train_pearson:.4f} "
            f"train_spearman={train_spearman:.4f} "
            f"val_loss={metrics['loss']:.4f} "
            f"val_nll={metrics['nll']:.4f} "
            f"val_affinity_nll={metrics['affinity_nll']:.4f} "
            f"val_pearson={metrics['pearson']:.4f} "
            f"val_spearman={metrics['spearman']:.4f} "
            f"val_mi={metrics['mi']:.4f} "
            f"val_affinity_pearson={metrics['affinity_pearson']:.4f}"
        )
        if model.log_theta is not None:
            log += f" nb_theta={model.log_theta.exp().item():.3f}"
        log += f"  ({dt:.1f}s)"
        print(log)

        val = metrics.get(ckpt_metric, float("nan"))
        if not math.isnan(val) and val > best_val:
            best_val     = val
            best_metrics = metrics
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "args":        vars(args),
                    "val_metrics": metrics,
                    "epoch":       epoch,
                },
                out_path,
            )
            print(f"  saved best checkpoint → {out_path}")

    return best_metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    # ── data ──────────────────────────────────────────────────────────────
    p.add_argument("--train", required=True)
    p.add_argument("--val",   required=True,
                   help="Validation TSV. With --kfold this becomes the final "
                        "held-out test set.")
    p.add_argument("--out",   default="checkpoints/eclip_two_component.pt")

    # ── training ──────────────────────────────────────────────────────────
    p.add_argument("--kfold",               type=int,   default=0)
    p.add_argument("--crop-len",            type=int,   default=256)
    p.add_argument("--center-on-max",       action="store_true")
    p.add_argument("--count-weighted-crop", action="store_true")
    p.add_argument("--crop-weight-alpha",   type=float, default=1.0)
    p.add_argument("--val-center-on-max",   action="store_true")
    p.add_argument("--val-count-weighted-crop", action="store_true",
                   help="Use count-weighted crops on the validation/test set "
                        "(same logic as --count-weighted-crop during training). "
                        "Mutually exclusive with --val-center-on-max.")
    p.add_argument("--tail-crop",            action="store_true",
                   help="Always take the last crop-len bases of each transcript "
                        "(useful when input is full transcripts and the 3\' end "
                        "is the region of interest). Mutually exclusive with "
                        "--center-on-max and --count-weighted-crop.")
    p.add_argument("--val-tail-crop",        action="store_true",
                   help="Apply tail-crop on the validation/test set. "
                        "Mutually exclusive with --val-center-on-max and "
                        "--val-count-weighted-crop.")
    p.add_argument("--batch-size",          type=int,   default=32)
    p.add_argument("--val-batch-size",      type=int,   default=4)
    p.add_argument("--epochs",              type=int,   default=15)
    p.add_argument("--lr",                  type=float, default=1e-3)
    p.add_argument("--weight-decay",        type=float, default=1e-5)
    p.add_argument("--warmup-steps",        type=int,   default=0,
                   help="Number of gradient steps over which to linearly warm up "
                        "the learning rate from ~0 to --lr before cosine decay. "
                        "0 disables warmup (default). A value of 200-500 is "
                        "typical for eCLIP training.")
    p.add_argument("--num-workers",         type=int,   default=2)
    p.add_argument("--seed",                type=int,   default=0)
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--checkpoint-metric",
                   choices=["spearman", "pearson", "mi"], default="spearman",
                   help="Validation metric used to select the best checkpoint. "
                        "'mi' (mutual information, k-NN estimator) may be "
                        "preferable when the output vector will be used as "
                        "features for a downstream model.")

    # ── loss ───────────────────────────────────────────────────────────────
    p.add_argument("--beta", type=float, default=0.1,
                   help="Weight on the affinity-head NLL term. "
                        "Both terms are O(1) at convergence; beta < 1 avoids "
                        "the affinity gradient dominating the backbone early "
                        "in training when exp(a) − N can be large.")
    p.add_argument("--likelihood", choices=["nb", "poisson"], default="nb",
                   help="Count likelihood for the affinity head. 'nb' "
                        "(Negative Binomial, default) is recommended for "
                        "overdispersed sequencing counts; 'poisson' assumes "
                        "Var = mean and is the θ→∞ limit of NB.")
    p.add_argument("--nb-theta", type=float, default=None,
                   help="Fix the NB dispersion θ to this value instead of learning it. "
                        "Only used when --likelihood nb. If omitted, θ is a learned "
                        "parameter initialised at θ=1.")

    # ── backbone architecture ──────────────────────────────────────────────
    p.add_argument("--channels",     type=int,   default=128)
    p.add_argument("--n-blocks",     type=int,   default=8,
                   help="Number of dilated CNN blocks.")
    p.add_argument("--kernel-size",  type=int,   default=7,
                   help="Stem convolution kernel size.")
    p.add_argument("--dropout",      type=float, default=0.1)
    p.add_argument("--norm", choices=["batch", "layer"], default="batch",
                   help="Normalisation in CNN blocks and the distribution head. "
                        "Hyena blocks and the affinity head always use LayerNorm.")

    args = p.parse_args()
    args.model_type = "two_component"

    if sum([args.center_on_max, args.count_weighted_crop, args.tail_crop]) > 1:
        p.error("--center-on-max, --count-weighted-crop, and --tail-crop are mutually exclusive.")
    if sum([args.val_center_on_max, args.val_count_weighted_crop, args.val_tail_crop]) > 1:
        p.error("--val-center-on-max, --val-count-weighted-crop, and --val-tail-crop are mutually exclusive.")

    np.random.seed(args.seed)
    device = torch.device(args.device)
    print(f"Device: {device}")

    def make_loaders(train_ds, val_ds):
        tl = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, collate_fn=pad_collate,
            pin_memory=(device.type == "cuda"), drop_last=True,
        )
        vl = DataLoader(
            val_ds, batch_size=args.val_batch_size, shuffle=False,
            num_workers=args.num_workers, collate_fn=pad_collate,
            pin_memory=(device.type == "cuda"),
        )
        return tl, vl

    def new_model():
        return TwoComponentEclip(
            channels=args.channels,
            n_cnn_blocks=args.n_blocks,
            kernel_size=args.kernel_size,
            dropout=args.dropout,
            norm=args.norm,
            likelihood=args.likelihood,
            nb_theta=args.nb_theta,
        ).to(device)

    # ── k-fold chromosome cross-validation ────────────────────────────────
    if args.kfold > 0:
        print(f"Running {args.kfold}-fold chromosome cross-validation.")
        print(f"  Test set (--val) is held out: {args.val}")

        all_records = dedup_records(list(iter_records(args.train)), label="train")
        folds, fold_chroms = make_chromosome_folds(all_records, args.kfold)

        print("Fold chromosome assignments:")
        for k, chroms in enumerate(fold_chroms):
            print(f"  fold {k + 1}: {chroms} ({len(folds[k])} records)")

        out_path = Path(args.out)
        fold_val_metrics = []

        for k in range(args.kfold):
            val_records   = folds[k]
            train_records = [r for j, fold in enumerate(folds) if j != k for r in fold]
            fold_out = out_path.parent / f"{out_path.stem}_fold{k + 1}{out_path.suffix}"

            print(f"\n{'=' * 60}")
            print(f"Fold {k + 1}/{args.kfold}  "
                  f"train={len(train_records)}  val={len(val_records)}  "
                  f"val_chroms={fold_chroms[k]}")
            print(f"{'=' * 60}")

            torch.manual_seed(args.seed + k)
            np.random.seed(args.seed + k)

            train_ds = EclipDataset.from_records(
                train_records, crop_len=args.crop_len, log_transform=False,
                center_on_max=args.center_on_max,
                count_weighted_crop=args.count_weighted_crop,
                crop_weight_alpha=args.crop_weight_alpha,
                tail_crop=args.tail_crop,
            )
            val_ds = EclipDataset.from_records(
                val_records,
                crop_len=args.crop_len if (args.val_center_on_max or args.val_count_weighted_crop or args.val_tail_crop) else None,
                center_on_max=args.val_center_on_max,
                count_weighted_crop=args.val_count_weighted_crop,
                crop_weight_alpha=args.crop_weight_alpha,
                tail_crop=args.val_tail_crop,
                log_transform=False,
            )
            train_loader, val_loader = make_loaders(train_ds, val_ds)

            model = new_model()
            n_params = sum(p.numel() for p in model.parameters())
            print(f"Model params: {n_params / 1e6:.2f}M")

            metrics = run_training(model, train_loader, val_loader,
                                   args, device, fold_out)
            fold_val_metrics.append(metrics)

        # ── CV summary ────────────────────────────────────────────────────
        print(f"\n{'=' * 60}")
        print(f"{args.kfold}-fold CV summary:")
        for k, m in enumerate(fold_val_metrics):
            if m:
                print(f"  fold {k + 1}: val_loss={m['loss']:.4f}  "
                      f"val_nll={m['nll']:.4f}  "
                      f"val_affinity_nll={m['affinity_nll']:.4f}  "
                      f"val_pearson={m['pearson']:.4f}  "
                      f"val_spearman={m['spearman']:.4f}  "
                      f"val_mi={m['mi']:.4f}  "
                      f"val_affinity_pearson={m['affinity_pearson']:.4f}")
        valid = [m for m in fold_val_metrics if m]
        if valid:
            for key, label in [
                ("loss", "val_loss"), ("nll", "val_nll"),
                ("affinity_nll", "val_affinity_nll"),
                ("pearson", "val_pearson"), ("spearman", "val_spearman"),
                ("mi", "val_mi"),
                ("affinity_pearson", "val_affinity_pearson"),
            ]:
                vals = [m[key] for m in valid]
                print(f"  mean:   {label}={np.mean(vals):.4f} ± {np.std(vals):.4f}")

        # ── final test-set evaluation ─────────────────────────────────────
        print(f"\nEvaluating fold checkpoints on test set: {args.val}")
        test_ds = EclipDataset(
            args.val,
            crop_len=args.crop_len if (args.val_center_on_max or args.val_count_weighted_crop or args.val_tail_crop) else None,
            center_on_max=args.val_center_on_max,
            count_weighted_crop=args.val_count_weighted_crop,
            crop_weight_alpha=args.crop_weight_alpha,
                tail_crop=args.val_tail_crop,
            log_transform=False,
        )
        test_loader = DataLoader(
            test_ds, batch_size=args.val_batch_size, shuffle=False,
            num_workers=args.num_workers, collate_fn=pad_collate,
            pin_memory=(device.type == "cuda"),
        )
        test_metrics_all = []
        for k in range(args.kfold):
            fold_out = out_path.parent / f"{out_path.stem}_fold{k + 1}{out_path.suffix}"
            if not fold_out.exists():
                print(f"  fold {k + 1}: checkpoint not found, skipping")
                continue
            ckpt  = torch.load(fold_out, map_location=device)
            model = new_model()
            model.load_state_dict(ckpt["model_state"])
            tm = evaluate_two_component(
                model, test_loader, device,
                beta=args.beta, log_theta=model.log_theta,
            )
            test_metrics_all.append(tm)
            print(f"  fold {k + 1}: test_loss={tm['loss']:.4f}  "
                  f"test_nll={tm['nll']:.4f}  "
                  f"test_affinity_nll={tm['affinity_nll']:.4f}  "
                  f"test_pearson={tm['pearson']:.4f}  "
                  f"test_spearman={tm['spearman']:.4f}  "
                  f"test_mi={tm['mi']:.4f}  "
                  f"test_affinity_pearson={tm['affinity_pearson']:.4f}")
        if test_metrics_all:
            for key, label in [
                ("loss", "test_loss"), ("nll", "test_nll"),
                ("affinity_nll", "test_affinity_nll"),
                ("pearson", "test_pearson"), ("spearman", "test_spearman"),
                ("mi", "test_mi"),
                ("affinity_pearson", "test_affinity_pearson"),
            ]:
                vals = [m[key] for m in test_metrics_all]
                print(f"  mean:   {label}={np.mean(vals):.4f} ± {np.std(vals):.4f}")
        return

    # ── standard single-split training ────────────────────────────────────
    torch.manual_seed(args.seed)

    print("Loading datasets...")
    train_ds = EclipDataset(
        args.train, crop_len=args.crop_len, log_transform=False,
        center_on_max=args.center_on_max,
        count_weighted_crop=args.count_weighted_crop,
        crop_weight_alpha=args.crop_weight_alpha,
                tail_crop=args.tail_crop,
    )
    val_ds = EclipDataset(
        args.val,
        crop_len=args.crop_len if (args.val_center_on_max or args.val_count_weighted_crop or args.val_tail_crop) else None,
        center_on_max=args.val_center_on_max,
        count_weighted_crop=args.val_count_weighted_crop,
        crop_weight_alpha=args.crop_weight_alpha,
                tail_crop=args.val_tail_crop,
        log_transform=False,
    )
    print(f"  train records: {len(train_ds)}")
    print(f"  val   records: {len(val_ds)}")

    train_loader, val_loader = make_loaders(train_ds, val_ds)

    model    = new_model()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params / 1e6:.2f}M")
    print("Tower layout:")
    for i, block in enumerate(model.tower):
        print(f"  [{i:02d}] {block.__class__.__name__}")

    best_metrics = run_training(model, train_loader, val_loader,
                                args, device, args.out)
    if best_metrics:
        print(
            f"Best checkpoint: val_loss={best_metrics['loss']:.4f}  "
            f"val_nll={best_metrics['nll']:.4f}  "
            f"val_affinity_nll={best_metrics['affinity_nll']:.4f}  "
            f"val_pearson={best_metrics['pearson']:.4f}  "
            f"val_spearman={best_metrics['spearman']:.4f}  "
            f"val_mi={best_metrics['mi']:.4f}  "
            f"val_affinity_pearson={best_metrics['affinity_pearson']:.4f}"
        )


if __name__ == "__main__":
    main()
