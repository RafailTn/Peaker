"""Shared loss and evaluation for per-base eCLIP regression.

Imported by both ``train.py`` (StripedEclipCNN) and ``train_simple.py``
(SimpleEclipCNN) so that loss and reported metrics are guaranteed to stay
identical across both training scripts.

Loss
----
Two loss modes are supported:

Multinomial NLL (default, ``--loss multinomial``):
    Weighted cross-entropy over sequence positions.
    For a sequence with logits ``p`` and per-position weights ``y``:

        L = -sum_i( y_i * log softmax(p_i) ) / sum_i(y_i)

    Padding positions are excluded from the softmax denominator (set to -inf
    before log_softmax) and from the numerator via the mask.

Composite loss (``--loss composite``):
    L = multinomial_nll + alpha * poisson_nll

    The Poisson term treats each position's logit as a log-rate
    (lambda_i = exp(pred_i)) and computes per-sequence masked Poisson NLL:

        poisson_nll = sum_i( (exp(pred_i) - y_i * pred_i) * mask_i ) / sum_i(y_i * mask_i)

    This penalises absolute scale errors that the multinomial term ignores
    (it only cares about the relative distribution across positions).
    ``alpha`` is controlled by ``--poisson-weight`` (default 1.0).

Target scale
~~~~~~~~~~~~
Two consistent choices are supported — pick one and use it everywhere
(both in training and in the ``EclipDataset`` log_transform flag):

  • ``log_transform=False`` (raw counts): standard multinomial NLL;
    high-count peaks dominate the loss.
  • ``log_transform=True`` (log1p counts): more balanced weighting across
    positions; no longer strictly multinomial NLL but still a valid
    weighted cross-entropy.

Do NOT mix these between training and evaluation.

Evaluation
----------
``evaluate`` computes NLL and Pearson R on cropped sequences, using the
same crop_len and center_on_max settings as the training data loader.
This ensures train_nll and val_nll are directly comparable.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr as _spearmanr
from sklearn.feature_selection import mutual_info_regression as _mi_regression
from torch.utils.data import DataLoader


def multinomial_nll(pred: torch.Tensor, target: torch.Tensor,
                    mask: torch.Tensor) -> torch.Tensor:
    """Masked multinomial NLL (weighted cross-entropy over sequence positions).

    Parameters
    ----------
    pred   : (B, L) raw logits
    target : (B, L) non-negative per-position weights.
             Must be consistent with what ``evaluate`` receives.
             Two valid choices — pick one and use it everywhere:
               * Raw counts: standard multinomial NLL interpretation;
                 high-count peaks dominate the loss.
               * log1p(counts): compressed scale, more balanced across
                 positions; still a valid weighted cross-entropy.
             Do NOT mix these between training and evaluation.
    mask   : (B, L) 1 for real positions, 0 for padding

    Returns
    -------
    Scalar: weighted mean over sequences with non-zero total weight of
    ``-sum(y_i * log p_i) / sum(y_i)``.  Sequences with zero total weight
    (e.g. fully padded crops) are excluded from the mean so they do not
    dilute the gradient for the rest of the batch.
    """
    masked_pred = pred.masked_fill(~mask.bool(), float('-inf'))
    log_probs = F.log_softmax(masked_pred, dim=-1)              # (B, L)
    # Zero padding positions so 0*(-inf)=NaN can't propagate into the sum.
    log_probs = log_probs.masked_fill(~mask.bool(), 0.0)
    nll_per_seq   = -(target * log_probs).sum(dim=-1)           # (B,)
    total_weights = (target * mask).sum(dim=-1)                 # (B,)
    # Exclude sequences with zero total weight from the mean entirely.
    # Zero-weight sequences (e.g. all-N crops) contributed nll=0 to the
    # mean in the original code while still counting in the denominator,
    # diluting the gradient for the rest of the batch.
    valid = total_weights > 0                                    # (B,)
    if not valid.any():
        # Edge case: all sequences in batch have zero counts.  Return a
        # differentiable zero so the training loop doesn't crash.
        return (pred * 0.0).sum()
    return (nll_per_seq[valid] / total_weights[valid].clamp_min(1e-8)).mean()


def poisson_nll(pred: torch.Tensor, target: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
    """Masked per-position Poisson NLL, treating logits as log-rates.

    Parameters
    ----------
    pred   : (B, L) raw logits — interpreted as log(lambda_i)
    target : (B, L) non-negative observed counts
    mask   : (B, L) 1 for real positions, 0 for padding

    Returns
    -------
    Scalar: per-sequence Poisson NLL normalised by the number of valid
    positions, then averaged over sequences in the batch:

        L_poisson = sum_i( (exp(pred_i) - y_i * pred_i) * mask_i ) / sum_i(mask_i)

    Note: unlike ``multinomial_nll``, zero-count sequences are NOT excluded.
    This is intentional — for those sequences the Poisson term reduces to
    ``exp(pred_i)`` everywhere, providing exactly the gradient signal needed
    to push predicted rates toward zero on empty regions.  Filtering them
    would defeat the main reason for adding the Poisson term in the first
    place.

    Note: normalising by ``mask.sum()`` (number of valid positions) rather
    than by total counts ensures the Poisson gradient is not down-weighted
    on high-signal sequences, which would invert the desired behaviour.
    """
    # Full Poisson NLL: exp(pred) - y*pred + log(y!), zeroed at padding.
    # The log(y!) term (lgamma(y+1)) is constant w.r.t. pred so gradients are
    # unchanged, but it ensures the loss is always >= 0 (minimum at pred=log(y)).
    per_pos = (pred.exp() - target * pred + torch.lgamma(target + 1)) * mask.float()  # (B, L)
    poisson_per_seq = per_pos.sum(dim=-1)                        # (B,)
    n_valid = mask.sum(dim=-1).clamp_min(1.0)                   # (B,)
    return (poisson_per_seq / n_valid).mean()


def composite_loss(pred: torch.Tensor, target: torch.Tensor,
                   mask: torch.Tensor, alpha: float = 0.2) -> torch.Tensor:
    """Multinomial NLL + alpha * Poisson NLL.

    Parameters
    ----------
    pred   : (B, L) raw logits
    target : (B, L) non-negative per-position counts
    mask   : (B, L) 1 for real positions, 0 for padding
    alpha  : weight on the Poisson term (default 1.0)
    """
    return multinomial_nll(pred, target, mask) + alpha * poisson_nll(pred, target, mask)


def nb_scalar_nll(log_mu: torch.Tensor, log_theta: torch.Tensor,
                  N: torch.Tensor) -> torch.Tensor:
    """Negative-Binomial NLL for scalar counts ``N ~ NB(μ, θ)``.

    Parameters
    ----------
    log_mu    : (B,) tensor of predicted log-rates (``μ = exp(log_mu)``)
    log_theta : scalar (or broadcastable) tensor of log-dispersion
                (``θ = exp(log_theta)``, ``θ > 0``)
    N         : (B,) tensor of observed non-negative scalar counts

    Parametrisation: ``Var[N] = μ + μ²/θ``.  As ``θ → ∞`` this reduces to
    ``Poisson(μ)`` exactly.  Small ``θ`` → strong overdispersion.

    Per-sequence NLL:

        -[ lgamma(N+θ) − lgamma(θ) − lgamma(N+1)
           + θ·(log θ − log(θ+μ))
           + N·(log μ − log(θ+μ)) ]

    Returns the batch mean.  The lgamma(N+1) and lgamma(θ) terms are
    included so the value is bounded below (always ≥ 0 for typical
    parameter ranges); gradients on ``log_mu`` and ``log_theta`` are
    unaffected by the lgamma(N+1) constant.

    NB is the appropriate likelihood for overdispersed sequencing counts
    such as eCLIP read totals.  Poisson assumes ``Var = μ`` which is
    almost always violated in practice (PCR amplification, ligation bias,
    mappability heterogeneity).
    """
    mu     = log_mu.exp()
    theta  = log_theta.exp()
    log_tm = torch.log(theta + mu)
    per_seq = -(
        torch.lgamma(N + theta)
        - torch.lgamma(theta)
        - torch.lgamma(N + 1)
        + theta * (log_theta - log_tm)
        + N     * (log_mu    - log_tm)
    )
    return per_seq.mean()


# Minimum number of valid positions required to compute a meaningful
# correlation.  Below ~10 points correlations are dominated by noise and
# would distort the per-sequence average.
_MIN_VALID_POSITIONS = 10
# Variance threshold below which a sequence is treated as constant-valued
# and excluded from the Pearson average.  Without this, sequences where
# either probs or y_norm are near-uniform (common at the start of training
# before BatchNorm running stats stabilise) produce numerically meaningless
# correlations near +/- 1 that dominate the mean.
_VAR_EPS = 1e-12


def _per_seq_pearson(probs: torch.Tensor, y_norm: torch.Tensor,
                     mask: torch.Tensor) -> tuple[float, int]:
    """Vectorised per-sequence Pearson r on GPU.

    Parameters
    ----------
    probs, y_norm : (V, L) tensors of predictions and normalised targets
    mask          : (V, L) tensor with 1 at valid positions, 0 at padding

    Returns
    -------
    (sum_r, n_valid) : sum of Pearson r over sequences with sufficient
    variance and >= _MIN_VALID_POSITIONS valid positions, and the count
    of those sequences.
    """
    n = mask.sum(dim=-1)                                       # (V,)
    n_clamp = n.clamp_min(1.0).unsqueeze(1)                    # (V, 1)
    p_mean = (probs  * mask).sum(dim=-1, keepdim=True) / n_clamp
    y_mean = (y_norm * mask).sum(dim=-1, keepdim=True) / n_clamp
    p_c = (probs  - p_mean) * mask                             # (V, L)
    y_c = (y_norm - y_mean) * mask
    cov   = (p_c * y_c).sum(dim=-1)                            # (V,)
    p_var = (p_c * p_c).sum(dim=-1)                            # (V,)
    y_var = (y_c * y_c).sum(dim=-1)                            # (V,)
    valid = (p_var > _VAR_EPS) & (y_var > _VAR_EPS) & (n >= _MIN_VALID_POSITIONS)
    if not valid.any():
        return 0.0, 0
    r = cov[valid] / torch.sqrt(p_var[valid] * y_var[valid])   # (V_valid,)
    return float(r.sum()), int(valid.sum())


def batch_correlation_stats(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[float, int, float, int]:
    """Per-sequence Pearson and Spearman accumulators for one training batch.

    Call after each backward step and sum the returned values across batches;
    divide at epoch end to get the epoch-mean correlations.

    Returns
    -------
    (pearson_sum, pearson_n, spearman_sum, spearman_n)
    """
    with torch.no_grad():
        masked_pred = pred.detach().masked_fill(~mask.bool(), float('-inf'))
        probs = F.log_softmax(masked_pred, dim=-1).exp() * mask
        total_weights = (target * mask).sum(dim=-1)
        valid = total_weights > 0
        if not valid.any():
            return 0.0, 0, 0.0, 0

        probs_v = probs[valid]
        y_v     = target[valid]
        m_v     = mask[valid]
        y_norm  = y_v / total_weights[valid].unsqueeze(1).clamp_min(1e-8)

        pearson_sum, pearson_n = _per_seq_pearson(probs_v, y_norm, m_v)

        spearman_sum, spearman_n = 0.0, 0
        for i in range(probs_v.shape[0]):
            valid_pos = m_v[i].bool()
            if int(valid_pos.sum()) < _MIN_VALID_POSITIONS:
                continue
            p_i = probs_v[i][valid_pos].cpu().numpy()
            y_i = y_norm[i][valid_pos].cpu().numpy()
            r_s = float(_spearmanr(p_i, y_i)[0])
            if not math.isnan(r_s):
                spearman_sum += r_s
                spearman_n   += 1

    return pearson_sum, pearson_n, spearman_sum, spearman_n


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device,
             tile_len: int = 4096, loss: str = "multinomial",
             alpha: float = 0.2) -> dict:
    """Multinomial NLL, composite loss (optional), and Pearson R over the
    validation set.

    The loader should provide full sequences (``crop_len=None`` in
    ``EclipDataset``).  Each sequence is forward-passed in non-overlapping
    tiles of ``tile_len`` bases (set this to the training crop length so the
    model always sees windows it was trained on).  Logits from all tiles are
    concatenated and a single softmax is applied over the full sequence
    length, giving a globally-normalised probability distribution.

    Because the softmax denominator spans the full sequence rather than a
    single crop, ``val_nll`` is on a different scale than ``train_loss``
    (which uses a crop-length softmax).  Use ``val_pearson`` for cross-epoch
    comparison; ``val_loss`` is still monotone and valid for checkpoint
    selection within a run.

    Parameters
    ----------
    loss  : ``"multinomial"`` (default) or ``"composite"``.  When composite,
            the returned ``"loss"`` key is ``nll + alpha * poisson_nll``.
            The ``"nll"`` key always holds the pure multinomial NLL regardless
            of this setting, so it remains comparable across runs.
    alpha : Weight on the Poisson term when ``loss="composite"``.

    NLL, Pearson, and Spearman are all restricted to sequences whose total
    observed count is > 0 (``total_weights > 0``).  The Poisson term follows
    the same convention as ``poisson_nll``: it is averaged over *all*
    sequences (including zero-count ones) so that the model is penalised for
    predicting non-zero rates on empty regions.

    Note on Mamba chunking: for StripedEclipCNN, Mamba state is not carried
    across tile boundaries, so logits of later tiles do not condition on
    earlier ones.  This is an accepted approximation for typical 3'UTR
    lengths (<= a few kb).
    """
    model.eval()
    total_nll      = 0.0
    n_seqs         = 0
    total_poisson  = 0.0
    n_seqs_poisson = 0
    pearson_sum  = 0.0
    pearson_n    = 0
    spearman_sum = 0.0
    spearman_n   = 0
    mi_sum       = 0.0
    mi_n         = 0

    for x, y, m in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        m = m.to(device, non_blocking=True)

        # --- forward pass (tiled for memory; softmax applied to full seq) -
        preds = []
        for s in range(0, x.shape[2], tile_len):
            preds.append(model(x[:, :, s: s + tile_len]))
        pred = torch.cat(preds, dim=1)                          # (B, L)

        # --- softmax over full valid length of each sequence --------------
        masked_pred = pred.masked_fill(~m.bool(), float('-inf'))
        log_probs   = F.log_softmax(masked_pred, dim=-1)        # (B, L)
        probs       = log_probs.exp()                           # 0 at padding
        log_probs   = log_probs.masked_fill(~m.bool(), 0.0)     # avoid 0*(-inf)=NaN

        # Sequences with non-zero total counts — used as the filter for
        # both NLL and correlation metrics so all three operate on the same set.
        total_weights = (y * m).sum(dim=-1)                     # (B,)
        valid         = total_weights > 0                       # (B,)

        if not valid.any():
            continue

        # --- NLL -------------------------------------------------------------
        nll_per_seq = -(y * log_probs).sum(dim=-1)              # (B,)
        total_nll += float(
            (nll_per_seq[valid] / total_weights[valid].clamp_min(1e-8)).sum()
        )
        n_seqs += int(valid.sum())

        # --- Poisson NLL (composite only; averaged over all seqs in batch) --
        if loss == "composite":
            per_pos = (pred.exp() - y * pred + torch.lgamma(y + 1)) * m.float()  # (B, L)
            poisson_per_seq = per_pos.sum(dim=-1)               # (B,)
            n_valid_pos = m.sum(dim=-1).clamp_min(1.0)          # (B,)
            total_poisson  += float((poisson_per_seq / n_valid_pos).sum())
            n_seqs_poisson += x.shape[0]

        # --- Per-sequence Pearson (vectorised GPU) and Spearman (CPU loop) --
        probs_v = probs[valid]                                   # (V, L)
        y_v     = y[valid]                                       # (V, L)
        m_v     = m[valid]                                       # (V, L)
        w_v     = total_weights[valid].unsqueeze(1).clamp_min(1e-8)  # (V, 1)
        y_norm  = y_v / w_v                                     # (V, L)

        # Pearson: one vectorised call instead of a per-sequence Python loop.
        # Skips constant-prediction sequences and sequences with fewer than
        # _MIN_VALID_POSITIONS valid bases.
        sum_r, n_r = _per_seq_pearson(probs_v, y_norm, m_v)
        pearson_sum += sum_r
        pearson_n   += n_r

        # Spearman: scipy is CPU-only, so we still loop.  Use the same
        # minimum-positions threshold as Pearson for consistency.  Constant
        # inputs make scipy return NaN, which the math.isnan guard catches.
        for i in range(probs_v.shape[0]):
            valid_pos = m_v[i].bool()
            if int(valid_pos.sum()) < _MIN_VALID_POSITIONS:
                continue
            p_i = probs_v[i][valid_pos].cpu().numpy()
            y_i = y_norm[i][valid_pos].cpu().numpy()

            r_s = float(_spearmanr(p_i, y_i)[0])
            if not math.isnan(r_s):
                spearman_sum += r_s
                spearman_n   += 1

            mi_val = float(_mi_regression(p_i.reshape(-1, 1), y_i,
                                          n_neighbors=3, random_state=0)[0])
            if not math.isnan(mi_val):
                mi_sum += mi_val
                mi_n   += 1

    if n_seqs == 0:
        return {"nll": float("nan"), "loss": float("nan"),
                "pearson": float("nan"), "spearman": float("nan")}

    nll      = total_nll / n_seqs
    pearson  = pearson_sum  / pearson_n  if pearson_n  > 0 else float("nan")
    spearman = spearman_sum / spearman_n if spearman_n > 0 else float("nan")
    mi       = mi_sum       / mi_n       if mi_n       > 0 else float("nan")

    if loss == "composite" and n_seqs_poisson > 0:
        loss_val = nll + alpha * (total_poisson / n_seqs_poisson)
    else:
        loss_val = nll

    return {"nll": nll, "loss": loss_val, "pearson": pearson, "spearman": spearman,
            "mi": mi}
