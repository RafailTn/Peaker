"""Score prediction TSVs (predict_two_component.py output) against several target TSVs.

usage: compare_preds.py --pred NAME=preds.tsv ... --target NAME=target.tsv ...
                        [--ceiling TARGETNAME=halfA.tsv,halfB.tsv ...]

For every (model, target) pair, over UTRs with >= min_total counts and >= 10 positions:
  prof_sp / prof_pe : mean per-UTR Spearman / Pearson of predicted probs vs counts
  bits              : mean per-UTR log-likelihood gain over a uniform profile, bits per read
                      ( sum_i y_i log2 p_i - sum_i y_i log2(1/L) ) / sum_i y_i
  ap / ap_rand      : mean per-UTR average precision for recovering peak bases
                      (y_i >= max(3, 4 * mean(y))) from predicted probs; ap_rand = positive fraction
  aff_sp            : Spearman across all UTRs of log_affinity vs log1p(total)
--ceiling: split-half replicate ceiling of each metric for that target: one half's counts
  (pseudocount 0.1/base) used as the prediction for the other half, averaged over both directions.
  prof_sp is also given Spearman-Brown corrected to full depth (2r / (1 + r)).
--reads NAME=SPEC: apply --min-total to that target's per-UTR READ count instead of its summed units.
  SPEC is a number (divisor: box targets that copy each read onto w bases, e.g. 50) or a TSV whose per-UTR
  sum is the read count (e.g. the matching read_start TSV for a coverage target).
Plus, for each model, partial Spearman of affinity vs each AGO target controlling for background.
"""
import argparse
import csv
import sys
import warnings

import numpy as np
from scipy.stats import pearsonr, spearmanr, rankdata
from sklearn.metrics import average_precision_score

csv.field_size_limit(sys.maxsize)
EPS = 1e-12
warnings.filterwarnings("ignore", message="An input array is constant")


def load_target(path):
    out = {}
    for line in open(path):
        c = line.rstrip("\n").split("\t")
        out[c[3]] = np.array(c[13].split(","), dtype=float)
    return out


def load_pred(path):
    out = {}
    with open(path) as f:
        r = csv.reader(f, delimiter="\t")
        next(r)
        for row in r:
            out[row[3]] = (float(row[4]), np.array(row[5].split(","), dtype=float))
    return out


def profile_metrics(p, y):
    """p: predicted distribution over positions (sums to ~1), y: observed counts."""
    p = np.clip(p / p.sum(), EPS, None)
    n = y.sum()
    sp = spearmanr(p, y)[0]
    pe = pearsonr(p, y)[0]
    bits = (y @ np.log2(p) - n * np.log2(1.0 / len(y))) / n
    pos = y >= max(3.0, 4.0 * y.mean())
    if 0 < pos.sum() < len(y):
        ap, apr = average_precision_score(pos, p), pos.mean()
    else:
        ap = apr = np.nan
    return sp, pe, bits, ap, apr


def usable(y, min_total, nreads=None):
    n = y.sum() if nreads is None else nreads
    return n >= min_total and len(y) >= 10 and y.std() > 0


def read_counts(spec, tg):
    try:
        w = float(spec)
        return {k: v.sum() / w for k, v in tg.items()}
    except ValueError:
        return {k: v.sum() for k, v in load_target(spec).items()}


def partial_spearman(x, y, z):
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    def resid(a, b):
        b1 = np.c_[np.ones_like(b), b]
        return a - b1 @ np.linalg.lstsq(b1, a, rcond=None)[0]
    return pearsonr(resid(rx, rz), resid(ry, rz))[0]


HDR = f"{'model':<22}{'target':<18}{'n_prof':>7}{'prof_sp':>9}{'prof_pe':>9}{'bits':>8}{'ap':>8}{'ap_rand':>8}{'n_aff':>7}{'aff_sp':>9}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pred", nargs="+", required=True)
    p.add_argument("--target", nargs="+", required=True)
    p.add_argument("--ceiling", nargs="*", default=[])
    p.add_argument("--background", default="background")
    p.add_argument("--min-total", type=float, default=50)
    p.add_argument("--reads", nargs="*", default=[])
    a = p.parse_args()
    preds = {k: load_pred(v) for k, v in (s.split("=", 1) for s in a.pred)}
    targets = {k: load_target(v) for k, v in (s.split("=", 1) for s in a.target)}
    reads = {k: read_counts(v, targets[k]) for k, v in (s.split("=", 1) for s in a.reads)}
    for t in targets:
        print(f"# {t}: filter on {'reads' if t in reads else 'target units'} >= {a.min_total:g}")

    print(HDR)
    for m, pr in preds.items():
        for t, tg in targets.items():
            rows, la, lt = [], [], []
            for name, (aff, probs) in pr.items():
                if name not in tg or len(tg[name]) != len(probs):
                    continue
                y = tg[name]
                la.append(aff)
                lt.append(np.log1p(y.sum()))
                if usable(y, a.min_total, reads[t].get(name, 0.0) if t in reads else None):
                    rows.append(profile_metrics(probs, y))
            r = np.array(rows) if rows else np.full((1, 5), np.nan)
            mm = np.nanmean(r, axis=0)
            print(f"{m:<22}{t:<18}{len(rows):>7}{mm[0]:>9.3f}{mm[1]:>9.3f}{mm[2]:>8.3f}{mm[3]:>8.3f}{mm[4]:>8.3f}"
                  f"{len(la):>7}{spearmanr(la, lt)[0]:>9.3f}")

    if a.ceiling:
        print("\nsplit-half replicate ceiling (same UTR filter, on the half used as target):")
        print(f"{'target':<18}{'n_prof':>7}{'prof_sp':>9}{'sp_SB':>8}{'prof_pe':>9}{'bits':>8}{'ap':>8}{'ap_rand':>8}")
        for spec in a.ceiling:
            t, halves = spec.split("=", 1)
            A, B = (load_target(h) for h in halves.split(","))
            rows = []
            for X, Y in ((A, B), (B, A)):
                for name, y in X.items():
                    if name in Y and len(Y[name]) == len(y) and usable(y, a.min_total / 2):
                        rows.append(profile_metrics(Y[name] + 0.1, y))
            mm = np.nanmean(np.array(rows), axis=0)
            sb = 2 * mm[0] / (1 + mm[0])
            print(f"{t:<18}{len(rows) // 2:>7}{mm[0]:>9.3f}{sb:>8.3f}{mm[1]:>9.3f}{mm[2]:>8.3f}{mm[3]:>8.3f}{mm[4]:>8.3f}")

    if a.background in targets:
        print("\npartial Spearman (affinity vs AGO total | background total):")
        bg = targets[a.background]
        for m, pr in preds.items():
            for t, tg in targets.items():
                if t == a.background:
                    continue
                names = [n for n in pr if n in tg and n in bg]
                x = np.array([pr[n][0] for n in names])
                y = np.array([np.log1p(tg[n].sum()) for n in names])
                z = np.array([np.log1p(bg[n].sum()) for n in names])
                print(f"  {m:<22}{t:<18}{partial_spearman(x, y, z):>8.3f}")


if __name__ == "__main__":
    main()
