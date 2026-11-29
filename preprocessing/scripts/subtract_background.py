"""Subtract scaled FLAG-GFP background from a pooled AGO group, per base.

    out = max(ago - s * background, 0), rounded to integer counts

The scale factor ``s`` comes from the train split only and is applied to both splits:

* ``median_ratio`` (default): median over UTRs of ago_total / background_total, using UTRs with
  at least ``--min-reads`` in both (DESeq-style size factor). For a typical UTR, the background
  is scaled to the AGO level, so only signal above the non-specific level is kept.
* ``total``: ratio of library totals over all UTRs. This is milder, because AGO reads concentrate
  on binding sites while background reads track abundance.

Rows are matched by BED name. Both TSVs come from the same UTR BED, so they are in the same order.
"""

from __future__ import annotations

import argparse
import json

import numpy as np


def read_tsv(path):
    rows = []
    with open(path) as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            rows.append((c, np.array(c[13].split(","), dtype=np.float64)))
    return rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ago-train", required=True)
    p.add_argument("--ago-test", required=True)
    p.add_argument("--bg-train", required=True)
    p.add_argument("--bg-test", required=True)
    p.add_argument("--train-out", required=True)
    p.add_argument("--test-out", required=True)
    p.add_argument("--summary", required=True)
    p.add_argument("--scale", choices=["median_ratio", "total"], default="median_ratio")
    p.add_argument("--min-reads", type=float, default=20,
                   help="per-UTR total in both libraries for the median ratio")
    a = p.parse_args()

    data = {}
    for split, ap, bp in [("train", a.ago_train, a.bg_train), ("test", a.ago_test, a.bg_test)]:
        ago, bg = read_tsv(ap), read_tsv(bp)
        assert len(ago) == len(bg) and all(x[0][3] == y[0][3] for x, y in zip(ago, bg)), \
            f"{ap} and {bp} rows differ"
        data[split] = (ago, bg)

    ago, bg = data["train"]
    at = np.array([v.sum() for _, v in ago])
    bt = np.array([v.sum() for _, v in bg])
    both = (at >= a.min_reads) & (bt >= a.min_reads)
    s_med = float(np.median(at[both] / bt[both]))
    s_tot = float(at.sum() / bt.sum())
    s = s_med if a.scale == "median_ratio" else s_tot

    summary = {"scale_method": a.scale, "scale": s, "scale_median_ratio": s_med,
               "scale_total": s_tot, "utrs_for_median": int(both.sum())}
    for split, out in [("train", a.train_out), ("test", a.test_out)]:
        ago, bg = data[split]
        tot_in = tot_out = nz_in = nz_out = 0
        with open(out, "w") as f:
            for (c, av), (_, bv) in zip(ago, bg):
                ov = np.rint(np.clip(av - s * bv, 0, None)).astype(np.int64)
                tot_in += av.sum()
                tot_out += ov.sum()
                nz_in += av.sum() > 0
                nz_out += ov.sum() > 0
                f.write("\t".join(c[:13] + [",".join(map(str, ov))]) + "\n")
        summary[split] = {"records": len(ago), "counts_in": int(tot_in), "counts_out": int(tot_out),
                          "kept_fraction": round(tot_out / max(tot_in, 1), 4),
                          "nonzero_in": int(nz_in), "nonzero_out": int(nz_out)}
    with open(a.summary, "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
