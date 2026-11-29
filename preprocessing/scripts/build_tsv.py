"""Pool per-run UTR counts and write the model's TSV format.

Output rows are BED12 (12 columns), then the spliced UTR sequence in transcript
orientation (column 13), then comma-separated per-base counts of the same length
(column 14). This is what ``src/data.py`` reads (SEQ_COL=12, VAL_COL=13).

Writes one train TSV (all chromosomes except ``--test-chromosomes``) and one test
TSV (only those chromosomes) per signal.

``--pool sum`` (default) adds the libraries' counts. ``--pool equal_library`` first scales
each library to the same total, so every library has equal weight and deep libraries can't dominate.
Totals are summed over the train-split UTRs only. The common total is their mean, so the
grand train total doesn't change. The scaled sum is rounded to integers. Each library's
weight is recorded in the summary.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pysam

_RC = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bed", required=True)
    p.add_argument("--fasta", required=True)
    p.add_argument("--counts", nargs="+", required=True)
    p.add_argument("--signal", required=True, choices=["coverage", "tc", "read_start"])
    p.add_argument("--test-chromosomes", nargs="+", default=["chr10"])
    p.add_argument("--train-out", required=True)
    p.add_argument("--test-out", required=True)
    p.add_argument("--summary", required=True)
    p.add_argument("--pool", choices=["sum", "equal_library"], default="sum")
    a = p.parse_args()

    test = set(a.test_chromosomes)
    utr_chrom = {}
    with open(a.bed) as bed:
        for line in bed:
            c = line.split("\t", 4)
            utr_chrom[c[3]] = c[0]

    ids = offsets = None
    tracks = []
    for path in a.counts:
        z = np.load(path)
        if ids is None:
            ids, offsets = z["ids"], z["offsets"]
        elif not (np.array_equal(ids, z["ids"]) and np.array_equal(offsets, z["offsets"])):
            raise SystemExit(f"{path}: UTR set differs from {a.counts[0]}; recount with the same BED")
        tracks.append(z[a.signal])
    index = {name: i for i, name in enumerate(ids)}

    weights = [1.0] * len(tracks)
    lib_totals = None
    if a.pool == "equal_library":
        train_mask = np.zeros(offsets[-1], dtype=bool)
        for i, name in enumerate(ids):
            if utr_chrom.get(name) not in test:
                train_mask[offsets[i]:offsets[i + 1]] = True
        lib_totals = [float(t[train_mask].sum()) for t in tracks]
        target = float(np.mean(lib_totals))
        weights = [target / t if t > 0 else 0.0 for t in lib_totals]
        acc = np.zeros(offsets[-1], dtype=np.float64)
        for w, t in zip(weights, tracks):
            acc += w * t
        total = np.rint(acc).astype(np.int64)
    else:
        total = np.zeros(offsets[-1], dtype=np.int64)
        for t in tracks:
            total += t

    fa = pysam.FastaFile(a.fasta)
    stats = {"train": {"records": 0, "nonzero": 0, "counts": 0},
             "test": {"records": 0, "nonzero": 0, "counts": 0}}
    with open(a.bed) as bed, open(a.train_out, "w") as tr, open(a.test_out, "w") as te:
        for line in bed:
            c = line.rstrip("\n").split("\t")
            i = index[c[3]]
            vals = total[offsets[i]:offsets[i + 1]]
            start = int(c[1])
            sizes = [int(x) for x in c[10].rstrip(",").split(",")]
            starts = [int(x) for x in c[11].rstrip(",").split(",")]
            seq = "".join(fa.fetch(c[0], start + s, start + s + z) for s, z in zip(starts, sizes)).upper()
            if c[5] == "-":
                seq = seq.translate(_RC)[::-1]
            assert len(seq) == vals.shape[0], c[3]
            split = "test" if c[0] in test else "train"
            (te if split == "test" else tr).write(
                "\t".join(c[:12]) + "\t" + seq + "\t" + ",".join(map(str, vals.tolist())) + "\n"
            )
            s = stats[split]
            s["records"] += 1
            s["nonzero"] += int(vals.sum() > 0)
            s["counts"] += int(vals.sum())
    stats.update(signal=a.signal, runs=a.counts, test_chromosomes=sorted(test), pool=a.pool)
    if lib_totals is not None:
        stats["library_train_totals"] = dict(zip(a.counts, lib_totals))
        stats["library_weights"] = dict(zip(a.counts, [round(w, 4) for w in weights]))
    with open(a.summary, "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: stats[k] for k in ("train", "test")}))


if __name__ == "__main__":
    main()
