"""Extract one spliced 3'UTR per gene from a GENCODE GTF as BED12.

A UTR exon segment counts as 3'UTR if it lies downstream of the last coding base
(CDS + stop_codon) of the transcript. Only transcripts tagged ``Ensembl_canonical``
of the selected gene types are used, so there is one UTR per gene. Overlapping
UTRs of different genes are therefore rare but possible.

BED name = ``<transcript_id>|<gene_name>``.
"""

from __future__ import annotations

import argparse
import gzip
import re
from collections import defaultdict

ATTR = re.compile(r'(\S+) "([^"]*)"')


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("gtf")
    p.add_argument("out")
    p.add_argument("--gene-types", nargs="+", default=["protein_coding"])
    p.add_argument("--chromosomes", nargs="+", required=True)
    p.add_argument("--min-len", type=int, default=30)
    a = p.parse_args()

    chroms = set(a.chromosomes)
    gtypes = set(a.gene_types)
    utr = defaultdict(list)          # tid -> [(start0, end)]
    coding = {}                      # tid -> (min_start0, max_end)
    info = {}                        # tid -> (chrom, strand, gene_name)

    opener = gzip.open if a.gtf.endswith(".gz") else open
    with opener(a.gtf, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            c = line.rstrip("\n").split("\t")
            feat = c[2]
            if feat not in ("UTR", "three_prime_utr", "CDS", "stop_codon"):
                continue
            if c[0] not in chroms or 'tag "Ensembl_canonical"' not in c[8]:
                continue
            attrs = dict(ATTR.findall(c[8]))
            if attrs.get("gene_type") not in gtypes:
                continue
            tid = attrs["transcript_id"]
            s0, e = int(c[3]) - 1, int(c[4])
            info[tid] = (c[0], c[6], attrs.get("gene_name", tid))
            if feat in ("CDS", "stop_codon"):
                lo, hi = coding.get(tid, (s0, e))
                coding[tid] = (min(lo, s0), max(hi, e))
            else:
                utr[tid].append((s0, e))

    n = 0
    with open(a.out, "w") as out:
        rows = []
        for tid, segs in utr.items():
            if tid not in coding:
                continue
            chrom, strand, gname = info[tid]
            lo, hi = coding[tid]
            if strand == "+":
                segs = [(max(s, hi), e) for s, e in segs if e > hi]
            else:
                segs = [(s, min(e, lo)) for s, e in segs if s < lo]
            segs = sorted(set(seg for seg in segs if seg[1] > seg[0]))
            if not segs:
                continue
            # merge abutting segments
            merged = [list(segs[0])]
            for s, e in segs[1:]:
                if s <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], e)
                else:
                    merged.append([s, e])
            length = sum(e - s for s, e in merged)
            if length < a.min_len:
                continue
            start, end = merged[0][0], merged[-1][1]
            sizes = ",".join(str(e - s) for s, e in merged) + ","
            starts = ",".join(str(s - start) for s, e in merged) + ","
            rows.append((chrom, start, end, f"{tid}|{gname}", 0, strand, start, end,
                         0, len(merged), sizes, starts))
        order = {c: i for i, c in enumerate(a.chromosomes)}
        rows.sort(key=lambda r: (order[r[0]], r[1]))
        for r in rows:
            out.write("\t".join(map(str, r)) + "\n")
            n += 1
    print(f"wrote {n} 3'UTRs to {a.out}")


if __name__ == "__main__":
    main()
