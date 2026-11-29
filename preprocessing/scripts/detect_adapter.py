"""Detect the 3' adapter and any fixed 5' barcode of a small-RNA FASTQ.

The PAR-CLIP libraries in the microCLIP compendium come from 9 studies, each with
its own adapter. Some carry a fixed barcode at the read's 5' end (e.g. Skalsky
et al. ``TTGGC...``), and some have one just upstream of the 3' adapter.
Steps:

0. Known adapters: if one of ``KNOWN_ADAPTERS`` (its first 10 nt) is in at
   least 5% of reads, it is used as is and step 1-2 are skipped.
0b. 5' prefix: leading positions where one base is in at least ``--consensus`` of
   the reads that aren't dimers (no adapter core in the first ``MIN_INSERT`` + 3
   bases). They are removed with ``cutadapt -u``.

1. Sample N reads and count every 10-mer. The most frequent 10-mer that isn't low
   complexity is taken as the adapter core. RNA fragments are short (~20-30 nt)
   in 32-50 nt reads, so most reads contain the adapter.
2. Extend the core to the right, one base at a time, while one base accounts
   for at least ``--consensus`` of the reads that contain the current sequence.
   A trailing homopolymer is then dropped: reads that run past the adapter end
   are filled with poly-A or poly-C.
   The core is not extended to the left. In these libraries every apparent
   left extension came from adapter dimers, either 5' barcode + 3' adapter or
   the 5' adapter tail ``...CTACAGTCCGACGATC`` + 3' adapter. cutadapt still
   trims partial and offset adapter matches.

Writes a JSON report and prints ``<adapter>\t<cut5>`` to stdout.
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter

K = 10
MIN_INSERT = 15
# Standard small-RNA 3' adapters. If one is present in at least 5% of reads its
# full sequence is used. Otherwise the adapter is assembled de novo.
KNOWN_ADAPTERS = {
    "illumina_smallrna_v1.5": "TCGTATGCCGTCTTCTGCTTG",
    "truseq_smallrna": "TGGAATTCTCGGGTGCCAAGG",
    "nebnext_smallrna": "AGATCGGAAGAGCACACGTCT",
    "qiaseq_mirna": "AACTGTAGGCACCATCAAT",
}


def low_complexity(s: str) -> bool:
    return max(s.count(b) for b in "ACGTN") >= len(s) - 2 or "N" in s


def read_seqs(path: str, n: int, skip: int) -> list[str]:
    """Sample n reads after skipping the first ``skip`` reads (the start of
    old Illumina FASTQs is often dominated by failed all-N tiles)."""
    out = []
    with gzip.open(path, "rt") as f:
        for i, line in enumerate(f):
            if i % 4 == 1 and i // 4 >= skip:
                s = line.strip()
                if s.count("N") < len(s) // 2:
                    out.append(s)
                if len(out) >= n:
                    break
    return out


def five_prime_prefix(seqs: list[str], consensus: float, max_len: int = 12) -> str:
    prefix = ""
    for pos in range(max_len):
        col = Counter(s[pos] for s in seqs if len(s) > pos)
        tot = sum(col.values())
        b, c = col.most_common(1)[0]
        if b == "N" or c / tot < consensus:
            break
        prefix += b
    return prefix


def extend(seqs: list[str], core: str, consensus: float,
           max_right: int = 24, min_support: int = 200) -> str:
    adapter = core
    # rightwards
    while len(adapter) < max_right:
        nxt = Counter()
        for s in seqs:
            i = s.find(adapter)
            if i >= 0 and i + len(adapter) < len(s):
                nxt[s[i + len(adapter)]] += 1
        tot = sum(nxt.values())
        if tot < min_support:
            break
        b, c = nxt.most_common(1)[0]
        if c / tot < consensus or b == "N":
            break
        adapter += b
    # Reads that run past the adapter end are filled with a homopolymer
    # (e.g. poly-A or poly-C). Drop it from the adapter.
    while len(adapter) > K and len(adapter) >= 3 and adapter[-1] == adapter[-2] == adapter[-3]:
        adapter = adapter.rstrip(adapter[-1])
    return adapter


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("fastq")
    p.add_argument("--n", type=int, default=500_000)
    p.add_argument("--skip", type=int, default=1_000_000,
                   help="reads to skip at the start of the file (falls back to 0 for small files)")
    p.add_argument("--consensus", type=float, default=0.8)
    p.add_argument("--json", required=True)
    a = p.parse_args()

    seqs = read_seqs(a.fastq, a.n, a.skip)
    if len(seqs) < a.n // 2:
        seqs = read_seqs(a.fastq, a.n, 0)
    report = {"fastq": a.fastq, "reads_sampled": len(seqs)}
    frac = {name: sum(1 for x in seqs if ad[:K] in x) / max(len(seqs), 1)
            for name, ad in KNOWN_ADAPTERS.items()}
    best = max(frac, key=frac.get)
    report["known_adapter_read_fraction"] = {k: round(v, 4) for k, v in frac.items()}
    if frac[best] >= 0.05:
        adapter = KNOWN_ADAPTERS[best]
        report.update(adapter=adapter, adapter_source=best)
    else:
        kmers = Counter()
        for x in seqs:
            kmers.update({x[i:i + K] for i in range(len(x) - K + 1)})  # reads, not occurrences
        core, core_n = next(
            ((k, c) for k, c in kmers.most_common(200) if not low_complexity(k)), (None, 0))
        if core is None or core_n < 0.05 * len(seqs):
            adapter = ""
            report.update(adapter=None, adapter_source="none",
                          note="no overrepresented k-mer; no adapter trimming")
        else:
            adapter = extend(seqs, core, a.consensus)
            report.update(adapter=adapter, adapter_source="de_novo", core=core,
                          core_read_fraction=round(core_n / len(seqs), 4))
    # 5' prefix from non-dimer reads (adapter not within the first MIN_INSERT+3 nt)
    probe = adapter[:K]
    non_dimer = [x for x in seqs if not probe or probe not in x[:MIN_INSERT + 3]]
    prefix = five_prime_prefix(non_dimer, a.consensus) if len(non_dimer) > 1000 else ""
    cut5 = len(prefix)
    report.update(non_dimer_reads=len(non_dimer), five_prime_prefix=prefix, cut5=cut5)
    with open(a.json, "w") as f:
        json.dump(report, f, indent=2)
    print(f"{adapter}\t{cut5}")


if __name__ == "__main__":
    main()
