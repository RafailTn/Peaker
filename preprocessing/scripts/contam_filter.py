"""Find genome-aligned UTR reads that are better explained by a contaminant.

Old AGO PAR-CLIP libraries carry many bacterial and human rRNA and tRNA fragments.
Some of them align to 3'UTRs with 1-2 mismatches and create huge single-sequence
"peaks". For example, the conserved 16S motif AGGAAGGTGGGGATGACG put 1.1M coverage
counts on the NPFFR1 3'UTR in the FLAG-GFP libraries.

Every uniquely mapped primary read overlapping a UTR is aligned with bowtie2 (sense
strand only, no gaps, <=2 mismatches) to a contaminant index (SortMeRNA rRNA
database plus human 45S rRNA plus mature tRNAs). The read is called a contaminant
when

    contaminant_mismatches < genome_mismatches (STAR nM)   or   contaminant_mismatches == 0

so a genuine T>C read with one genome mismatch is only removed if it matches a
contaminant perfectly. The names are written one per line for count_utr.py
--exclude-names.
"""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess

import pysam


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("bam")
    p.add_argument("bed")
    p.add_argument("index", help="bowtie2 index prefix")
    p.add_argument("out_names", help="gzipped list of read names to exclude")
    p.add_argument("out_json")
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()

    bam = pysam.AlignmentFile(a.bam)
    refs = set(bam.references)
    genome_mm: dict[str, int] = {}
    fasta = []
    with open(a.bed) as f:
        for line in f:
            c = line.split("\t")
            if c[0] not in refs:
                continue
            for r in bam.fetch(c[0], int(c[1]), int(c[2])):
                if r.is_secondary or r.is_supplementary or r.get_tag("NH") != 1:
                    continue
                if r.query_name in genome_mm:
                    continue
                genome_mm[r.query_name] = r.get_tag("nM")
                fasta.append(f">{r.query_name}\n{r.get_forward_sequence()}\n")

    cmd = ["bowtie2", "-x", a.index, "-f", "-U", "-", "-p", str(a.threads),
           "--end-to-end", "--norc", "-N", "1", "-L", "10", "-i", "C,1,0",
           "--mp", "6,6", "--np", "6", "--rdg", "100,100", "--rfg", "100,100",
           "--score-min", "C,-12,0", "--no-unal", "--no-hd"]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    out, err = proc.communicate("".join(fasta))
    if proc.returncode != 0:
        raise SystemExit(err)

    contam = []
    by_mm = {0: 0, 1: 0, 2: 0}
    for line in out.splitlines():
        c = line.split("\t")
        if int(c[1]) & 4:
            continue
        xm = next(int(t[5:]) for t in c[11:] if t.startswith("XM:i:"))
        if xm == 0 or xm < genome_mm[c[0]]:
            contam.append(c[0])
            by_mm[xm] = by_mm.get(xm, 0) + 1

    with gzip.open(a.out_names, "wt") as f:
        f.writelines(n + "\n" for n in contam)
    stats = {"utr_unique_reads": len(genome_mm), "contaminant_reads": len(contam),
             "contaminant_fraction": round(len(contam) / max(len(genome_mm), 1), 4),
             "contaminant_by_mismatches": by_mm, "bowtie2_log": err.strip().splitlines()}
    with open(a.out_json, "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps({k: v for k, v in stats.items() if k != "bowtie2_log"}))


if __name__ == "__main__":
    main()
