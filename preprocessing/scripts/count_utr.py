"""Count per-base PAR-CLIP signal over 3'UTRs (BED12) from a STAR BAM.

For every UTR, these strand-specific per-base tracks are computed in transcript
orientation (5'->3'), counting only uniquely mapped (NH==1) primary reads that
are sense to the UTR and don't overlap a masked small-RNA gene on the same strand
(``--mask``, e.g. miRNA genes inside 3'UTRs) and aren't listed in
``--exclude-names`` (contaminant reads, see contam_filter.py). With ``--max-copies k``, at most
k reads per distinct sequence and strand are kept (PCR-duplicate collapse, applied before the other filters
except the contaminant list). Several BAMs (sequencing lanes of one library) can be given. They are
counted as one library, and duplicates are collapsed across all of them. ``--dedup umi`` (eCLIP)
identifies duplicates by (UMI, 5' position, strand) instead of by sequence. The UMI is the text after
the last ``_`` in the read name (umi_tools extract format):

* ``coverage``   : reads covering each base (aligned blocks only, so splice gaps are skipped)
* ``tc``         : T>C conversions (reference T read as C in transcript sense). These are
                   PAR-CLIP crosslink sites. The reference base comes from the MD tag.
* ``read_start`` : read 5' ends

Output ``.npz`` holds ``ids`` (BED names, in BED order), ``offsets`` (len n+1) and
the concatenated int32 tracks. A JSON with strandedness and count statistics is
also written.
"""

from __future__ import annotations

import argparse
import gzip
import json
from multiprocessing import Pool

import numpy as np
import pysam

_COMP = {"+": "-", "-": "+"}
_EXCLUDE: set = set()


def _init(paths):
    global _EXCLUDE
    for path in paths or []:
        with gzip.open(path, "rt") as f:
            _EXCLUDE.update(line.rstrip("\n") for line in f)


def load_bed(path: str) -> list[tuple]:
    out = []
    with open(path) as f:
        for line in f:
            c = line.rstrip("\n").split("\t")
            chrom, start, name, strand = c[0], int(c[1]), c[3], c[5]
            sizes = [int(x) for x in c[10].rstrip(",").split(",")]
            starts = [int(x) for x in c[11].rstrip(",").split(",")]
            blocks = [(start + s, start + s + z) for s, z in zip(starts, sizes)]
            out.append((chrom, start, int(c[2]), name, strand, blocks))
    return out


def load_mask(path: str | None) -> dict:
    """chrom -> list of (start, end, strand) for masked small-RNA genes."""
    out: dict[str, list] = {}
    if path:
        with open(path) as f:
            for line in f:
                c = line.rstrip("\n").split("\t")
                out.setdefault(c[0], []).append((int(c[1]), int(c[2]), c[5]))
    return out


def count_chrom(job):
    bam_paths, utrs, library_strand, mask, max_copies, dedup = job
    bams = [pysam.AlignmentFile(b) for b in bam_paths]
    bams = [(i, b) for i, b in enumerate(bams) if utrs[0][0] in b.references]
    res = []
    n_sense = n_anti = n_masked = n_contam = n_dup = 0
    copies: dict = {}       # (sequence, strand) -> reads kept
    accepted: set = set()   # (bam index, name) of kept reads (a read can overlap two UTRs)
    for chrom, start, end, name, strand, blocks in utrs:
        masks = [(ms, me) for ms, me, mstr in mask.get(chrom, [])
                 if mstr == strand and ms < end and me > start]
        gpos = np.concatenate([np.arange(s, e) for s, e in blocks])
        L = gpos.shape[0]
        diff = np.zeros(L + 1, dtype=np.int64)
        tc = np.zeros(L, dtype=np.int32)
        rs = np.zeros(L, dtype=np.int32)
        for bi, r in ((bi, r) for bi, bam in bams for r in bam.fetch(chrom, start, end)):
            if r.is_unmapped or r.is_secondary or r.is_supplementary:
                continue
            if r.has_tag("NH") and r.get_tag("NH") != 1:
                continue
            if _EXCLUDE and r.query_name in _EXCLUDE:
                n_contam += 1
                continue
            if max_copies and (bi, r.query_name) not in accepted:
                if dedup == "umi":
                    key = (r.query_name.rsplit("_", 1)[-1],
                           r.reference_end if r.is_reverse else r.reference_start, r.is_reverse)
                else:
                    key = (r.query_sequence, r.is_reverse)
                if copies.get(key, 0) >= max_copies:
                    n_dup += 1
                    continue
                copies[key] = copies.get(key, 0) + 1
                accepted.add((bi, r.query_name))
            rstrand = "-" if r.is_reverse else "+"
            if library_strand == "antisense":
                rstrand = _COMP[rstrand]
            if masks and rstrand == strand and any(
                    r.reference_start < me and r.reference_end > ms for ms, me in masks):
                n_masked += 1
                continue
            hit = False
            for bs, be in r.get_blocks():
                i0 = np.searchsorted(gpos, bs)
                i1 = np.searchsorted(gpos, be)
                if i1 > i0:
                    hit = True
                    if rstrand == strand:
                        diff[i0] += 1
                        diff[i1] -= 1
            if not hit:
                continue
            if rstrand != strand:
                n_anti += 1
                continue
            n_sense += 1
            p5 = r.reference_start if rstrand == "+" else r.reference_end - 1
            i = np.searchsorted(gpos, p5)
            if i < L and gpos[i] == p5:
                rs[i] += 1
            if r.has_tag("MD") and any(ch.isalpha() for ch in r.get_tag("MD").lstrip("0123456789")):
                # with_seq gives the reference base, in lowercase at mismatches
                qseq = r.query_sequence
                want_ref, want_q = ("t", "C") if strand == "+" else ("a", "G")
                for qp, rp, rb in r.get_aligned_pairs(matches_only=True, with_seq=True):
                    if rb == want_ref and qseq[qp] == want_q:
                        j = np.searchsorted(gpos, rp)
                        if j < L and gpos[j] == rp:
                            tc[j] += 1
        cov = np.cumsum(diff[:-1]).astype(np.int32)
        if strand == "-":
            cov, tc, rs = cov[::-1], tc[::-1], rs[::-1]
        res.append((name, cov, tc, rs))
    return res, n_sense, n_anti, n_masked, n_contam, n_dup


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--bam", nargs="+", required=True,
                   help="one or more BAMs of the same library (e.g. sequencing lanes)")
    p.add_argument("bed")
    p.add_argument("out_npz")
    p.add_argument("out_json")
    p.add_argument("--mask", default=None, help="BED6 of small-RNA genes to exclude")
    p.add_argument("--exclude-names", nargs="*", default=None,
                   help="gzipped read names to skip (contaminants, from contam_filter.py), one file per BAM")
    p.add_argument("--max-copies", type=int, default=0,
                   help="keep at most this many reads with the same sequence and strand "
                        "(PCR duplicates; 1 = collapse, 0 = keep all)")
    p.add_argument("--library-strand", choices=["sense", "antisense"], default="sense")
    p.add_argument("--dedup", choices=["sequence", "umi"], default="sequence",
                   help="duplicate key for --max-copies: read sequence (PAR-CLIP) or UMI + 5' position (eCLIP)")
    p.add_argument("--threads", type=int, default=8)
    a = p.parse_args()

    utrs = load_bed(a.bed)
    by_chrom: dict[str, list] = {}
    for u in utrs:
        by_chrom.setdefault(u[0], []).append(u)
    bam_refs = set().union(*(pysam.AlignmentFile(b).references for b in a.bam))
    mask = load_mask(a.mask)
    jobs = [(a.bam, us, a.library_strand, mask, a.max_copies, a.dedup) for c, us in by_chrom.items() if c in bam_refs]

    results = {}
    n_sense = n_anti = n_masked = n_contam = n_dup = 0
    with Pool(a.threads, initializer=_init, initargs=(a.exclude_names,)) as pool:
        for res, ns, na, nm, nc, nd in pool.imap_unordered(count_chrom, jobs):
            n_contam += nc
            n_dup += nd
            n_sense += ns
            n_anti += na
            n_masked += nm
            for name, cov, tc, rs in res:
                results[name] = (cov, tc, rs)

    ids, covs, tcs, rss = [], [], [], []
    for u in utrs:
        name = u[3]
        if name in results:
            cov, tc, rs = results[name]
        else:  # chromosome absent from BAM
            L = sum(e - s for s, e in u[5])
            cov = tc = rs = np.zeros(L, dtype=np.int32)
        ids.append(name)
        covs.append(cov)
        tcs.append(tc)
        rss.append(rs)
    offsets = np.concatenate([[0], np.cumsum([c.shape[0] for c in covs])]).astype(np.int64)
    cov_all = np.concatenate(covs)
    tc_all = np.concatenate(tcs)
    rs_all = np.concatenate(rss)
    np.savez_compressed(a.out_npz, ids=np.array(ids), offsets=offsets,
                        coverage=cov_all, tc=tc_all, read_start=rs_all)

    stats = {
        "bam": a.bam,
        "library_strand": a.library_strand,
        "utr_reads_sense": n_sense,
        "utr_reads_antisense": n_anti,
        "sense_fraction": round(n_sense / max(n_sense + n_anti, 1), 4),
        "utr_reads_masked_small_rna": n_masked,
        "utr_reads_contaminant": n_contam,
        "max_copies": a.max_copies,
        "dedup": a.dedup,
        "utr_reads_duplicate": n_dup,
        "duplicate_fraction": round(n_dup / max(n_dup + n_sense + n_anti, 1), 4),
        "utrs": len(ids),
        "utrs_with_reads": int(sum(1 for c in rss if c.sum() > 0)),
        "total_tc": int(tc_all.sum()),
        "tc_per_read": round(float(tc_all.sum()) / max(n_sense, 1), 4),
    }
    with open(a.out_json, "w") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
