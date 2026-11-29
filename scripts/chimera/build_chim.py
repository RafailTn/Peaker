"""Build chimera-supported eCLIP targets from HybriDetector chimeras (Manakov 2022, hg38, 1-based incl.).
mask : coverage kept only within +-PAD nt (transcript coords) of a chimera target window, 0 elsewhere
dens : per-base sum of chimera unique-read counts over each target window
Chimeras of overexpressed miRNAs (miR-1-3p, miR-124-3p; Expt8) are dropped."""
import argparse, csv, json, collections
import numpy as np
p = argparse.ArgumentParser()
p.add_argument("--chimeras", nargs="+", required=True)
p.add_argument("--tsv", nargs="+", required=True, help="coverage TSVs to transform")
p.add_argument("--out-mask", nargs="+", required=True)
p.add_argument("--out-dens", nargs="+")
p.add_argument("--pad", type=int, default=25)
p.add_argument("--exclude-mirna", nargs="*", default=["hsa-miR-1-3p", "hsa-miR-124-3p"])
p.add_argument("--summary")
a = p.parse_args()
ex = set(a.exclude_mirna)
ch = collections.defaultdict(list); n_drop = 0
for f in a.chimeras:
    for r in csv.DictReader(open(f), delimiter="\t"):
        if "chr.g" in r:  # raw HybriDetector per-sample table: all rows are chimeras; keep miRNA ones
            if r["noncodingRNA_type"] != "miRNA": continue
            r = {"chr": r["chr.g"], "start": r["start.g"], "end": r["end.g"], "strand": r["strand.g"],
                 "Nunique": r["Nunique"], "noncodingRNA_name": r["noncodingRNA"], "label": "1"}
        if r["label"] != "1": continue
        if set(r["noncodingRNA_name"].split("|")) & ex: n_drop += 1; continue
        c = r["chr"] if r["chr"].startswith("chr") else "chr" + r["chr"]
        c = "chrM" if c == "chrMT" else c
        s = int(float(r["start"])) - 1; e = int(float(r["end"]))  # 0-based half-open
        ch[(c, r["strand"])].append((s, e, int(float(r["Nunique"]))))
idx = {}
for k, v in ch.items():
    v.sort(); arr = np.array(v, dtype=np.int64); idx[k] = arr
maxlen = max(int((v[:, 1] - v[:, 0]).max()) for v in idx.values())
stats = {"chimeras_kept": int(sum(len(v) for v in idx.values())), "chimeras_dropped_oe": n_drop, "pad": a.pad, "files": {}}
outs_d = a.out_dens or [None] * len(a.tsv)
for tsv, om, od in zip(a.tsv, a.out_mask, outs_d):
    st = collections.Counter()
    with open(tsv) as fi, open(om, "w") as fm, (open(od, "w") if od else open("/dev/null", "w")) as fd:
        for line in fi:
            c = line.rstrip("\n").split("\t")
            y = np.array(c[13].split(","), dtype=np.int64)
            L = len(y); start = int(c[1])
            sizes = [int(x) for x in c[10].rstrip(",").split(",")]
            starts = [int(x) for x in c[11].rstrip(",").split(",")]
            gpos = np.concatenate([np.arange(start + s, start + s + z) for s, z in zip(starts, sizes)])
            if c[5] == "-": gpos = gpos[::-1]
            assert len(gpos) == L
            hit = np.zeros(L, bool); dens = np.zeros(L, np.int64)
            arr = idx.get((c[0], c[5]))
            if arr is not None:
                lo = np.searchsorted(arr[:, 0], gpos.min() - maxlen); hi = np.searchsorted(arr[:, 0], gpos.max() + 1)
                if hi > lo:
                    order = np.argsort(gpos); gs = gpos[order]
                    for s, e, nu in arr[lo:hi]:
                        i0, i1 = np.searchsorted(gs, s), np.searchsorted(gs, e)
                        if i1 > i0:
                            t = order[i0:i1]; hit[t] = True; dens[t] += nu
            mask = hit.copy()
            if hit.any() and a.pad:
                cs = np.concatenate([[0], np.cumsum(hit)])
                ii = np.arange(L); l = np.clip(ii - a.pad, 0, L); r = np.clip(ii + a.pad + 1, 0, L)
                mask = (cs[r] - cs[l]) > 0
            ym = np.where(mask, y, 0)
            pre = "\t".join(c[:13]) + "\t"
            fm.write(pre + ",".join(map(str, ym.tolist())) + "\n")
            fd.write(pre + ",".join(map(str, dens.tolist())) + "\n")
            st["records"] += 1; st["with_chimera"] += int(hit.any())
            st["cov_in"] += int(y.sum()); st["cov_kept"] += int(ym.sum())
            st["mask_bases"] += int(mask.sum()); st["bases"] += L; st["dens_sum"] += int(dens.sum())
            st["dens_ge50"] += int(dens.sum() >= 50); st["mask_ge50"] += int(ym.sum() >= 50)
    stats["files"][tsv] = dict(st); print(tsv, dict(st), flush=True)
if a.summary: json.dump(stats, open(a.summary, "w"), indent=2)
