"""Two chimera-based targets on 3'UTR records (transcript orientation):
 lig  : unique chimeric reads counted once, at their ligation point (per-base point counts)
 peak : non-chimeric eCLIP read starts kept only inside peaks that are (a) enriched over the
        size-matched input and (b) within --support nt of a chimera ligation point; 0 elsewhere.
Peaks: centred W-nt window sums of IP read starts; positions with IPw >= --min-reads and
(IPw+1)/(scale*INw+1) >= --min-fold are called; runs of called centres, padded by W//2, form peaks.
scale = total IP / total input read starts over the training UTRs."""
import argparse, json, collections
import numpy as np
p = argparse.ArgumentParser()
p.add_argument("--anchors", required=True)
p.add_argument("--ip", nargs=2, required=True, help="IP read_start TSVs: train test")
p.add_argument("--input", nargs=2, required=True, help="input read_start TSVs: train test")
p.add_argument("--out-lig", nargs=2, required=True); p.add_argument("--out-peak", nargs=2, required=True)
p.add_argument("--W", type=int, default=21); p.add_argument("--min-reads", type=float, default=10)
p.add_argument("--min-fold", type=float, default=2.0); p.add_argument("--support", type=int, default=20)
p.add_argument("--summary", required=True)
a = p.parse_args()
anc = collections.defaultdict(list)
with open(a.anchors) as f:
    next(f)
    for line in f:
        c, pos, s, n = line.split("\t"); anc[(c, s)].append((int(pos), int(n)))
anc = {k: np.array(sorted(v), dtype=np.int64) for k, v in anc.items()}
def rows(path):
    with open(path) as f:
        for line in f:
            c = line.rstrip("\n").split("\t"); yield c
def gpos(c):
    start = int(c[1]); sizes = [int(x) for x in c[10].rstrip(",").split(",")]; starts = [int(x) for x in c[11].rstrip(",").split(",")]
    g = np.concatenate([np.arange(start + s, start + s + z) for s, z in zip(starts, sizes)])
    return g[::-1] if c[5] == "-" else g
# scale from training UTRs
tot_ip = tot_in = 0
for cip, cin in zip(rows(a.ip[0]), rows(a.input[0])):
    assert cip[3] == cin[3]
    tot_ip += sum(map(int, cip[13].split(","))); tot_in += sum(map(int, cin[13].split(",")))
scale = tot_ip / tot_in
st = {"scale_total": scale, "params": vars(a), "splits": {}}
W = a.W; h = W // 2; ker = np.ones(W)
for k, (fip, fin, ol, op) in enumerate(zip(a.ip, a.input, a.out_lig, a.out_peak)):
    s = collections.Counter()
    with open(ol, "w") as fl, open(op, "w") as fp:
        for cip, cin in zip(rows(fip), rows(fin)):
            assert cip[3] == cin[3]
            y = np.array(cip[13].split(","), dtype=np.int64); x = np.array(cin[13].split(","), dtype=np.int64)
            L = len(y); g = gpos(cip); lig = np.zeros(L, np.int64)
            arr = anc.get((cip[0], cip[5]))
            if arr is not None:
                lo, hi = np.searchsorted(arr[:, 0], g.min()), np.searchsorted(arr[:, 0], g.max() + 1)
                if hi > lo:
                    order = np.argsort(g); gs = g[order]
                    sub = arr[lo:hi]; j = np.searchsorted(gs, sub[:, 0]); ok = (j < L) & (gs[np.minimum(j, L - 1)] == sub[:, 0])
                    np.add.at(lig, order[j[ok]], sub[ok, 1])
            ipw = np.convolve(y, ker, "same"); inw = np.convolve(x, ker, "same")
            call = (ipw >= a.min_reads) & ((ipw + 1) / (scale * inw + 1) >= a.min_fold)
            peak = np.zeros(L, bool)
            if call.any():
                cs = np.concatenate([[0], np.cumsum(call)]); i = np.arange(L)
                peak = (cs[np.clip(i + h + 1, 0, L)] - cs[np.clip(i - h, 0, L)]) > 0
            # supported = peak runs that have a ligation point within +-support nt
            keep = np.zeros(L, bool)
            if peak.any():
                near = np.zeros(L, bool)
                if lig.any():
                    cl = np.concatenate([[0], np.cumsum(lig > 0)]); i = np.arange(L)
                    near = (cl[np.clip(i + a.support + 1, 0, L)] - cl[np.clip(i - a.support, 0, L)]) > 0
                d = np.diff(np.concatenate([[0], peak.astype(int), [0]])); starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
                for b, e in zip(starts, ends):
                    s["peaks"] += 1
                    if near[b:e].any(): keep[b:e] = True; s["peaks_supported"] += 1
            yp = np.where(keep, y, 0)
            pre = "\t".join(cip[:13]) + "\t"
            fl.write(pre + ",".join(map(str, lig.tolist())) + "\n"); fp.write(pre + ",".join(map(str, yp.tolist())) + "\n")
            s["records"] += 1; s["ip_rs"] += int(y.sum()); s["kept_rs"] += int(yp.sum()); s["lig_reads"] += int(lig.sum())
            s["peak_bases"] += int(peak.sum()); s["kept_bases"] += int(keep.sum()); s["bases"] += L
            s["lig_ge50"] += int(lig.sum() >= 50); s["peak_ge50"] += int(yp.sum() >= 50)
    st["splits"][["train", "test"][k]] = dict(s); print(["train", "test"][k], dict(s), flush=True)
print("scale", scale)
json.dump(st, open(a.summary, "w"), indent=2)
