"""Seed-site enrichment of CLIP signal (observed, or model predictions) within 3'UTRs.

E = sum_u S_u(near site) / sum_u S_u * f_u, where f_u = fraction of UTR u's positions within +-W nt of
a site. E = 1: signal no closer to sites than uniform within the same UTRs. Sites: 7mer-m8 and
7mer-A1 of the top-N seed families (nt 2-8) of a miRNA count column. Control: GC-matched random
seed sets (same size). Reports E, mean random E, ratio, empirical p.
"""
import argparse, csv, sys
import numpy as np
csv.field_size_limit(sys.maxsize)
rng = np.random.default_rng(0)
B = {"A": 0, "C": 1, "G": 2, "T": 3}
RC = str.maketrans("ACGTU", "TGCAA")

def rc(s): return s.translate(RC)[::-1]
def code(k): 
    v = 0
    for ch in k: v = v * 4 + B[ch]
    return v

def load(path, min_total, names=None, scale=1.0):
    seqs, sig, nm = [], [], []
    for line in open(path):
        c = line.rstrip("\n").split("\t")
        if names is not None and c[3] not in names: continue
        y = np.array(c[13].split(","), dtype=float)
        if len(y) != len(c[12]) or y.sum() / scale < min_total: continue
        seqs.append(c[12].upper()); sig.append(y); nm.append(c[3])
    return nm, seqs, sig

class Index:
    def __init__(self, seqs, W):
        pad = W + 8
        self.W = W
        parts, self.starts, self.lens = [], [], []
        pos = pad
        for s in seqs:
            self.starts.append(pos); self.lens.append(len(s)); parts.append("N" * pad + s); pos += len(s) + pad
        parts.append("N" * pad)
        x = np.frombuffer("".join(parts).encode(), dtype=np.uint8)
        lut = np.full(256, 255, np.uint8)
        for ch, v in B.items(): lut[ord(ch)] = v
        b = lut[x]
        n = len(b) - 6
        codes = np.zeros(n, np.int64); bad = np.zeros(n, bool)
        for i in range(7):
            bi = b[i:i + n]; codes = codes * 4 + np.where(bi == 255, 0, bi); bad |= bi == 255
        codes[bad] = -1
        self.codes, self.N = codes, len(b)
        self.starts = np.array(self.starts); self.lens = np.array(self.lens)
        self.mask_idx = np.concatenate([np.arange(s, s + l) for s, l in zip(self.starts, self.lens)])
    def near(self, kmers):
        hit = np.isin(self.codes, np.array(sorted(kmers)))
        d = np.zeros(self.N + 1, np.int64)
        st = np.nonzero(hit)[0]
        np.add.at(d, np.clip(st - self.W, 0, self.N), 1)
        np.add.at(d, np.clip(st + 7 + self.W, 0, self.N), -1)
        return (np.cumsum(d)[:self.N] > 0)[self.mask_idx]

def sites(seeds):  # seeds = nt2-8 strings (DNA)
    out = set()
    for s in seeds:
        out.add(code(rc(s)))                 # 7mer-m8
        out.add(code(rc(s[:6]) + "A"))       # 7mer-A1
    return out

def enrich(idx, S, seg, near):
    f = np.add.reduceat(near.astype(float), seg) / idx.lens
    tot = np.add.reduceat(S, seg)
    return (S * near).sum() / (tot * f).sum()

def random_seeds(seeds, exclude):
    out = []
    for s in seeds:
        gc = sum(ch in "GC" for ch in s)
        while True:
            r = "".join(rng.permutation(list("GC" * 4))[:gc].tolist() + rng.choice(list("AT"), 7 - gc).tolist())
            r = "".join(rng.permutation(list(r)))
            if r not in exclude: out.append(r); break
    return out

def top_seeds(counts_tsv, col, n):
    fam = {}
    for r in csv.DictReader(open(counts_tsv), delimiter="\t"):
        s = r["sequence"].upper().replace("U", "T")[1:8]
        fam[s] = fam.get(s, 0) + float(r[col])
    return [s for s, v in sorted(fam.items(), key=lambda x: -x[1])[:n] if v > 0]

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--counts", required=True)
    p.add_argument("--data", nargs="+", required=True, help="NAME=tsv[,tsv]  (observed signal)")
    p.add_argument("--pred", nargs="*", default=[], help="NAME=pred.tsv@DATANAME (predicted probs on DATANAME's UTRs)")
    p.add_argument("--seeds", nargs="+", required=True, help="SEEDNAME=count_column")
    p.add_argument("--pairs", nargs="*", default=None, help="DATANAME:SEEDNAME to score (default all)")
    p.add_argument("--top", type=int, default=20); p.add_argument("--W", type=int, default=20)
    p.add_argument("--min-total", type=float, default=50); p.add_argument("--n-random", type=int, default=100)
    p.add_argument("--scale", nargs="*", default=[], help="DATANAME=w: --min-total counts reads = sum / w (box targets)")
    a = p.parse_args()
    scale = {k: float(v) for k, v in (s.split("=", 1) for s in a.scale)}
    seedsets = {k: top_seeds(a.counts, v, a.top) for k, v in (s.split("=", 1) for s in a.seeds)}
    allreal = set().union(*seedsets.values())
    rand = {k: [random_seeds(v, allreal) for _ in range(a.n_random)] for k, v in seedsets.items()}
    for k, v in seedsets.items(): print(f"# seeds {k}: {' '.join(v)}", flush=True)
    data = {}
    for d in a.data:
        k, paths = d.split("=", 1)
        nm, sq, sg = [], [], []
        for pth in paths.split(","):
            x = load(pth, a.min_total, scale=scale.get(k, 1.0)); nm += x[0]; sq += x[1]; sg += x[2]
        data[k] = (nm, sq, sg)
    preds = {}
    for d in a.pred:
        k, rest = d.split("=", 1); pth, dk = rest.split("@")
        pr = {}
        with open(pth) as f:
            r = csv.reader(f, delimiter="\t"); next(r)
            for row in r: pr[row[3]] = np.array(row[5].split(","), dtype=float)
        preds[k] = (pr, dk)
    print(f"{'signal':<34}{'seeds':<12}{'n_utr':>7}{'E':>8}{'E_rand':>8}{'ratio':>8}{'p':>7}", flush=True)
    def run(label, seqs, S_list, sk):
        idx = Index(seqs, a.W)
        S = np.concatenate(S_list); seg = np.concatenate([[0], np.cumsum([len(s) for s in S_list])[:-1]])
        e = enrich(idx, S, seg, idx.near(sites(seedsets[sk])))
        er = np.array([enrich(idx, S, seg, idx.near(sites(r))) for r in rand[sk]])
        print(f"{label:<34}{sk:<12}{len(seqs):>7}{e:>8.3f}{er.mean():>8.3f}{e/er.mean():>8.3f}{(1+(er>=e).sum())/(1+len(er)):>7.3f}", flush=True)
    pairs = [x.split(":") for x in a.pairs] if a.pairs else [(d, s) for d in data for s in seedsets]
    for dk, sk in pairs:
        if dk in data:
            nm, sq, sg = data[dk]; run(dk, sq, sg, sk)
    for pk, (pr, dk) in preds.items():
        nm, sq, sg = data[dk]
        keep = [i for i, n in enumerate(nm) if n in pr and len(pr[n]) == len(sg[i])]
        sk = [s for d, s in pairs if d == dk][0]
        run(f"obs {dk} (pred UTRs)", [sq[i] for i in keep], [sg[i] for i in keep], sk)
        run(f"pred {pk}", [sq[i] for i in keep], [pr[nm[i]] * sg[i].sum() for i in keep], sk)

main()
