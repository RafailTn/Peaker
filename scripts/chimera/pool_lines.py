"""Pool per-line chimera targets with equal weight per line (scaled to the mean train total), like build_tsv --pool equal_library."""
import argparse, json, numpy as np
p = argparse.ArgumentParser()
p.add_argument("--train", nargs="+", required=True); p.add_argument("--test", nargs="+", required=True)
p.add_argument("--names", nargs="+", required=True)
p.add_argument("--out-train", required=True); p.add_argument("--out-test", required=True); p.add_argument("--summary", required=True)
a = p.parse_args()
def load(f): return [l.rstrip("\n").split("\t") for l in open(f)]
tr = [load(f) for f in a.train]; te = [load(f) for f in a.test]
for sets in (tr, te):
    for s in sets[1:]: assert [r[3] for r in s] == [r[3] for r in sets[0]] and [r[12] for r in s] == [r[12] for r in sets[0]]
tot = [sum(np.array(r[13].split(","), float).sum() for r in s) for s in tr]
w = [np.mean(tot) / t for t in tot]
for sets, out in ((tr, a.out_train), (te, a.out_test)):
    with open(out, "w") as fo:
        for i, r0 in enumerate(sets[0]):
            acc = sum(wi * np.array(s[i][13].split(","), float) for wi, s in zip(w, sets))
            fo.write("\t".join(r0[:13] + [",".join(map(str, np.rint(acc).astype(int)))]) + "\n")
json.dump({"lines": a.names, "train_totals": tot, "weights": w}, open(a.summary, "w"), indent=1)
print({n: (round(t / 1e6, 2), round(x, 3)) for n, t, x in zip(a.names, tot, w)})
