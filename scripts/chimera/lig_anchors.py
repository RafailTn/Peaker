"""Per-read ligation anchors from HybriDetector per-sample intermediates (read-only).
Uses mreseeker's relabel_chimeras.load_sample (HybriDetector filters + high-confidence + unique miRNA;
anchor = ligation point in mRNA sense: miRNA-first -> target 5' end, target-first -> target 3' end).
Writes one row per (chr, pos0, strand) with summed unique chimeric reads."""
import argparse, importlib.util, os
from multiprocessing import Pool
import pandas as pd
spec = importlib.util.spec_from_file_location("rc", os.path.join(os.environ["MRESEEKER"], "src/cnn/relabel_chimeras.py"))   # MRESEEKER = mreseeker checkout
rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
p = argparse.ArgumentParser(); p.add_argument("--samples", nargs="+", required=True); p.add_argument("--out", required=True)
p.add_argument("--exclude-mirna", nargs="*", default=["hsa-miR-1-3p", "hsa-miR-124-3p"])
a = p.parse_args()
def one(s):
    d = rc.load_sample(s)
    d = d[~d.smallrna.isin(a.exclude_mirna)]
    return pd.DataFrame({"chr": "chr" + d["chr.g"].replace({"MT": "M"}), "pos0": d.anchor.astype(int) - 1,
                         "strand": d.strand, "fwd": d.fwd, "n": d.Nunique.astype(int), "sample": s})
with Pool(min(10, len(a.samples))) as pool:
    parts = pool.map(one, a.samples)
d = pd.concat(parts)
print("reads (unique) per sample:", d.groupby("sample").n.sum().to_dict())
print("target-first share:", round((d.n * d.fwd).sum() / d.n.sum(), 3))
g = d.groupby(["chr", "pos0", "strand"]).n.sum().reset_index()
g.to_csv(a.out, sep="\t", index=False)
print("anchor positions:", len(g), "unique chimeric reads:", int(g.n.sum()))
