"""Count AGO-bound mature miRNA reads per library: sense reads whose 5' end is within 2 nt of the
mature 5' end (miRBase hg38 coordinates). Output: one TSV, rows = mature miRNA, cols = groups."""
import sys, csv, collections, pysam
from concurrent.futures import ProcessPoolExecutor
mir_tsv, manifest, bamdir, out = sys.argv[1:5]
mirs = [r for r in csv.DictReader(open(mir_tsv), delimiter="\t")]

def count(run):
    c = collections.Counter()
    try:
        bam = pysam.AlignmentFile(f"{bamdir}/{run}.bam")
    except Exception as e:
        return run, None
    for m in mirs:
        s, e, st = int(m["start"]), int(m["end"]), m["strand"]
        for r in bam.fetch(m["chrom"], max(0, s - 3), e + 3):
            if r.is_secondary or r.is_supplementary or r.is_unmapped:
                continue
            if (r.is_reverse and st == "+") or (not r.is_reverse and st == "-"):
                continue
            five = r.reference_start if st == "+" else r.reference_end - 1
            ref5 = s - 1 if st == "+" else e - 1   # miRBase start is 1-based
            if abs(five - ref5) <= 2:
                c[m["name"]] += 1.0 / (r.get_tag("NH") if r.has_tag("NH") else 1)
    return run, c

rows = list(csv.DictReader(open(manifest), delimiter="\t"))
def group(r):
    if r["role"] != "ago":
        return ("background:" + r["protocol"]) if r["role"] == "background" else None   # FLAG-GFP PAR-CLIP vs eCLIP size-matched inputs
    return ("eclip:" + r["cell_line"]) if r["protocol"] == "eclip" else ("parclip:" + r["tissue"])
runs = {r["run"]: group(r) for r in rows if group(r)}
tot = collections.defaultdict(collections.Counter)
with ProcessPoolExecutor(32) as ex:
    for run, c in ex.map(count, runs):
        if c is None:
            print("missing", run, file=sys.stderr); continue
        tot[runs[run]].update(c)
groups = sorted(tot)
with open(out, "w") as f:
    f.write("mirna\tsequence\t" + "\t".join(groups) + "\n")
    for m in mirs:
        f.write(m["name"] + "\t" + m["sequence"] + "\t" + "\t".join(f"{tot[g][m['name']]:.1f}" for g in groups) + "\n")
for g in groups:
    print(g, round(sum(tot[g].values())), file=sys.stderr)
