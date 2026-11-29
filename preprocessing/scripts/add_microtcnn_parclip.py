"""Append the AGO PAR-CLIP runs of the microT-CNN library compendium that aren't already in
manifest.tsv (the microCLIP set) to the manifest and to the aria2 download list.

Inputs are copies of the tables from the microT-CNN negatives replication project
(data/parclip/sources/microT-CNN/):
  ago_clip_libs.tsv        Supp. Table 8 of Zacharopoulou et al. 2025 (bbae678): 138 AGO-CLIP samples
  ago_clip_libs_extra.tsv  115 more public AGO-CLIP libraries, curated by hand
  ena_runs.tsv             ENA run accessions, sizes and MD5s for both tables
  ago_clip_sample_titles.tsv  GEO/ENA titles (used for the IP'd protein)

Adds a ``source`` column to the manifest: ``microCLIP`` (Supp. Table 1 of Paraskevopoulou 2018) or
``microT-CNN`` / ``microT-CNN-extra``.

    pixi run python scripts/add_microtcnn_parclip.py
"""

import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "data/parclip/sources/microT-CNN"
MAN = ROOT / "data/parclip/manifest.tsv"
ARIA = ROOT / "data/parclip/aria2_input.txt"


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def protein(title: str, chars: str) -> str:
    m = re.search(r"\bAGO\s*([1-4])", title + " " + chars, re.I)
    return f"AGO{m.group(1)}" if m else "AGO"


def main():
    man = read(MAN)
    cols = list(man[0].keys())
    if "source" not in cols:
        cols.append("source")
        for r in man:
            r["source"] = "microCLIP"
    have = {r["run"] for r in man}

    libs = {}
    for name, tag in [("ago_clip_libs.tsv", "microT-CNN"), ("ago_clip_libs_extra.tsv", "microT-CNN-extra")]:
        for r in read(SRC / name):
            libs[r["sample"]] = dict(r, source=tag)
    titles = {r["run"]: r for r in read(SRC / "ago_clip_sample_titles.tsv")}

    new = []
    for r in read(SRC / "ena_runs.tsv"):
        if r["group"] != "ago_clip" or "PAR-CLIP" not in r["label"] or r["run_accession"] in have:
            continue
        run = r["run_accession"]
        lab = r["label"].split("|")
        lib = libs.get(r["query_acc"]) or libs.get(run) or {}
        t = titles.get(run, {})
        url = "https://" + r["fastq_ftp"].split(";")[0]
        new.append({
            "role": "ago",
            "study": lab[0],
            "authors": lib.get("authors", ""),
            "cell_line": lab[1],
            "protein": protein(t.get("title", ""), t.get("characteristics", "")),
            "sample": t.get("title", "") or r["sample_alias"],
            "run": run,
            "read_count": r["read_count"],
            "fastq_bytes": r["fastq_bytes"].split(";")[0],
            "fastq_md5": r["fastq_md5"].split(";")[0],
            "local_path": f"raw/{run}.fastq.gz",
            "url": url,
            "source": "microT-CNN-extra" if len(lab) > 4 and lab[4] == "extra" else "microT-CNN",
        })

    with open(MAN, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        w.writerows(man + new)
    with open(ARIA, "a") as f:
        for r in new:
            f.write(f"{r['url']}\n  dir=raw\n  out={r['run']}.fastq.gz\n  checksum=md5={r['fastq_md5']}\n")
    gb = sum(int(r["fastq_bytes"]) for r in new) / 1e9
    print(f"added {len(new)} runs ({gb:.1f} GB) to {MAN.name} and {ARIA.name}")


if __name__ == "__main__":
    main()
