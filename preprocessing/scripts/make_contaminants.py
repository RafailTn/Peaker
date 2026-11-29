"""Build the contaminant FASTA (DNA alphabet): the SortMeRNA rRNA database
(SILVA/RFAM bacterial, archaeal and eukaryotic rRNA), the human 45S rRNA
(18S/5.8S/28S cut from U13369.1, without the spacers) and human mature tRNAs
(GtRNAdb, with CCA added)."""

from __future__ import annotations

import argparse

# 1-based inclusive coordinates of the mature rRNAs in U13369.1
U13369_RRNA = {"18S": (3657, 5527), "5.8S": (6623, 6779), "28S": (7935, 12969)}


def read_fasta(path):
    name, seq = None, []
    with open(path) as f:
        for line in f:
            line = line.rstrip()
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(seq)
                name, seq = line[1:].split()[0], []
            elif line:
                seq.append(line)
    if name is not None:
        yield name, "".join(seq)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--sortmerna", required=True)
    p.add_argument("--rdna", required=True, help="U13369.1 FASTA")
    p.add_argument("--trna", required=True, help="GtRNAdb mature tRNA FASTA")
    p.add_argument("out")
    a = p.parse_args()
    n = 0
    with open(a.out, "w") as out:
        def put(name, seq):
            nonlocal n
            out.write(f">{name}\n{seq.upper().replace('U', 'T')}\n")
            n += 1
        for i, (name, seq) in enumerate(read_fasta(a.sortmerna)):
            put(f"smr{i}|{name.split(';')[-1][:40]}", seq)
        (_, rdna), = read_fasta(a.rdna)
        for k, (s, e) in U13369_RRNA.items():
            put(f"human_{k}_rRNA", rdna[s - 1:e])
        for name, seq in read_fasta(a.trna):
            put(name.replace("Homo_sapiens_", ""), seq + "CCA")
    print(f"wrote {n} contaminant sequences to {a.out}")


if __name__ == "__main__":
    main()
