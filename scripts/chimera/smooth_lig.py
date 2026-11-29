"""Spread each ligation-point count over a centred box of +-H nt (integer counts)."""
import sys, numpy as np
src, dst, H = sys.argv[1], sys.argv[2], int(sys.argv[3])
ker = np.ones(2 * H + 1, dtype=np.int64)
with open(src) as fi, open(dst, "w") as fo:
    for line in fi:
        p = line.rstrip("\n").split("\t")
        y = np.array(p[13].split(","), dtype=np.int64)
        p[13] = ",".join(map(str, np.convolve(y, ker)[H:H + len(y)]))
        fo.write("\t".join(p) + "\n")
