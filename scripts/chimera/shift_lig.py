"""Spread each ligation-point count over [lig+A, lig+B] in transcript orientation (integer counts)."""
import sys, numpy as np
src, dst, A, B = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
ker = np.ones(B - A + 1, dtype=np.int64)
with open(src) as fi, open(dst, "w") as fo:
    for line in fi:
        p = line.rstrip("\n").split("\t")
        y = np.array(p[13].split(","), dtype=np.int64)
        full = np.convolve(y, ker)          # full[j] = sum_k y[j-k], k=0..B-A
        out = np.zeros(len(y), dtype=np.int64)
        lo = A                               # out[j] = sum y[i] for j-B <= i <= j-A  -> full index j-A
        idx = np.arange(len(y)) - lo
        ok = (idx >= 0) & (idx < len(full)); out[ok] = full[idx[ok]]
        p[13] = ",".join(map(str, out))
        fo.write("\t".join(p) + "\n")
