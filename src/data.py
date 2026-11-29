"""Dataset and encoding utilities for AGO2-eCLIP per-base regression.

The TSV is a BED12-like format. Column 13 (1-indexed) is the nucleotide
sequence; column 14 is a comma-separated vector of per-base AGO2-eCLIP
read counts of the same length as the sequence.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset

csv.field_size_limit(sys.maxsize)

SEQ_COL = 12
VAL_COL = 13

# A, C, G, T -> one-hot rows 0..3; everything else (N, ambiguous) -> all zeros.
_BASE_IDX = np.full(256, -1, dtype=np.int8)
for ch, i in (("A", 0), ("C", 1), ("G", 2), ("T", 3),
              ("a", 0), ("c", 1), ("g", 2), ("t", 3)):
    _BASE_IDX[ord(ch)] = i


def encode_sequence(seq: str) -> np.ndarray:
    """Return a (4, L) float32 one-hot encoding. Non-ACGT bases -> all zeros."""
    arr = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    idx = _BASE_IDX[arr]
    out = np.zeros((4, arr.shape[0]), dtype=np.float32)
    valid = idx >= 0
    out[idx[valid], np.nonzero(valid)[0]] = 1.0
    return out


def parse_values(raw: str) -> np.ndarray:
    return np.fromstring(raw, sep=",", dtype=np.float32)


@dataclass
class Record:
    chrom: str
    start: str
    end: str
    transcript: str
    seq: str
    values: np.ndarray  # shape (L,)


def iter_records(tsv_path: str | Path) -> Iterator[Record]:
    with open(tsv_path, "r", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        for row in reader:
            if len(row) <= VAL_COL:
                continue
            seq = row[SEQ_COL]
            values = parse_values(row[VAL_COL])
            if len(seq) != values.shape[0] or len(seq) == 0:
                continue
            yield Record(
                chrom=row[0],
                start=row[1] if len(row) > 1 else "",
                end=row[2]   if len(row) > 2 else "",
                transcript=row[3] if len(row) > 3 else "",
                seq=seq,
                values=values,
            )


def dedup_records(records: list[Record], label: str = "") -> list[Record]:
    """Remove records with duplicate nucleotide sequences, keeping the first occurrence."""
    if not records:
        return records
    df = pl.DataFrame({"idx": range(len(records)), "seq": [r.seq for r in records]})
    keep_idx = (
        df.unique(subset=["seq"], keep="first")
        .sort("idx")["idx"]
        .to_list()
    )
    out = [records[i] for i in keep_idx]
    n_removed = len(records) - len(out)
    if n_removed:
        tag = f" ({label})" if label else ""
        print(f"  dedup{tag}: removed {n_removed} duplicate sequences "
              f"({len(records)} → {len(out)} records)")
    return out


class EclipDataset(Dataset):
    """Holds (sequence, per-base values) pairs in memory.

    For training, ``crop_len`` samples a window of that length per epoch.
    Three crop-start strategies are available (mutually exclusive):

    * **uniform** (default): start drawn uniformly from ``[0, L-crop_len]``.
    * **center_on_max**: window centered on ``argmax(values)``, clamped to
      sequence bounds. Deterministic per record — loses random-crop
      augmentation but guarantees the dominant peak is always in view.
    * **count_weighted_crop**: start drawn with probability proportional to
      the total observed counts in each candidate window,
      ``p(s) ∝ sum(values[s : s+crop_len]) + eps``.  This is importance
      sampling over crop positions: high-signal windows are visited more
      often while every position remains reachable (eps > 0).  All peaks
      are sampled in proportion to their magnitude, and the peak is never
      fixed to a particular relative position inside the window, so
      positional bias is avoided.  On all-zero sequences it degrades
      gracefully to uniform sampling.

    Short sequences (``L < crop_len``) are right-padded with ``N``/0 and a
    binary mask is returned regardless of the crop strategy.

    For evaluation pass ``crop_len=None``; the full sequence is returned and
    batches must be collated with :func:`pad_collate`.
    """

    def __init__(
        self,
        tsv_path: str | Path,
        crop_len: int | None = None,
        min_len: int = 1,
        log_transform: bool = False,
        center_on_max: bool = False,
        count_weighted_crop: bool = False,
        crop_weight_alpha: float = 1.0,
        tail_crop: bool = False,
        dedup: bool = True,
    ):
        if sum([center_on_max, count_weighted_crop, tail_crop]) > 1:
            raise ValueError(
                "center_on_max, count_weighted_crop, and tail_crop are mutually exclusive."
            )
        self.crop_len = crop_len
        self.log_transform = log_transform
        self.center_on_max = center_on_max
        self.count_weighted_crop = count_weighted_crop
        self.crop_weight_alpha = crop_weight_alpha
        self.tail_crop = tail_crop
        self.records: list[Record] = [
            r for r in iter_records(tsv_path) if r.values.shape[0] >= min_len
        ]
        if dedup:
            self.records = dedup_records(self.records)
        if not self.records:
            raise ValueError(f"No usable records in {tsv_path}")

    @classmethod
    def from_records(
        cls,
        records: list[Record],
        crop_len: int | None = None,
        min_len: int = 1,
        log_transform: bool = False,
        center_on_max: bool = False,
        count_weighted_crop: bool = False,
        crop_weight_alpha: float = 1.0,
        tail_crop: bool = False,
    ) -> "EclipDataset":
        """Create a dataset from a pre-loaded list of Record objects (e.g. one CV fold)."""
        if sum([center_on_max, count_weighted_crop, tail_crop]) > 1:
            raise ValueError(
                "center_on_max, count_weighted_crop, and tail_crop are mutually exclusive."
            )
        ds = cls.__new__(cls)
        ds.crop_len = crop_len
        ds.log_transform = log_transform
        ds.center_on_max = center_on_max
        ds.count_weighted_crop = count_weighted_crop
        ds.crop_weight_alpha = crop_weight_alpha
        ds.tail_crop = tail_crop
        ds.records = [r for r in records if r.values.shape[0] >= min_len]
        if not ds.records:
            raise ValueError("No usable records in provided list")
        return ds

    def __len__(self) -> int:
        return len(self.records)

    def _transform_y(self, y: np.ndarray) -> np.ndarray:
        return np.log1p(y) if self.log_transform else y

    def _count_weighted_start(self, vals: np.ndarray, L: int, cl: int) -> int:
        """Sample a crop start proportional to window count sums raised to alpha.

        Uses a cumsum to compute all window sums in O(L).  The alpha exponent
        is applied before the epsilon floor so the floor is invariant to alpha
        (alpha=1 → linear weighting; alpha>1 → sharper peak concentration;
        alpha→0 → uniform).  The epsilon ensures all-zero sequences fall back
        to uniform rather than raising a divide-by-zero error.
        """
        cs = np.concatenate([[0.0], np.cumsum(vals)])          # (L+1,)
        n_starts = L - cl + 1
        window_sums = cs[cl:] - cs[:n_starts]                  # (n_starts,)
        window_sums = window_sums ** self.crop_weight_alpha     # sharpen/flatten
        window_sums += 1e-6                                     # epsilon floor
        window_sums /= window_sums.sum()
        return int(np.random.choice(n_starts, p=window_sums))

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        seq, vals = rec.seq, rec.values
        L = len(seq)
        if self.crop_len is not None:
            cl = self.crop_len
            if L >= cl:
                if self.tail_crop:
                    start = L - cl
                elif self.center_on_max:
                    peak = int(np.argmax(vals))
                    start = peak - cl // 2
                    start = max(0, min(start, L - cl))
                elif self.count_weighted_crop:
                    start = self._count_weighted_start(vals, L, cl)
                else:
                    start = int(np.random.randint(0, L - cl + 1))
                seq = seq[start : start + cl]
                vals = vals[start : start + cl]
                mask = np.ones(cl, dtype=np.float32)
            else:
                pad = cl - L
                seq = seq + ("N" * pad)
                vals = np.concatenate([vals, np.zeros(pad, dtype=np.float32)])
                mask = np.concatenate(
                    [np.ones(L, dtype=np.float32), np.zeros(pad, dtype=np.float32)]
                )
        else:
            mask = np.ones(L, dtype=np.float32)

        x = encode_sequence(seq)
        y = self._transform_y(vals)
        return (
            torch.from_numpy(x),
            torch.from_numpy(y),
            torch.from_numpy(mask),
        )


def pad_collate(batch):
    """Pad variable-length samples on the right to the longest in the batch."""
    xs, ys, ms = zip(*batch)
    L = max(x.shape[1] for x in xs)
    B = len(xs)
    X = torch.zeros(B, 4, L, dtype=torch.float32)
    Y = torch.zeros(B, L, dtype=torch.float32)
    M = torch.zeros(B, L, dtype=torch.float32)
    for i, (x, y, m) in enumerate(zip(xs, ys, ms)):
        li = x.shape[1]
        X[i, :, :li] = x
        Y[i, :li] = y
        M[i, :li] = m
    return X, Y, M
