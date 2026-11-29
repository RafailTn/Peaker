# PAR-CLIP preprocessing

This pipeline turns the AGO PAR-CLIP FASTQs in `../data/parclip` (see that folder's README and
`manifest.tsv`) into the TSV format read by `src/data.py`: BED12 + spliced 3'UTR sequence + comma-separated per-base counts.

```bash
cd preprocessing
pixi install                      # env defined in pixi.toml (snakemake, cutadapt, STAR, samtools, pysam)
pixi run pipeline                 # run everything (64 cores; edit the task in pixi.toml to change)
pixi run pipeline -n              # dry run
pixi run pipeline counts_only     # stop after per-run counting and QC
```

Runs that are still downloading (an `.aria2` sidecar exists) are skipped with a warning. Rerun the
pipeline when they finish and the pooled TSVs are rebuilt.

## Steps

| Rule | What it does |
|---|---|
| `download_genome`, `download_gtf`, `faidx`, `star_index` | GENCODE v44 / GRCh38 into `../data/reference` |
| `utr_bed` | One spliced 3'UTR per protein-coding gene (`Ensembl_canonical` transcript). The UTR is the part downstream of CDS + stop codon, written as BED12 |
| `detect_adapter` | Picks each run's 3' adapter from a list of known small-RNA adapters (de novo assembly as a fallback), plus any fixed 5' barcode. The barcode is found from per-position consensus on reads that aren't adapter dimers. Found: Illumina v1.5 `TCGTATGCC…` in most studies, TruSeq `TGGAATTC…` in Whisnant, and 5-nt 5' barcodes in Gottwein/Skalsky |
| `trim` | cutadapt: 3' adapter and Illumina RA5 5' adapter (`-n 2`, so 5'-adapter/3'-adapter dimers become empty and are dropped), `-u <5' barcode length>`, `-q 20`, `--trim-n`, min length 18 |
| `align` | STAR end-to-end (no soft-clipping), ≤2 mismatches and ≤10% of read length (T>C reads still align, short junk doesn't), ≤10 loci, spliced with the GENCODE junctions |
| `mask_bed` | Small-RNA genes (miRNA, snoRNA, snRNA, …) from GENCODE. Reads overlapping them on the same strand are not counted, because mature miRNAs from intra-UTR miRNA genes such as MIR21 in VMP1 would otherwise be the largest "peaks" |
| `download_contaminants`, `contaminant_index` | bowtie2 index of the SortMeRNA v4.3 rRNA database (bacterial, archaeal and eukaryotic), human 18S/5.8S/28S rRNA (from U13369.1) and GtRNAdb mature tRNAs (+CCA) |
| `contam_filter` | Aligns each unique UTR read to the contaminants (sense strand, no gaps, ≤2 mismatches). Reads that match a contaminant perfectly, or with fewer mismatches than they have on the genome (STAR `nM`), are excluded from counting. In the background libraries this removes about two thirds of UTR reads, and in a typical AGO run about 9% |
| `count` | Per-UTR, per-base, strand-specific tracks from unique (NH==1), unmasked sense reads: `coverage`, `tc` (T>C crosslink sites, from the MD tag) and `read_start` |
| `build_tsv` | Sums runs per group and writes `tsv/{group}.{signal}.3UTR.{all_chrs_except_chr10,only_chr10}.tsv` |
| `qc_summary` | `qc_summary.tsv`: adapter, trimming, mapping rate, sense fraction and T>C per read for each run |

Outputs are under `../data/parclip/processed/`. Groups (pooled libraries), signals, test chromosomes,
mismatch limits and so on are set in `config.yaml`. The default groups are `ago_all` (all AGO libraries),
`ago2_hek293`, and `background_flag_gfp`, which is only built when `include_background: true`.

## eCLIP runs

The manifest's `protocol` column (default `parclip`) also brings in AGO2 eCLIP runs. eCLIP FASTQs are symlinks in
`../data/parclip/eclip/` to Hybridetector_pipeline's preprocessed reads, which are already adapter-trimmed with the UMI in
the read name. For them the pipeline:
- trims no adapter or 5′ barcode (the `trim` rule runs with adapter `none` and `-u 0`; quality and length filters still apply);
- collapses duplicates by UMI + 5′ position when `umi: true` (by sequence otherwise, as for HCT116);
- takes the strand from the `library_strand` column when it is set.

eCLIP groups set `protocol: eclip`:
- **Per cell line:** `eclip_<line>`, plus `eclip_all`.
- **Leave-one-cell-line-out:** `eclip_loco_minus_<line>`. HCT116 is left out of every pool.
- **Input subtraction:** `eclip_hek293t_matched` (the HEK293T IPs that have a size-matched input) and
  `eclip_input_hek293t` (those inputs, `role: background`).

A group may not mix `condition`s of one cell line; the Snakefile raises an error.

Groups in `library_normalise` also get a `{group}_libnorm` version, in which each library is scaled to equal weight
before pooling.

`background_subtract.pairs` adds named IP-minus-input targets beside the `{group}_bgsub` ones. Each pair is
`{group, background, scale}`, and its output is named by the pair (`eclip_hek293t_insub`, `eclip_hek293t_insub_total`).

Chimera-derived eCLIP targets are built outside the pipeline, by `../scripts/chimera/build_targets.sh`
(see `../scripts/README.md`).

## Training on the output

```bash
python src/train_two_component.py \
    --train data/parclip/processed/tsv/ago_all.coverage.3UTR.all_chrs_except_chr10.tsv \
    --val   data/parclip/processed/tsv/ago_all.coverage.3UTR.only_chr10.tsv \
    --out   checkpoints/parclip_ago_all_coverage.pt
```

## Things to check after a run

Expect unique mapping rates of only about 10-30%. These old AGO PAR-CLIP libraries are full of adapter dimers
(including 5'-adapter remnants `…CTACAGTCCGACGATC`), bacterial rRNA contamination and miRNAs. STAR reports most of
these as "too many mismatches". Reference test run: SRR592685 (EF3D-AGO2) had 13% unique,
sense fraction 0.95 and 0.72 T>C per read. Every T>C event fell on a T in the output sequence.

- `sense_fraction` in `qc_summary.tsv` should be well above 0.5. If a library is antisense,
  set `library_strand: antisense` for it. This is currently a global setting.
- Look for single-UTR pileups. A UTR that takes a large share of a run's reads is almost always an artifact:
  the adapter remnant `TTCTACAGTCCGACGATC` once put 1.5M reads on one RWDD2A position, and miR-21 piled up in the VMP1 UTR.
  Check the dominant read sequence in the BAM.
- `tc_per_read` is typically 0.2–0.6 for real PAR-CLIP. Values near 0 suggest a failed conversion or a mis-trimmed adapter.
- A low `uniquely_mapped_pct` together with a high `too_short_pct` usually means the adapter or barcode was not fully trimmed.
  Compare against `trim/{run}.adapter.json`.

## Run selection and duplicates

`exclude_runs` in `config.yaml` lists runs that are processed and kept in `qc_summary.tsv` (column `in_groups`)
but left out of every pooled TSV. It is empty now. On 2026-11-14, 34 AGO runs with < 10k unique UTR reads or a sense
fraction < 0.85 were removed from the manifest and their files deleted. They are listed, with QC numbers and download
URLs, in `data/parclip/dropped_runs.tsv`.

`max_copies_per_sequence: 1` collapses PCR duplicates: each library keeps one read per distinct sequence and strand
(T>C variants stay separate). Most libraries are 35-90% duplicates (column `utr_duplicate_frac`). The C8166 and
SRR1532978 libraries are ~98% duplicates, so after collapsing they add only a few thousand reads. Without collapsing,
single-library pileups dominated the pooled signal (ZNF703 from SRR189784, ARL6IP1/DAZAP2 from SRR1532979). Now the top
`ago_all` UTRs are well-known miRNA targets (NUFIP2, CCND2, TAOK1, KLHL15, SOX4).

Duplicates are collapsed per *library*, not per run. Runs that share a `library` value in the manifest (the HCT116
ERP002007 libraries, each sequenced on 3 lanes) are counted together by `count_library` from all their BAMs into
`counts/library/{lib}.npz`, so a molecule seen on several lanes is kept once. Collapsing per lane would keep about
twice as many HCT116 reads (1.07M vs 0.52M). Pooled TSVs use one count file per library. `qc_summary.tsv` stays per run.

## Background-subtracted targets

`background_subtract` in `config.yaml` writes `tsv/{group}_bgsub.{signal}.3UTR.*.tsv` for HEK293 groups (`ago2_hek293`, `ago_hek293` =
all 13 HEK293 AGO runs). The FLAG-GFP background is scaled and subtracted per base: `max(AGO - s*bg, 0)`, rounded. `s` is the
median per-UTR AGO/background ratio on the train split (coverage: 4.6 for `ago_hek293`, 2.8 for `ago2_hek293`). The result for `ago_hek293.coverage`:
- 88% of counts are kept overall.
- Abundant non-targets lose most of their signal: ARHGDIA keeps 20%, KHSRP 54%, TMBIM6 63%.
- Known miRNA targets keep 87-92% (KLHL15, ZNF703, PMAIP1, SOX4, NUFIP2).

The bgsub TSVs are still written, but models train on the raw TSVs by default. 5-fold chromosome CV (`ago_hek293.coverage`, raw-trained vs bgsub-trained):
- Profile Spearman: a tie. Each model scores about 0.01 higher on its own target type.
- Affinity Spearman: +0.006 to +0.009 for bgsub.
- Partial affinity Spearman, controlling for background: 0.521 vs 0.485 for bgsub, better in 4 of 5 folds.
The gain was too small to justify a target that only exists for HEK293.
- 467 of 9,343 UTRs with >=200 counts lose more than half.

`tc` and `read_start` lose only 1-4% of their counts.
Set `scale: total` for library-size scaling instead (larger `s`, stronger subtraction).
