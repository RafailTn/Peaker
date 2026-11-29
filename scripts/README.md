# Scripts outside the pipeline

These are the eCLIP chimera-target builders and the evaluation scripts from 2026-11-15..19. They were written
in a Claude Code scratchpad that was later cleared, then recovered from the session transcript on 2026-11-29,
with every recorded patch replayed. `chimera/build_targets.sh` was checked to reproduce all existing chimera TSVs
in `data/parclip/processed/tsv` byte for byte.

Run from the repo root. Set `HYBRIDETECTOR` and `MRESEEKER` to the Hybridetector_pipeline and mreseeker checkouts
first; the scripts stop if a variable they need is unset. They read those tables read-only and write only into `data/parclip/processed/tsv`.

## `chimera/`: chimera-derived eCLIP targets

`build_targets.sh` rebuilds all of them. It needs the Snakemake outputs `eclip_<line>`, `eclip_hek293t_matched` and
`eclip_input_hek293t` first.

| Target suffix | Script | What the per-base counts are |
|---|---|---|
| `_chimask` | `build_chim.py` | eCLIP coverage, zeroed outside ±25 nt of any chimera target window |
| `_chimdens` | `build_chim.py` | Sum of chimera unique-read counts over each chimera's target window (no non-chimeric reads) |
| `eclip_pool_chimdens` | `pool_lines.py` | The five per-line `_chimdens` (HEK293T, HSPC, Kasumi-1, SUM159PT, SAEC), each line weighted equally |
| `_chimlig` | `lig_anchors.py` + `build_lig_peak.py` | Each unique chimeric read counted once, at its ligation point |
| `_chimpeak` | `build_lig_peak.py` | Non-chimeric IP read starts kept only in peaks enriched ≥2× over the size-matched input and within 20 nt of a ligation point |
| `_chimlig25`, `_chimlig12` | `smooth_lig.py` | `_chimlig` spread over a centred box of ±25 / ±12 nt |
| `_chimligfwd` | `shift_lig.py` | `_chimlig` spread over [ligation point, +50 nt], i.e. 3′ of the junction in transcript orientation |

Chimera sources:
- **HEK293T mask and density:** the labelled Manakov 2022 tables (`Hybridetector_pipeline/data/AGO2_eCLIP_Manakov2022_{train,test,leftout}_v7.tsv`, label 1).
- **HEK293T ligation points:** the 10 Expt1/4/9 ChimeCLIP libraries, loaded through mreseeker's `relabel_chimeras.load_sample`.
- **HSPC, Kasumi-1, SUM159PT:** the raw HybriDetector `*.unified_length_all_types_unique_high_confidence.tsv` tables, miRNA rows only.
- **SAEC:** `mreseeker/data/gse304955_novel_labelled_v7.tsv`.

miR-1-3p and miR-124-3p chimeras are dropped everywhere, because those miRNAs were over-expressed in Manakov Expt8.

Box targets (`_chimdens`, `_chimlig25`, `_chimligfwd`) copy each read onto about 50 bases. So their per-UTR sums are
not read counts. Use `compare_preds.py --reads NAME=50` (or `seed_enrich.py --scale`) to filter UTRs by reads.

## `eval/`: scoring

- **`compare_preds.py`:** scores `predict_two_component.py` outputs against several targets. It reports profile
  Spearman/Pearson, bits per read, peak AP, affinity Spearman, partial affinity Spearman vs background, an optional
  split-half ceiling, and `--reads` filters.
- **`seed_enrich.py`:** enrichment of observed or predicted signal near 7mer seed sites of a line's top miRNAs,
  against GC-matched random seed sets.
- **`mirna_counts.py`:** per-group mature-miRNA read counts from the pipeline BAMs. These are the `--counts` input of
  `seed_enrich.py`. It has one column per `eclip:<cell_line>` and `parclip:<tissue>` group, plus `background:parclip`
  (FLAG-GFP) and `background:eclip` (HEK293T size-matched inputs). Run it with the preprocessing env:
  `pixi run --manifest-path preprocessing/pixi.toml python -I scripts/eval/mirna_counts.py $MRESEEKER/data/mirbase_mature_hg38.tsv data/parclip/manifest.tsv data/parclip/processed/bam data/parclip/processed/mirna_counts.tsv`.
- **`build_halves.sh`:** split-half replicate TSVs of the HEK293T eCLIP IPs and inputs (raw, input-subtracted and
  chimera-masked) in `data/parclip/processed/halves/`, for `compare_preds.py --ceiling`.

## `runs/`: run records

These are the shell scripts that trained and evaluated each target, in order: `insub_halves`, `insub`, `chim`,
`chim_lines`, `chim2`–`chim5`, `rescore`. Logs are in `logs/` under the same names (`eclip_chim*.log`,
`rescore_reads.log`, `eclip_insub.log`, …).

Script paths are rewritten to the repo. Two inputs of the records were scratch outputs that were lost. They were
regenerated on 2026-11-29 in permanent locations:
- **`data/parclip/processed/halves/`:** the split-half TSVs for `--ceiling`, built by `eval/build_halves.sh`.
  `runs/insub_halves.sh` is the original template and does not run as is.
- **`data/parclip/processed/mirna_counts.tsv`:** built by `eval/mirna_counts.py` (log in `logs/mirna_counts.log`).
