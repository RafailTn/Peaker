# Peaker

Peaker predicts per-base AGO CLIP read profiles over human 3′UTR sequences. The model is a dilated residual CNN with
two heads:
- a **distribution head**, which says *where* along the UTR AGO binds (a softmax over positions);
- an **affinity head**, which says *how much* (an attention-pooled log-rate for the UTR's total reads).

Predicted counts are `exp(affinity) × softmax(distribution)`. Training minimises a multinomial loss for the profile plus a
negative-binomial (or Poisson) loss for the total.

Training data come from two sources:
- **AGO PAR-CLIP:** 68 runs across tissues and cell lines, collected from the microCLIP paper (Paraskevopoulou et al.,
  *Nat Commun* 2018) and the microT-CNN AGO-CLIP compendium.
- **AGO2 eCLIP:** HEK293T (Manakov et al. 2022), SAEC, SUM159PT, HSPC, Kasumi-1 and HCT116.

## Layout

| Path | Contents |
|---|---|
| `src/` | Model, training, Optuna tuning and prediction (`train_two_component.py`, `tune_two_component.py`, `predict_two_component.py`, `data.py`, `metrics.py`) |
| `preprocessing/` | Snakemake pipeline: FASTQ → per-base counts over canonical 3′UTRs → training TSVs. See [`preprocessing/README.md`](preprocessing/README.md) |
| `scripts/chimera/` | Chimera-derived eCLIP targets built from HybriDetector chimera tables (`build_targets.sh`) |
| `scripts/eval/` | Scoring of predictions against several targets, seed-site enrichment, miRNA read counts, split-half ceilings |
| `scripts/runs/` | Records of the training and evaluation runs for the eCLIP experiments |
| `data/parclip/` | Run manifest (`manifest.tsv`), dropped runs, download list and source tables. The FASTQs and outputs are not in the repo |
| `deps/` | pixi environment for training (CUDA PyTorch) |
| `models/` | Two trained AGO2 eCLIP checkpoints (see [Models](#models)) |

See [`scripts/README.md`](scripts/README.md) for what each chimera target is.

## Models

Two AGO2 eCLIP checkpoints, about 2.2 MB each, are included. Both use the default architecture (128 channels,
8 dilated residual blocks, negative-binomial affinity) and were trained with chr10 held out.

| Checkpoint | Trained on | Use it for |
|---|---|---|
| `models/eclip_all.coverage.pt` | Coverage of all IP reads, pooled over six cell lines (HEK293T, SAEC, SUM159PT, HSPC, Kasumi-1, HCT116) | Predicting total AGO2 eCLIP coverage |
| `models/eclip_pool_chimdens.coverage.pt` | Chimera read density (miRNA–target chimeras only), each of five lines weighted equally (no HCT116, which has no chimeras) | Predicting chimera-supported, miRNA-guided AGO2 binding |

```bash
pixi run --manifest-path deps/pixi.toml python src/predict_two_component.py \
    --checkpoint models/eclip_pool_chimdens.coverage.pt --tsv <utrs.tsv> --out <predictions.tsv>
```

### Comparison on the chr10 test UTRs

Metrics are computed over UTRs with ≥ 10 reads. The pooled PAR-CLIP model (`ago_all`, not included) is shown as a reference.

| Target | Metric | `eclip_all` | `eclip_pool_chimdens` | PAR-CLIP `ago_all` |
|---|---|---|---|---|
| Raw eCLIP coverage, 6 lines | profile Spearman | **0.30–0.40** | 0.07–0.23 | 0.08–0.13 |
| Chimera density, 5 lines | profile Spearman | 0.12–0.16 | **0.21–0.38** | 0.10–0.19 |
| PAR-CLIP, all tissues | profile Spearman | 0.12 | **0.26** | 0.47 |
| PAR-CLIP, HEK293 | profile Spearman | 0.02 | **0.21** | 0.33 |
| FLAG-GFP background (non-AGO) | profile Spearman | 0.09 | −0.06 | 0.11 |
| All AGO targets | affinity partial Spearman (given background) | 0.05–0.17 | **0.20–0.42** | 0.12–0.27 |
| HEK293T UTRs | seed-site enrichment of predictions | 1.10× | **1.79×** | 1.45× |

How the metrics are defined:
- **Profile Spearman:** the per-UTR correlation between predicted and observed per-base profiles.
- **Affinity partial Spearman:** the correlation of the predicted UTR total with the observed total, controlling for
  the FLAG-GFP background total.
- **Seed-site enrichment:** the share of signal within ±20 nt of 7mer-m8 and 7mer-A1 sites of the 20 most abundant HEK293T seed families,
  relative to GC-matched random seed sets. All values have p ≤ 0.01. For comparison, the observed signals give: raw
  eCLIP coverage 1.34×, chimera density 2.71×, PAR-CLIP T>C sites 2.43×.

Raw eCLIP coverage is only weakly seed-enriched. `eclip_all` reproduces it well, but its predictions carry little
miRNA-site signal and do not transfer to PAR-CLIP. `eclip_pool_chimdens` learns miRNA-guided binding: its predictions
are seed-enriched, track an independent protocol (PAR-CLIP) and do not follow the non-AGO background.

The chimera model does have weaknesses:
- **Raw coverage:** it predicts raw coverage poorly; its profiles are too peaked for broad coverage.
- **Sparse targets:** chimera density covers few UTRs in the smaller lines (61 chr10 UTRs for SAEC), so its per-line
  values there are noisy.

These comparisons are made with `scripts/eval/compare_preds.py` (with `--reads` filters) and `scripts/eval/seed_enrich.py`.

## Setup

Both environments use [pixi](https://pixi.sh) and target linux-64.

```bash
pixi install --manifest-path deps/pixi.toml            # training env: python 3.11, pytorch-gpu, polars, scipy, scikit-learn, optuna
pixi run --manifest-path deps/pixi.toml check          # prints the torch version and whether a GPU is visible
cd preprocessing && pixi install                       # pipeline env: snakemake, cutadapt, STAR, bowtie2, samtools, pysam
```

## Data

The reads, the reference genome and every pipeline output are left out of the repository (about 260 GB).

To rebuild them:

1. **Download the PAR-CLIP FASTQs.** From `data/parclip/`, run
   `aria2c -i aria2_input.txt -j 4 -x 4 -c --check-integrity=true`. This checks each file against its ENA MD5.
2. **Get the eCLIP FASTQs.** These are not downloaded by this repo. They are the preprocessed (trimmed, UMI-tagged)
   reads of a separate HybriDetector pipeline, symlinked into `data/parclip/eclip/`. The manifest lists their
   GEO/SRA accessions.
3. **Run the pipeline:** `cd preprocessing && pixi run pipeline`.
   - It downloads GENCODE v44 / GRCh38 and builds the STAR and contaminant indexes.
   - It writes `data/parclip/processed/tsv/{group}.{signal}.3UTR.{all_chrs_except_chr10,only_chr10}.tsv`.
   - Groups and parameters are set in `preprocessing/config.yaml`.
4. **Optional: chimera targets.** `scripts/chimera/build_targets.sh` builds them. It needs the HybriDetector chimera tables.

### TSV format

The TSVs are BED12-like, one row per 3′UTR:
- Column 13 (0-based 12) holds the spliced UTR sequence.
- Column 14 holds comma-separated per-base counts of the same length.

The signals are `coverage`, `tc` (T>C crosslink sites, meaningful only for PAR-CLIP) and `read_start`. chr10 is the held-out test chromosome.

## Usage

Run from the repo root inside the training env (`pixi run --manifest-path deps/pixi.toml python ...`):

```bash
T=data/parclip/processed/tsv

# Train
python src/train_two_component.py \
    --train $T/ago_all.coverage.3UTR.all_chrs_except_chr10.tsv \
    --val   $T/ago_all.coverage.3UTR.only_chr10.tsv \
    --out   checkpoints/ago_all.coverage.pt

# 5-fold chromosome cross-validation (the --val file becomes a held-out test set for every fold)
python src/train_two_component.py --train ... --val ... --out ... --kfold 5

# Hyperparameter search
python src/tune_two_component.py --train ... --val ... --n-trials 50 --epochs-per-trial 8

# Predict: TSV with log_affinity, predicted_probs and predicted_counts per UTR
python src/predict_two_component.py --checkpoint checkpoints/ago_all.coverage.pt \
    --tsv $T/ago_all.coverage.3UTR.only_chr10.tsv --out predictions/ago_all.chr10.tsv

# Score predictions against one or more targets
python scripts/eval/compare_preds.py --pred model=predictions/ago_all.chr10.tsv \
    --target parclip=$T/ago_all.coverage.3UTR.only_chr10.tsv
```

Train on the raw targets by default. Background-subtracted (`_bgsub`) targets gave no profile gain in cross-validation.

## Notes

- **External checkouts:** the chimera builders and the HEK293T halves read tables from separate Hybridetector_pipeline
  and mreseeker checkouts. Point `HYBRIDETECTOR` and `MRESEEKER` at them; the scripts stop if a variable they need is
  unset. The eCLIP FASTQ symlinks in `data/parclip/eclip/` (not tracked) must be recreated on a new machine.
- **Not in the repo:** `checkpoints/`, predictions and logs are left out by `.gitignore`. Only the two checkpoints in `models/` are tracked.
