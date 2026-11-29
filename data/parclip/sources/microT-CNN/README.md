# Source tables: microT-CNN AGO-CLIP compendium

These are copies (2026-11-13) of tables from the microT-CNN negatives replication project
`/mnt/raid1/rafail/microT-CNN-negatives` (do not edit that folder). They record where every additional AGO PAR-CLIP run in
`../../manifest.tsv` (rows with `source` = `microT-CNN` / `microT-CNN-extra`) comes from.

| file | origin |
|---|---|
| `ago_clip_libs.tsv` | Supp. Table 8 of Zacharopoulou et al., *Brief. Bioinform.* 2025 (bbae678, microT-CNN): 138 AGO HITS-/PAR-CLIP samples (accession, authors, method, cell line, tissue, sample) |
| `ago_clip_libs_extra.tsv` | 115 more public AGO-CLIP libraries, curated by hand in that project (labelled `extra`) |
| `ena_runs.tsv` | ENA run accessions, read counts, FASTQ URLs, sizes and MD5s for both tables (`label` = `series\|cell\|tissue\|method[\|extra]`) |
| `adapters_detected.tsv` | 3' adapters that project detected per run (a cross-check for `processed/trim/*.adapter.json`) |
| `ago_clip_sample_titles.tsv` | GEO/ENA sample titles and characteristics (IP'd protein, treatment, library kit, adapters) |
| `tissue_map.tsv` | cell line → tissue (Supp. Table 1 of bbae678) |

Only the PAR-CLIP runs were added (70 runs, 85 GB). 30 of the compendium's PAR-CLIP runs were already in the microCLIP set.
HITS-CLIP, iCLIP, CLEAR-CLIP, qCLASH and chimeric eCLIP were not added.

| series | authors | cells | runs | notes |
|---|---|---|---|---|
| ERP002007 | Krell J | HCT116 (p53 WT/KO, doxorubicin/vehicle) | 36 | three runs have only ~1M reads |
| SRP075075 | Hamilton MP | LNCaP, 22Rv1, DU145, LAPC4 | 9 | prostate cancer |
| GSE98670 | Benway CJ | HK-2 (AGO2; vehicle / cyclosporin A) | 4 | 190-260M reads each |
| GSE129076 | Muys BR | A2780 (empty vector / miR-450a) | 4 | SRR8816255 is pre-trimmed |
| GSE43909 | Erhard F | DG75-eGFP | 2 | same study as the microCLIP BCBL-1 runs |
| GSE293517 | — | U87 FLAG-AGO1/2/3 | 6 | AGO1/AGO3 rep1 are pre-trimmed |
| GSE205609 | — | primary trophoblast (mock) | 6 | |
| GSE155538 | — | HaCaT | 3 | random 4N bases: trimming overridden in `preprocessing/config.yaml` (`run_overrides`) |
