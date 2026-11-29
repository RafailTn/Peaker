# AGO PAR-CLIP data used by microCLIP (Paraskevopoulou et al., Nat Commun 2018)

Source of the accession list: Supplementary Table 1 of the paper
(`../microCLIP_supplementary/41467_2018_6046_MOESM1_ESM.pdf`). The background
libraries are cited as ref. 32 (Friedersdorf & Keene 2014, GEO GSE50989).

- `manifest.tsv`: one row per SRA run, with study, cell line, protein, read count, ENA MD5 and URL.
- `raw/`: AGO PAR-CLIP FASTQs (32 runs from 28 GEO/SRA samples in 11 cell lines, about 20 GB).
- `background/`: FLAG-GFP non-RBP background PAR-CLIP, ~20/35/45 kDa bands
  (GSM1234280-2, about 29 GB). The paper used these to call negative sites.
- `aria2_input.txt`: re-download or resume with
  `aria2c -i aria2_input.txt -j 4 -x 4 -c --check-integrity=true`.
  It checks each file against its ENA MD5.

Notes
- Study SRA110557 (Farazi et al.) also contains ELAVL/HuB-D runs. Only the MCF7 AGO2 run, SRR1045082, is kept.
- GSE21578 (Hafner et al.) includes AGO1/3/4 as well as AGO2. All four are listed in the paper's Table 1.
- Reads are raw single-end FASTQ with adapters still on (32-50 nt). The paper's preprocessing:
  Cutadapt, then GSNAP alignment to GRCh37/hg19 (Ensembl v75 annotation). T-to-C
  sites are defined as positions where at least 20% of reads carry the conversion.
- Not downloaded: the miRNA-perturbation microarray and RNA-seq sets, the sRNA-seq and RNA-seq expression sets
  (Supp. Tables 4-11), and the PARS data. They are used for miRNA-target labels, not for the per-base AGO signal.
