#!/bin/bash
# Run record from 2026-11-15..19, recovered from the session transcript; scratchpad paths rewritten to the repo.
# Halves: scripts/eval/build_halves.sh. miRNA counts: scripts/eval/mirna_counts.py (data/parclip/processed/mirna_counts.tsv).
set -e
cd /mnt/raid1/rafail/Peaker
S=/tmp/claude-1010/-mnt-raid1-rafail-Peaker/6d17551e-7600-4a2a-b33a-9e94083c5198/scratchpad
PX="$HOME/.pixi/bin/pixi run --manifest-path deps/pixi.toml python"
T=data/parclip/processed/tsv
HP=/mnt/raid1/rafail/Hybridetector_pipeline/external/HybriDetector/hyb_pairs
sfx=unified_length_all_types_unique_high_confidence.tsv
te() { echo $T/$1.coverage.3UTR.only_chr10.tsv; }
f() { echo $T/$1.coverage.3UTR.all_chrs_except_chr10.tsv,$T/$1.coverage.3UTR.only_chr10.tsv; }
declare -A SRC
SRC[hspc]="$HP/HSPC_cellsB_total_rep1_IP.$sfx $HP/HSPC_cellsB_total_rep2_IP.$sfx"
SRC[kasumi1]="$HP/Kasumi1_total_IP.$sfx"
SRC[sum159pt]="$HP/SUM159PT_ctrl_rep1_IP.$sfx $HP/SUM159PT_ctrl_rep2_IP.$sfx"
SRC[saec]="/mnt/raid1/rafail/mreseeker/data/gse304955_novel_labelled_v7.tsv"
declare -A SEED=([hspc]="eclip:HSPC (cord blood)" [kasumi1]="eclip:Kasumi-1" [sum159pt]="eclip:SUM159PT" [saec]="eclip:SAEC")
for l in hspc kasumi1 sum159pt saec; do
  echo "=== build $l $(date)"
  g=eclip_$l
  $PX scripts/chimera/build_chim.py --chimeras ${SRC[$l]} \
    --tsv $T/$g.coverage.3UTR.{all_chrs_except_chr10,only_chr10}.tsv \
    --out-mask $T/${g}_chimask.coverage.3UTR.{all_chrs_except_chr10,only_chr10}.tsv \
    --out-dens $T/${g}_chimdens.coverage.3UTR.{all_chrs_except_chr10,only_chr10}.tsv \
    --summary $T/${g}_chim.summary.json | sed 's/^/  /'
done
for l in hspc kasumi1 sum159pt saec; do
  g=eclip_$l
  echo "=== evaluate $l $(date)"
  $PX scripts/eval/compare_preds.py \
    --pred own_raw=predictions/eclip/$g.all.chr10.tsv hek_raw=predictions/eclip/eclip_hek293t.chr10.tsv \
           hek_chimask=predictions/eclip/eclip_hek293t_chimask.chr10.tsv hek_chimdens=predictions/eclip/eclip_hek293t_chimdens.chr10.tsv \
           parclip_hek293=predictions/loto/hek293_only.chr10.tsv parclip_all=predictions/loto/ago_all_libnorm.chr10.tsv \
    --target raw=$(te $g) chimask=$(te ${g}_chimask) chimdens=$(te ${g}_chimdens) background=$(te background_flag_gfp)
  echo "--- seed enrichment $l"
  $PX -I scripts/eval/seed_enrich.py --counts data/parclip/processed/mirna_counts.tsv --seeds "own=${SEED[$l]}" \
    --data raw=$(f $g) chimdens=$(f ${g}_chimdens) \
    --pred own_raw=predictions/eclip/$g.all.chr10.tsv@chimdens hek_raw=predictions/eclip/eclip_hek293t.chr10.tsv@chimdens \
           hek_chimdens=predictions/eclip/eclip_hek293t_chimdens.chr10.tsv@chimdens parclip_hek293=predictions/loto/hek293_only.chr10.tsv@chimdens
done
echo "=== done $(date)"
