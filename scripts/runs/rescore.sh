#!/bin/bash
# Run record from 2026-11-15..19, recovered from the session transcript; scratchpad paths rewritten to the repo.
# Halves: scripts/eval/build_halves.sh. miRNA counts: scripts/eval/mirna_counts.py (data/parclip/processed/mirna_counts.tsv).
# Step 1 of the normalisation fix: rescore existing models with UTR filters in READ units.
set -e
cd /mnt/raid1/rafail/Peaker
S=/tmp/claude-1010/-mnt-raid1-rafail-Peaker/6d17551e-7600-4a2a-b33a-9e94083c5198/scratchpad
PX="$HOME/.pixi/bin/pixi run --manifest-path deps/pixi.toml python"
T=data/parclip/processed/tsv; E=predictions/eclip
te() { echo $T/$1.${2:-coverage}.3UTR.only_chr10.tsv; }
f() { echo $T/$1.${2:-coverage}.3UTR.all_chrs_except_chr10.tsv,$T/$1.${2:-coverage}.3UTR.only_chr10.tsv; }
PH="raw=$E/eclip_hek293t.chr10.tsv insub=$E/eclip_hek293t_insub.chr10.tsv chimpeak=$E/eclip_hek293t_chimpeak.chr10.tsv chimask=$E/eclip_hek293t_chimask.chr10.tsv chimlig=$E/eclip_hek293t_chimlig.chr10.tsv lig25=$E/eclip_hek293t_chimlig25.chr10.tsv chimdens=$E/eclip_hek293t_chimdens.chr10.tsv ligfwd=$E/eclip_hek293t_chimligfwd.chr10.tsv parclip_hek293=predictions/loto/hek293_only.chr10.tsv"
RH="parclip_cov=$(te ago_hek293 read_start) background=$(te background_flag_gfp read_start) chimdens=50 ligfwd=51 chimlig=1 chimpeak=1"
for MT in 10 50; do
  echo "=== A HEK293T, min reads $MT $(date)"
  $PX scripts/eval/compare_preds.py --min-total $MT --pred $PH \
    --target parclip_cov=$(te ago_hek293) background=$(te background_flag_gfp) chimdens=$(te eclip_hek293t_chimdens) ligfwd=$(te eclip_hek293t_chimligfwd) chimlig=$(te eclip_hek293t_chimlig) chimpeak=$(te eclip_hek293t_chimpeak) \
    --reads $RH
done
L="hek293t hspc kasumi1 sum159pt saec"
P="pool=$E/eclip_pool_chimdens.chr10.tsv"; for l in $L; do P="$P $l=$E/eclip_${l}_chimdens.chr10.tsv"; done
P="$P raw_pool=$E/eclip_all_libnorm.all.chr10.tsv parclip_hek293=predictions/loto/hek293_only.chr10.tsv parclip_all=predictions/loto/ago_all_libnorm.chr10.tsv"
TG=""; RD=""; for l in $L; do TG="$TG $l=$(te eclip_${l}_chimdens)"; RD="$RD $l=50"; done
for MT in 10 50; do
  echo "=== B lines, min reads $MT $(date)"
  $PX scripts/eval/compare_preds.py --min-total $MT --pred $P --target $TG parclip_hek293=$(te ago_hek293) parclip_all=$(te ago_all_libnorm) background=$(te background_flag_gfp) \
    --reads $RD parclip_hek293=$(te ago_hek293 read_start) parclip_all=$(te ago_all_libnorm read_start) background=$(te background_flag_gfp read_start)
done
echo "=== C seed HEK293T, min reads 10, predictions on chimdens UTRs $(date)"
$PX -I scripts/eval/seed_enrich.py --counts data/parclip/processed/mirna_counts.tsv --seeds hek293t=eclip:HEK293T --min-total 10 \
  --data rs=$(f eclip_hek293t_matched read_start) insub=$(f eclip_hek293t_insub read_start) chimpeak=$(f eclip_hek293t_chimpeak) chimask=$(f eclip_hek293t_chimask) \
         chimlig=$(f eclip_hek293t_chimlig) lig25=$(f eclip_hek293t_chimlig25) chimdens=$(f eclip_hek293t_chimdens) ligfwd=$(f eclip_hek293t_chimligfwd) parclip_tc=$(f ago_hek293 tc) \
  --scale chimask=66 lig25=51 chimdens=50 ligfwd=51 \
  --pred $(for kv in $PH; do echo "${kv}@chimdens"; done) | grep -v "^#"
declare -A SEED=([hek293t]="eclip:HEK293T" [hspc]="eclip:HSPC (cord blood)" [kasumi1]="eclip:Kasumi-1" [sum159pt]="eclip:SUM159PT" [saec]="eclip:SAEC")
for l in $L; do
  echo "=== C seed $l, min reads 10 $(date)"
  raw=eclip_$l; [ $l = hek293t ] && raw=eclip_hek293t_matched
  $PX -I scripts/eval/seed_enrich.py --counts data/parclip/processed/mirna_counts.tsv --seeds "own=${SEED[$l]}" --min-total 10 --scale chimdens=50 \
    --data raw=$(f $raw read_start) chimdens=$(f eclip_${l}_chimdens) \
    --pred own=$E/eclip_${l}_chimdens.chr10.tsv@chimdens pool=$E/eclip_pool_chimdens.chr10.tsv@chimdens \
           hek=$E/eclip_hek293t_chimdens.chr10.tsv@chimdens raw_pool=$E/eclip_all_libnorm.all.chr10.tsv@chimdens \
           parclip_hek293=predictions/loto/hek293_only.chr10.tsv@chimdens | grep -v "^#"
done
echo "=== done $(date)"
