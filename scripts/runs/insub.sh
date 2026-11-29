#!/bin/bash
# Run record from 2026-11-15..19, recovered from the session transcript; scratchpad paths rewritten to the repo.
# Halves: scripts/eval/build_halves.sh. miRNA counts: scripts/eval/mirna_counts.py (data/parclip/processed/mirna_counts.tsv).
set -e
cd /mnt/raid1/rafail/Peaker/preprocessing
echo "=== pipeline $(date)"
pixi run snakemake --cores 64 --rerun-triggers mtime input --resources mem_gb=300 > ../logs/snakemake_insub.log 2>&1
cd /mnt/raid1/rafail/Peaker
S=/tmp/claude-1010/-mnt-raid1-rafail-Peaker/6d17551e-7600-4a2a-b33a-9e94083c5198/scratchpad
PX="$HOME/.pixi/bin/pixi run --manifest-path deps/pixi.toml python"
T=data/parclip/processed/tsv
te() { echo $T/$1.coverage.3UTR.only_chr10.tsv; }
f() { echo $T/$1.$2.3UTR.all_chrs_except_chr10.tsv,$T/$1.$2.3UTR.only_chr10.tsv; }
grep -h '"scale' $T/eclip_hek293t_insub*.coverage.summary.json || true
cat $T/eclip_hek293t_insub.coverage.summary.json $T/eclip_hek293t_insub_total.coverage.summary.json
for m in eclip_hek293t_matched eclip_hek293t_insub eclip_hek293t_insub_total; do
  if [ ! -f checkpoints/$m.coverage.pt ]; then
    echo "=== train $m $(date)"
    $PX src/train_two_component.py --train $T/$m.coverage.3UTR.all_chrs_except_chr10.tsv --val $(te $m) --out checkpoints/$m.coverage.pt > logs/train_$m.log 2>&1
    grep "^Best checkpoint" logs/train_$m.log
  fi
  $PX src/predict_two_component.py --checkpoint checkpoints/$m.coverage.pt --tsv $(te ago_all) --out predictions/eclip/$m.chr10.tsv > /dev/null
done
echo "=== evaluate $(date)"
$PX scripts/eval/compare_preds.py \
  --pred matched=predictions/eclip/eclip_hek293t_matched.chr10.tsv insub=predictions/eclip/eclip_hek293t_insub.chr10.tsv insub_total=predictions/eclip/eclip_hek293t_insub_total.chr10.tsv \
         parclip_hek293=predictions/loto/hek293_only.chr10.tsv \
  --target eclip_raw=$(te eclip_hek293t_matched) eclip_insub=$(te eclip_hek293t_insub) eclip_insub_total=$(te eclip_hek293t_insub_total) \
           eclip_input=$(te eclip_input_hek293t) parclip_hek293=$(te ago_hek293) parclip_all=$(te ago_all_libnorm) background=$(te background_flag_gfp)
echo "=== seed enrichment $(date)"
$PX -I scripts/eval/seed_enrich.py --counts data/parclip/processed/mirna_counts.tsv --seeds hek293t=eclip:HEK293T \
  --data raw_rs=$(f eclip_hek293t_matched read_start) raw_cov=$(f eclip_hek293t_matched coverage) \
         insub_rs=$(f eclip_hek293t_insub read_start) insub_cov=$(f eclip_hek293t_insub coverage) \
         insubtot_rs=$(f eclip_hek293t_insub_total read_start) insubtot_cov=$(f eclip_hek293t_insub_total coverage) \
         input_cov=$(f eclip_input_hek293t coverage) \
  --pred matched=predictions/eclip/eclip_hek293t_matched.chr10.tsv@raw_cov \
         insub=predictions/eclip/eclip_hek293t_insub.chr10.tsv@insub_cov \
         insub_total=predictions/eclip/eclip_hek293t_insub_total.chr10.tsv@insubtot_cov \
         insub_on_raw=predictions/eclip/eclip_hek293t_insub.chr10.tsv@raw_cov
echo "=== done $(date)"
