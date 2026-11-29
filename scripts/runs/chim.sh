#!/bin/bash
# Run record from 2026-11-15..19, recovered from the session transcript; scratchpad paths rewritten to the repo.
# Halves: scripts/eval/build_halves.sh. miRNA counts: scripts/eval/mirna_counts.py (data/parclip/processed/mirna_counts.tsv).
set -e
cd /mnt/raid1/rafail/Peaker
S=/tmp/claude-1010/-mnt-raid1-rafail-Peaker/6d17551e-7600-4a2a-b33a-9e94083c5198/scratchpad
PX="$HOME/.pixi/bin/pixi run --manifest-path deps/pixi.toml python"
T=data/parclip/processed/tsv
te() { echo $T/$1.coverage.3UTR.only_chr10.tsv; }
f() { echo $T/$1.coverage.3UTR.all_chrs_except_chr10.tsv,$T/$1.coverage.3UTR.only_chr10.tsv; }
for m in eclip_hek293t_chimask eclip_hek293t_chimdens; do
  if [ ! -f checkpoints/$m.coverage.pt ]; then
    echo "=== train $m $(date)"
    $PX src/train_two_component.py --train $T/$m.coverage.3UTR.all_chrs_except_chr10.tsv --val $(te $m) --out checkpoints/$m.coverage.pt > logs/train_$m.log 2>&1
    grep "^Best checkpoint" logs/train_$m.log
  fi
  $PX src/predict_two_component.py --checkpoint checkpoints/$m.coverage.pt --tsv $(te ago_all) --out predictions/eclip/$m.chr10.tsv > /dev/null
done
echo "=== evaluate $(date)"
$PX scripts/eval/compare_preds.py \
  --pred raw=predictions/eclip/eclip_hek293t.chr10.tsv chimask=predictions/eclip/eclip_hek293t_chimask.chr10.tsv chimdens=predictions/eclip/eclip_hek293t_chimdens.chr10.tsv \
         insub=predictions/eclip/eclip_hek293t_insub.chr10.tsv parclip_hek293=predictions/loto/hek293_only.chr10.tsv \
  --target eclip_raw=$(te eclip_hek293t) eclip_chimask=$(te eclip_hek293t_chimask) eclip_chimdens=$(te eclip_hek293t_chimdens) \
           parclip_hek293=$(te ago_hek293) parclip_all=$(te ago_all_libnorm) background=$(te background_flag_gfp) \
  --ceiling eclip_chimask=data/parclip/processed/halves/chimask_A.chr10.tsv,data/parclip/processed/halves/chimask_B.chr10.tsv eclip_raw=data/parclip/processed/halves/ecl_hek_A.coverage.chr10.tsv,data/parclip/processed/halves/ecl_hek_B.coverage.chr10.tsv
echo "=== seed enrichment $(date)"
$PX -I scripts/eval/seed_enrich.py --counts data/parclip/processed/mirna_counts.tsv --seeds hek293t=eclip:HEK293T \
  --data raw_cov=$(f eclip_hek293t) chimask_cov=$(f eclip_hek293t_chimask) chimdens=$(f eclip_hek293t_chimdens) \
  --pred raw=predictions/eclip/eclip_hek293t.chr10.tsv@raw_cov \
         chimask=predictions/eclip/eclip_hek293t_chimask.chr10.tsv@chimask_cov \
         chimdens=predictions/eclip/eclip_hek293t_chimdens.chr10.tsv@chimdens \
         chimask_on_raw=predictions/eclip/eclip_hek293t_chimask.chr10.tsv@raw_cov \
         chimdens_on_raw=predictions/eclip/eclip_hek293t_chimdens.chr10.tsv@raw_cov \
         parclip_on_chimdens=predictions/loto/hek293_only.chr10.tsv@chimdens
echo "=== done $(date)"
