#!/bin/bash
# Run record from 2026-11-15..19, recovered from the session transcript; scratchpad paths rewritten to the repo.
# Halves: scripts/eval/build_halves.sh. miRNA counts: scripts/eval/mirna_counts.py (data/parclip/processed/mirna_counts.tsv).
set -e
cd /mnt/raid1/rafail/Peaker
S=/tmp/claude-1010/-mnt-raid1-rafail-Peaker/6d17551e-7600-4a2a-b33a-9e94083c5198/scratchpad
PX="$HOME/.pixi/bin/pixi run --manifest-path deps/pixi.toml python"
T=data/parclip/processed/tsv
te() { echo $T/$1.${2:-coverage}.3UTR.only_chr10.tsv; }
f() { echo $T/$1.${2:-coverage}.3UTR.all_chrs_except_chr10.tsv,$T/$1.${2:-coverage}.3UTR.only_chr10.tsv; }
for H in 25 12; do
  for sp in all_chrs_except_chr10 only_chr10; do
    o=$T/eclip_hek293t_chimlig$H.coverage.3UTR.$sp.tsv
    [ -f $o ] || python3 scripts/chimera/smooth_lig.py $T/eclip_hek293t_chimlig.coverage.3UTR.$sp.tsv $o $H
  done
done
for m in eclip_hek293t_chimlig25 eclip_hek293t_chimlig12; do
  if [ ! -f checkpoints/$m.coverage.pt ]; then
    echo "=== train $m $(date)"
    $PX src/train_two_component.py --train $T/$m.coverage.3UTR.all_chrs_except_chr10.tsv --val $(te $m) --out checkpoints/$m.coverage.pt > logs/train_$m.log 2>&1
    grep "^Best checkpoint" logs/train_$m.log
  fi
  $PX src/predict_two_component.py --checkpoint checkpoints/$m.coverage.pt --tsv $(te ago_all) --out predictions/eclip/$m.chr10.tsv > /dev/null
done
P="raw=predictions/eclip/eclip_hek293t.chr10.tsv chimdens=predictions/eclip/eclip_hek293t_chimdens.chr10.tsv chimlig=predictions/eclip/eclip_hek293t_chimlig.chr10.tsv lig12=predictions/eclip/eclip_hek293t_chimlig12.chr10.tsv lig25=predictions/eclip/eclip_hek293t_chimlig25.chr10.tsv parclip_hek293=predictions/loto/hek293_only.chr10.tsv"
echo "=== evaluate HEK targets $(date)"
$PX scripts/eval/compare_preds.py --pred $P \
  --target chimdens=$(te eclip_hek293t_chimdens) chimlig=$(te eclip_hek293t_chimlig) lig25=$(te eclip_hek293t_chimlig25) \
           parclip_cov=$(te ago_hek293) parclip_tc=$(te ago_hek293 tc) background=$(te background_flag_gfp)
echo "=== evaluate other lines' chimera targets $(date)"
$PX scripts/eval/compare_preds.py --pred $P \
  --target hspc=$(te eclip_hspc_chimdens) kasumi1=$(te eclip_kasumi1_chimdens) sum159pt=$(te eclip_sum159pt_chimdens) saec=$(te eclip_saec_chimdens)
echo "=== seed enrichment $(date)"
$PX -I scripts/eval/seed_enrich.py --counts data/parclip/processed/mirna_counts.tsv --seeds hek293t=eclip:HEK293T \
  --data lig25=$(f eclip_hek293t_chimlig25) lig12=$(f eclip_hek293t_chimlig12) chimdens=$(f eclip_hek293t_chimdens) \
  --pred lig25=predictions/eclip/eclip_hek293t_chimlig25.chr10.tsv@chimdens lig12=predictions/eclip/eclip_hek293t_chimlig12.chr10.tsv@chimdens \
         chimdens=predictions/eclip/eclip_hek293t_chimdens.chr10.tsv@chimdens parclip_hek293=predictions/loto/hek293_only.chr10.tsv@chimdens
echo "=== done $(date)"
