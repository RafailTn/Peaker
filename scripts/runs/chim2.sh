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
for m in eclip_hek293t_chimlig eclip_hek293t_chimpeak; do
  if [ ! -f checkpoints/$m.coverage.pt ]; then
    echo "=== train $m $(date)"
    $PX src/train_two_component.py --train $T/$m.coverage.3UTR.all_chrs_except_chr10.tsv --val $(te $m) --out checkpoints/$m.coverage.pt > logs/train_$m.log 2>&1
    grep "^Best checkpoint" logs/train_$m.log
  fi
  $PX src/predict_two_component.py --checkpoint checkpoints/$m.coverage.pt --tsv $(te ago_all) --out predictions/eclip/$m.chr10.tsv > /dev/null
done
P="raw=predictions/eclip/eclip_hek293t.chr10.tsv chimdens=predictions/eclip/eclip_hek293t_chimdens.chr10.tsv chimlig=predictions/eclip/eclip_hek293t_chimlig.chr10.tsv chimpeak=predictions/eclip/eclip_hek293t_chimpeak.chr10.tsv parclip_hek293=predictions/loto/hek293_only.chr10.tsv"
for mt in 50 20; do
echo "=== evaluate HEK targets, min-total $mt $(date)"
$PX scripts/eval/compare_preds.py --min-total $mt --pred $P \
  --target eclip_cov=$(te eclip_hek293t) eclip_rs=$(te eclip_hek293t_matched read_start) chimdens=$(te eclip_hek293t_chimdens) \
           chimlig=$(te eclip_hek293t_chimlig) chimpeak=$(te eclip_hek293t_chimpeak) \
           parclip_cov=$(te ago_hek293) parclip_tc=$(te ago_hek293 tc) background=$(te background_flag_gfp)
done
echo "=== evaluate other lines' chimera targets $(date)"
$PX scripts/eval/compare_preds.py --pred $P \
  --target hspc=$(te eclip_hspc_chimdens) kasumi1=$(te eclip_kasumi1_chimdens) sum159pt=$(te eclip_sum159pt_chimdens) saec=$(te eclip_saec_chimdens)
echo "=== seed enrichment $(date)"
$PX -I scripts/eval/seed_enrich.py --counts data/parclip/processed/mirna_counts.tsv --seeds hek293t=eclip:HEK293T \
  --data rs=$(f eclip_hek293t_matched read_start) chimlig=$(f eclip_hek293t_chimlig) chimpeak=$(f eclip_hek293t_chimpeak) chimdens=$(f eclip_hek293t_chimdens) \
  --pred chimlig=predictions/eclip/eclip_hek293t_chimlig.chr10.tsv@chimpeak chimpeak=predictions/eclip/eclip_hek293t_chimpeak.chr10.tsv@chimpeak \
         chimdens=predictions/eclip/eclip_hek293t_chimdens.chr10.tsv@chimpeak raw=predictions/eclip/eclip_hek293t.chr10.tsv@chimpeak \
         parclip_hek293=predictions/loto/hek293_only.chr10.tsv@chimpeak
echo "=== done $(date)"
