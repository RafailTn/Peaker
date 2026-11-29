#!/bin/bash
# Run record from 2026-11-15..19, recovered from the session transcript; scratchpad paths rewritten to the repo.
# Halves: scripts/eval/build_halves.sh. miRNA counts: scripts/eval/mirna_counts.py (data/parclip/processed/mirna_counts.tsv).
set -e
cd /mnt/raid1/rafail/Peaker
S=/tmp/claude-1010/-mnt-raid1-rafail-Peaker/6d17551e-7600-4a2a-b33a-9e94083c5198/scratchpad
PX="$HOME/.pixi/bin/pixi run --manifest-path deps/pixi.toml python"
T=data/parclip/processed/tsv
te() { echo $T/$1.${2:-coverage}.3UTR.only_chr10.tsv; }
f() { echo $T/$1.coverage.3UTR.all_chrs_except_chr10.tsv,$T/$1.coverage.3UTR.only_chr10.tsv; }
train() {
  for l in "$@"; do m=eclip_${l}_chimdens
    if [ ! -f checkpoints/$m.coverage.pt ]; then
      echo "=== train $m $(date)"
      $PX src/train_two_component.py --train $T/$m.coverage.3UTR.all_chrs_except_chr10.tsv --val $(te $m) --out checkpoints/$m.coverage.pt > logs/train_$m.log 2>&1
      echo "$m: $(grep '^Best checkpoint' logs/train_$m.log)"
    fi
    $PX src/predict_two_component.py --checkpoint checkpoints/$m.coverage.pt --tsv $(te ago_all) --out predictions/eclip/$m.chr10.tsv > /dev/null
  done
}
train hspc kasumi1 pool &
train sum159pt saec &
wait
L="hek293t hspc kasumi1 sum159pt saec"
P="pool=predictions/eclip/eclip_pool_chimdens.chr10.tsv"; for l in $L; do P="$P $l=predictions/eclip/eclip_${l}_chimdens.chr10.tsv"; done
P="$P raw_pool=predictions/eclip/eclip_all_libnorm.all.chr10.tsv parclip_hek293=predictions/loto/hek293_only.chr10.tsv parclip_all=predictions/loto/ago_all_libnorm.chr10.tsv"
TG="pool=$(te eclip_pool_chimdens)"; for l in $L; do TG="$TG $l=$(te eclip_${l}_chimdens)"; done
echo "=== evaluate chimera targets $(date)"
$PX scripts/eval/compare_preds.py --pred $P --target $TG parclip_hek293=$(te ago_hek293) parclip_all=$(te ago_all_libnorm) background=$(te background_flag_gfp)
declare -A SEED=([hek293t]="eclip:HEK293T" [hspc]="eclip:HSPC (cord blood)" [kasumi1]="eclip:Kasumi-1" [sum159pt]="eclip:SUM159PT" [saec]="eclip:SAEC")
for l in $L; do
  echo "=== seed enrichment $l $(date)"
  $PX -I scripts/eval/seed_enrich.py --counts data/parclip/processed/mirna_counts.tsv --seeds "own=${SEED[$l]}" --data chimdens=$(f eclip_${l}_chimdens) \
    --pred own=predictions/eclip/eclip_${l}_chimdens.chr10.tsv@chimdens pool=predictions/eclip/eclip_pool_chimdens.chr10.tsv@chimdens \
           hek=predictions/eclip/eclip_hek293t_chimdens.chr10.tsv@chimdens raw_pool=predictions/eclip/eclip_all_libnorm.all.chr10.tsv@chimdens \
           parclip_hek293=predictions/loto/hek293_only.chr10.tsv@chimdens | grep -v "^#"
done
echo "=== done $(date)"
