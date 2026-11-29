#!/bin/bash
# Split-half replicate TSVs (chr10 test + train) for compare_preds.py --ceiling: the Manakov HEK293T eCLIP IPs and
# their size-matched inputs split into two halves (A/B, one replicate of each experiment per half), input-subtracted
# halves (median_ratio and total scale), and chimera-masked halves. Same runs and steps as the 2026-11-15 run.
set -e
cd "$(dirname "$0")/../.."
P=$PWD; H=$P/data/parclip/processed/halves; C=$P/data/parclip/processed/counts; R=$P/data/reference
mkdir -p $H
b() { n=$1; shift
  (cd preprocessing && pixi run python scripts/build_tsv.py --bed $R/gencode44_canonical_3UTR.bed12 --fasta $R/GRCh38.primary_assembly.genome.fa \
     --counts $(for r in "$@"; do echo $C/$r.npz; done) --signal coverage \
     --train-out $H/$n.coverage.train.tsv --test-out $H/$n.coverage.chr10.tsv --summary $H/$n.json); }
b ecl_hek_A SRR18281063 SRR18281068 SRR18281058 SRR18280895 SRR18280897
b ecl_hek_B SRR18281064 SRR18281067 SRR18281057 SRR18280894 SRR18280896
b in_hek_A  SRR18281065 SRR18280892 SRR18280886
b in_hek_B  SRR18281066 SRR18280893 SRR18280887
for h in A B; do for sc in median_ratio total; do
  (cd preprocessing && pixi run python scripts/subtract_background.py \
     --ago-train $H/ecl_hek_$h.coverage.train.tsv --ago-test $H/ecl_hek_$h.coverage.chr10.tsv \
     --bg-train $H/in_hek_$h.coverage.train.tsv --bg-test $H/in_hek_$h.coverage.chr10.tsv \
     --train-out $H/insub_${sc}_$h.train.tsv --test-out $H/insub_${sc}_$h.chr10.tsv --summary $H/insub_${sc}_$h.json --scale $sc)
done; done
HD=${HYBRIDETECTOR:?set HYBRIDETECTOR to the Hybridetector_pipeline checkout}/data
pixi run --manifest-path deps/pixi.toml python scripts/chimera/build_chim.py --chimeras $HD/AGO2_eCLIP_Manakov2022_{train,test,leftout}_v7.tsv \
  --tsv $H/ecl_hek_A.coverage.chr10.tsv $H/ecl_hek_B.coverage.chr10.tsv --out-mask $H/chimask_A.chr10.tsv $H/chimask_B.chr10.tsv
