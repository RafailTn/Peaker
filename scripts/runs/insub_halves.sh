# Run record from 2026-11-15..19, recovered from the session transcript; scratchpad paths rewritten to the repo.
# Template as written (escaped for an unquoted heredoc), not runnable as is: use scripts/eval/build_halves.sh instead.
set -e
cd /mnt/raid1/rafail/Peaker/preprocessing
b(){ n=\$1; shift; pixi run python scripts/build_tsv.py --bed $R/gencode44_canonical_3UTR.bed12 --fasta $R/GRCh38.primary_assembly.genome.fa --counts \$(for r in "\$@"; do echo $C/\$r.npz; done) --signal coverage --train-out $H/\$n.coverage.train.tsv --test-out $H/\$n.coverage.chr10.tsv --summary $H/\$n.json; }
b ecl_hek_A SRR18281063 SRR18281068 SRR18281058 SRR18280895 SRR18280897
b ecl_hek_B SRR18281064 SRR18281067 SRR18281057 SRR18280894 SRR18280896
b in_hek_A SRR18281065 SRR18280892 SRR18280886
b in_hek_B SRR18281066 SRR18280893 SRR18280887
for h in A B; do for sc in median_ratio total; do
 pixi run python scripts/subtract_background.py --ago-train $H/ecl_hek_\$h.coverage.train.tsv --ago-test $H/ecl_hek_\$h.coverage.chr10.tsv --bg-train $H/in_hek_\$h.coverage.train.tsv --bg-test $H/in_hek_\$h.coverage.chr10.tsv --train-out $H/insub_\${sc}_\$h.train.tsv --test-out $H/insub_\${sc}_\$h.chr10.tsv --summary $H/insub_\${sc}_\$h.json --scale \$sc
done; done
cd ..
$HOME/.pixi/bin/pixi run --manifest-path deps/pixi.toml python scripts/eval/compare_preds.py --pred insub=predictions/eclip/eclip_hek293t_insub.chr10.tsv insub_total=predictions/eclip/eclip_hek293t_insub_total.chr10.tsv matched=predictions/eclip/eclip_hek293t_matched.chr10.tsv \
 --target insA=$H/insub_median_ratio_A.chr10.tsv totA=$H/insub_total_A.chr10.tsv rawA=$H/ecl_hek_A.coverage.chr10.tsv \
 --ceiling insA=$H/insub_median_ratio_A.chr10.tsv,$H/insub_median_ratio_B.chr10.tsv totA=$H/insub_total_A.chr10.tsv,$H/insub_total_B.chr10.tsv rawA=$H/ecl_hek_A.coverage.chr10.tsv,$H/ecl_hek_B.coverage.chr10.tsv
