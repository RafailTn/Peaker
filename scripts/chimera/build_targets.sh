#!/bin/bash
# Rebuild every chimera-derived eCLIP target in data/parclip/processed/tsv. Verified 2026-11-29 to reproduce the
# existing TSVs byte for byte. Needs the Snakemake outputs eclip_<line>, eclip_hek293t_matched and
# eclip_input_hek293t (coverage and read_start). Reads HybriDetector / mreseeker tables read-only.
set -e
cd "$(dirname "$0")/../.."
D=scripts/chimera; T=data/parclip/processed/tsv; TMP=${TMPDIR:-/tmp}/peaker_chim; mkdir -p $TMP
PX="pixi run --manifest-path deps/pixi.toml python"
SP="all_chrs_except_chr10 only_chr10"
both() { for sp in $SP; do echo $T/$1.coverage.3UTR.$sp.tsv; done; }
HD=${HYBRIDETECTOR:?set HYBRIDETECTOR to the Hybridetector_pipeline checkout}
HP=$HD/external/HybriDetector/hyb_pairs; sfx=unified_length_all_types_unique_high_confidence.tsv

# 1. HEK293T mask / density: Manakov 2022 labelled chimeras (train + test + left-out), miR-1/124 (Expt8 OE) dropped
$PX $D/build_chim.py --chimeras $HD/data/AGO2_eCLIP_Manakov2022_{train,test,leftout}_v7.tsv \
  --tsv $(both eclip_hek293t) --out-mask $(both eclip_hek293t_chimask) --out-dens $(both eclip_hek293t_chimdens) \
  --summary $T/eclip_hek293t_chim.summary.json

# 2. Other lines: raw HybriDetector high-confidence tables (SAEC: mreseeker's labelled GSE304955 table)
declare -A SRC=(
  [hspc]="$HP/HSPC_cellsB_total_rep1_IP.$sfx $HP/HSPC_cellsB_total_rep2_IP.$sfx"
  [kasumi1]="$HP/Kasumi1_total_IP.$sfx"
  [sum159pt]="$HP/SUM159PT_ctrl_rep1_IP.$sfx $HP/SUM159PT_ctrl_rep2_IP.$sfx"
  [saec]="${MRESEEKER:?set MRESEEKER to the mreseeker checkout}/data/gse304955_novel_labelled_v7.tsv")
for l in hspc kasumi1 sum159pt saec; do g=eclip_$l
  $PX $D/build_chim.py --chimeras ${SRC[$l]} --tsv $(both $g) --out-mask $(both ${g}_chimask) --out-dens $(both ${g}_chimdens) \
    --summary $T/${g}_chim.summary.json
done

# 3. Equal-weight pool of the five per-line densities
L="hek293t hspc kasumi1 sum159pt saec"
python3 $D/pool_lines.py --names $L \
  --train $(for l in $L; do echo $T/eclip_${l}_chimdens.coverage.3UTR.all_chrs_except_chr10.tsv; done) \
  --test  $(for l in $L; do echo $T/eclip_${l}_chimdens.coverage.3UTR.only_chr10.tsv; done) \
  --out-train $T/eclip_pool_chimdens.coverage.3UTR.all_chrs_except_chr10.tsv --out-test $T/eclip_pool_chimdens.coverage.3UTR.only_chr10.tsv \
  --summary $T/eclip_pool_chimdens.summary.json

# 4. HEK293T ligation points (10 Manakov Expt1/4/9 ChimeCLIP libraries) -> chimlig (points) and chimpeak
S="Expt1_293T_NoGelChimeCLIP_rep1 Expt1_293T_NoGelChimeCLIP_rep2 Expt1_293T_WithGelChimeCLIP_rep1 Expt1_293T_WithGelChimeCLIP_rep2
   Expt4_293T_NoGelChimeCLIP_rep1 Expt4_293T_WithGelChimeCLIP_rep1 Expt9_293T_NoGelChimeCLIP_rep1 Expt9_293T_NoGelChimeCLIP_rep2
   Expt9_293T_WithGelChimeCLIP_rep1 Expt9_293T_WithGelChimeCLIP_rep2"
A=$TMP/hek_lig_anchors.tsv
( cd $HD/external/HybriDetector && MRESEEKER=${MRESEEKER:?set MRESEEKER to the mreseeker checkout} python3 "$OLDPWD/$D/lig_anchors.py" --out $A --samples $S )
$PX $D/build_lig_peak.py --anchors $A \
  --ip $(for sp in $SP; do echo $T/eclip_hek293t_matched.read_start.3UTR.$sp.tsv; done) \
  --input $(for sp in $SP; do echo $T/eclip_input_hek293t.read_start.3UTR.$sp.tsv; done) \
  --out-lig $(both eclip_hek293t_chimlig) --out-peak $(both eclip_hek293t_chimpeak) \
  --summary $T/eclip_hek293t_chimlig_peak.summary.json

# 5. Ligation points spread over a box: centred +-25 / +-12 nt, and one-sided [lig, lig+50] (3' of the junction)
for sp in $SP; do i=$T/eclip_hek293t_chimlig.coverage.3UTR.$sp.tsv
  python3 $D/smooth_lig.py $i $T/eclip_hek293t_chimlig25.coverage.3UTR.$sp.tsv 25
  python3 $D/smooth_lig.py $i $T/eclip_hek293t_chimlig12.coverage.3UTR.$sp.tsv 12
  python3 $D/shift_lig.py  $i $T/eclip_hek293t_chimligfwd.coverage.3UTR.$sp.tsv 0 50
done
