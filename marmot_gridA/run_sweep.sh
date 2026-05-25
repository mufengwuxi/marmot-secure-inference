#!/usr/bin/env bash
# Run a list of (cell_tag, tbl_path) configs across a list of images.
# Inputs are taken from /root/marmot_gridA/sweep_plan.csv with header:
#    cell_tag,tbl_path,img_tag,img_path,baseline_label,port
# Appends per-cell results into /root/marmot_gridA/sweep_results.csv
set -uo pipefail
PLAN=${1:-/root/marmot_gridA/sweep_plan.csv}
RESULT=/root/marmot_gridA/sweep_results.csv
LOCK=/root/marmot_gridA/sweep.running

# Header (only if file doesn't exist)
if [ ! -s "$RESULT" ]; then
  echo 'cell_tag,img_tag,label,baseline,total_s,total_MiB,relu_MiB,mp_MiB,tbl_path,verdict' > "$RESULT"
fi

touch "$LOCK"
trap 'rm -f "$LOCK"' EXIT

# Skip header line of plan
tail -n +2 "$PLAN" | while IFS=, read -r cell tbl img_tag img_path base port; do
  [ -z "$cell" ] && continue
  tag="${cell}__${img_tag}"
  echo "[$(date +%H:%M:%S)] running $tag tbl=$tbl port=$port"
  # Run one cell
  out=$(/root/marmot_gridA/run_one.sh "$tag" "$img_path" "$port" "$tbl" '' 2>&1 | tail -1)
  # Expected last line format: tag,label,total_s,total_MiB,relu_MiB,mp_MiB,tbl
  IFS=, read -r _t lbl tot tm rm mp _tb <<<"$out"
  if [ "$lbl" = "$base" ]; then v=MATCH; else v=FLIP; fi
  echo "$cell,$img_tag,$lbl,$base,$tot,$tm,$rm,$mp,$tbl,$v" >> "$RESULT"
  echo "  -> label=$lbl base=$base $v total=${tot}s comm=${tm}MiB"
done
