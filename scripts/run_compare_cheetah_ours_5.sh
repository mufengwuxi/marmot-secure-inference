#!/usr/bin/env bash
set -uo pipefail

cd /root/OpenCheetah-main

OUT=/root/compare_cheetah_ours_5
MODEL=pretrained/resnet50_model_scale12.inp
TBL=/root/relu_bw_all38.tbl
CACHE=/tmp/r50split_v3
BIN=./build-cmpot/bin/resnet50-cheetah

mkdir -p "$OUT"
RESULT=$OUT/results_online.csv
SUMMARY=$OUT/summary_online.csv
OFFLINE=$OUT/offline_summary.csv

echo "method,input,total_s,total_MiB,relu_MiB,maxpool_MiB,matmul_MiB,fc_online_client_MiB,fc_online_server_MiB,label,baseline_label,match" > "$RESULT"

declare -a INPUTS=(
  "val_1:/root/imagenet_robust/inps/ILSVRC2012_val_00000001.inp"
  "val_2:/root/imagenet_robust/inps/ILSVRC2012_val_00000002.inp"
  "val_3:/root/imagenet_robust/inps/ILSVRC2012_val_00000003.inp"
  "val_4:/root/imagenet_robust/inps/ILSVRC2012_val_00000004.inp"
  "val_5:/root/imagenet_robust/inps/ILSVRC2012_val_00000005.inp"
)

run_one() {
  local method="$1"
  local inp_tag="$2"
  local inp_path="$3"
  local baseline_label="$4"
  local idx="$5"
  local port="$6"
  local slog="$OUT/${method}_${inp_tag}_server.log"
  local clog="$OUT/${method}_${inp_tag}_client.log"

  pkill -9 -x resnet50-cheetah 2>/dev/null || true
  sleep 3

  local extra=""
  if [[ "$method" == "cheetah" ]]; then
    unset OPENCHEETAH_RELU_BW_TABLE
    unset OPENCHEETAH_MAXPOOL_BW
    unset OPENCHEETAH_RELU_SHARE_DUMP_DIR
    extra=""
  else
    export OPENCHEETAH_RELU_BW_TABLE="$TBL"
    unset OPENCHEETAH_MAXPOOL_BW
    unset OPENCHEETAH_RELU_SHARE_DUMP_DIR
    extra="beaver=1 beaver_bn=1 beaver_conv=1 online_only=1 beaver_cache=$CACHE"
  fi

  (cat "$MODEL" | "$BIN" r=1 k=12 ell=41 nt=4 p="$port" $extra > "$slog" 2>&1) &
  local spid=$!
  sleep 3
  (cat "$inp_path" | "$BIN" r=2 k=12 ell=41 nt=4 ip=127.0.0.1 p="$port" $extra > "$clog" 2>&1) &
  local cpid=$!

  for _ in $(seq 1 600); do
    sleep 1
    kill -0 "$spid" 2>/dev/null || break
  done
  if kill -0 "$spid" 2>/dev/null; then
    echo "TIMEOUT ${method} ${inp_tag}"
    kill -9 "$spid" "$cpid" 2>/dev/null || true
    sleep 2
  fi
  wait "$spid" 2>/dev/null
  wait "$cpid" 2>/dev/null

  local total_s total_MiB relu_MiB mp_MiB matmul_MiB fc_client fc_server label match
  total_s=$(grep "Total time taken" "$clog" | tail -1 | awk '{printf "%.2f", $5/1000}')
  total_MiB=$(grep "^Total data sent" "$clog" | tail -1 | awk '{print $5}')
  relu_MiB=$(grep "^Relu data sent " "$clog" | tail -1 | awk '{print $5}')
  mp_MiB=$(grep "^Maxpool data sent " "$clog" | tail -1 | awk '{print $5}')
  matmul_MiB=$(grep "^MatMul data sent " "$clog" | tail -1 | awk '{print $5}')
  fc_client=$(grep "^FC Online data sent" "$clog" | tail -1 | awk '{print $6}')
  fc_server=$(grep "^FC Online data sent" "$slog" | tail -1 | awk '{print $6}')
  label=$(grep "predicted label" "$clog" | awk -F= '{print $2}' | head -1 | tr -d ' \r\n')

  [[ -n "$total_s" ]] || total_s="NA"
  [[ -n "$total_MiB" ]] || total_MiB="NA"
  [[ -n "$relu_MiB" ]] || relu_MiB="NA"
  [[ -n "$mp_MiB" ]] || mp_MiB="NA"
  [[ -n "$matmul_MiB" ]] || matmul_MiB="NA"
  [[ -n "$fc_client" ]] || fc_client="0"
  [[ -n "$fc_server" ]] || fc_server="0"
  [[ -n "$label" ]] || label="NA"

  if [[ "$baseline_label" == "NA" ]]; then
    match="BASELINE"
  elif [[ "$label" == "$baseline_label" ]]; then
    match="MATCH"
  else
    match="FLIP"
  fi

  echo "${method},${inp_tag},${total_s},${total_MiB},${relu_MiB},${mp_MiB},${matmul_MiB},${fc_client},${fc_server},${label},${baseline_label},${match}" >> "$RESULT"
  echo "OK ${method} ${inp_tag}: label=${label} baseline=${baseline_label} ${match} total=${total_s}s comm=${total_MiB}MiB matmul=${matmul_MiB}MiB fc_client=${fc_client}MiB fc_server=${fc_server}MiB"
}

declare -A BASELINE_LABELS
idx=0
for entry in "${INPUTS[@]}"; do
  inp_tag="${entry%%:*}"
  inp_path="${entry#*:}"
  port=$((32600 + 20 * idx))
  run_one "cheetah" "$inp_tag" "$inp_path" "NA" "$idx" "$port"
  BASELINE_LABELS[$inp_tag]=$(awk -F, -v m=cheetah -v i="$inp_tag" '$1==m && $2==i {print $10}' "$RESULT" | tail -1)
  idx=$((idx + 1))
done

idx=0
for entry in "${INPUTS[@]}"; do
  inp_tag="${entry%%:*}"
  inp_path="${entry#*:}"
  port=$((32800 + 20 * idx))
  run_one "ours" "$inp_tag" "$inp_path" "${BASELINE_LABELS[$inp_tag]}" "$idx" "$port"
  idx=$((idx + 1))
done

python3 - "$RESULT" "$SUMMARY" <<'PY'
import csv, math, sys
src, dst = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(src, newline="")))
metrics = ["total_s", "total_MiB", "relu_MiB", "maxpool_MiB", "matmul_MiB", "fc_online_client_MiB", "fc_online_server_MiB"]
with open(dst, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "n", "match", *[f"avg_{m}" for m in metrics], *[f"std_{m}" for m in metrics]])
    for method in ["cheetah", "ours"]:
        rs = [r for r in rows if r["method"] == method]
        match = "BASELINE" if method == "cheetah" else f"{sum(r['match']=='MATCH' for r in rs)}/{len(rs)}"
        avgs, stds = [], []
        for m in metrics:
            xs = [float(r[m]) for r in rs if r[m] not in ("", "NA")]
            avg = sum(xs) / len(xs) if xs else float("nan")
            var = sum((x - avg) ** 2 for x in xs) / len(xs) if xs else float("nan")
            avgs.append(f"{avg:.3f}")
            stds.append(f"{math.sqrt(var):.3f}")
        w.writerow([method, len(rs), match, *avgs, *stds])
PY

party1_size=$(stat -c%s "${CACHE}.party1.bin" 2>/dev/null || echo 0)
party2_size=$(stat -c%s "${CACHE}.party2.bin" 2>/dev/null || echo 0)
offline_client_log=/tmp/r50_offline_v3_client.log
offline_server_log=/tmp/r50_offline_v3_server.log
offline_fc_client=$(grep "^FC Offline data sent" "$offline_client_log" 2>/dev/null | tail -1 | awk '{print $6}')
offline_bn_client=$(grep "^BN Offline data sent" "$offline_client_log" 2>/dev/null | tail -1 | awk '{print $6}')
offline_conv_client=$(grep "^Conv Offline data sent" "$offline_client_log" 2>/dev/null | tail -1 | awk '{print $6}')
offline_fc_server=$(grep "^FC Offline data sent" "$offline_server_log" 2>/dev/null | tail -1 | awk '{print $6}')
offline_bn_server=$(grep "^BN Offline data sent" "$offline_server_log" 2>/dev/null | tail -1 | awk '{print $6}')
offline_conv_server=$(grep "^Conv Offline data sent" "$offline_server_log" 2>/dev/null | tail -1 | awk '{print $6}')

echo "method,cache,party1_cache_bytes,party2_cache_bytes,client_fc_offline_MiB,client_bn_offline_MiB,client_conv_offline_MiB,server_fc_offline_MiB,server_bn_offline_MiB,server_conv_offline_MiB,covers" > "$OFFLINE"
echo "ours,$CACHE,$party1_size,$party2_size,${offline_fc_client:-NA},${offline_bn_client:-NA},${offline_conv_client:-NA},${offline_fc_server:-NA},${offline_bn_server:-NA},${offline_conv_server:-NA},Conv+BN+FC" >> "$OFFLINE"

echo
echo "=== online results ==="
cat "$RESULT"
echo
echo "=== online summary ==="
cat "$SUMMARY"
echo
echo "=== offline summary ==="
cat "$OFFLINE"
echo COMPARE_DONE
