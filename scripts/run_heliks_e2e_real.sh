#!/usr/bin/env bash
set -euo pipefail

OUT=${OUT:-/root/full_rerun_breakdown/heliks_e2e_real}
LOGDIR="$OUT/logs"
CSV="$OUT/heliks_e2e_resnet50.csv"
BIN=${BIN:-/root/heliks_probe/HELiKs/SCI/build_main/bin/resnet50-HE}
ROOT=${ROOT:-/root/heliks_probe/HELiKs/SCI/build_main}
MODEL=${MODEL:-/root/OpenCheetah-main/pretrained/resnet50_model_scale12.inp}
NT=${NT:-4}
ELL=${ELL:-37}
TIMEOUT_S=${TIMEOUT_S:-14400}
mkdir -p "$LOGDIR"

if [[ ! -x "$BIN" ]]; then echo "missing binary: $BIN" >&2; exit 2; fi
if [[ ! -s "$MODEL" ]]; then echo "missing model: $MODEL" >&2; exit 2; fi
if [[ ! -f "$CSV" ]]; then
  echo "method,scope,input,images,total_time_s,total_data_sent_MiB,total_comm_sent_recv_MiB,conv_time_s,matmul_time_s,bn_time_s,trunc_time_s,relu_time_s,maxpool_time_s,avgpool_time_s,argmax_time_s,server_total_time_s,client_total_time_s,server_status,client_status,server_log,client_log" > "$CSV"
fi

cleanup() {
  pkill -9 -x resnet50-HE 2>/dev/null || true
  pkill -9 -f '/root/heliks_probe/HELiKs/SCI/.*/resnet50-HE' 2>/dev/null || true
}
trap cleanup EXIT

row_exists() {
  local tag="$1"
  [[ -f "$CSV" ]] && awk -F, -v t="$tag" 'NR>1 && $3==t {found=1} END{exit found?0:1}' "$CSV"
}

monitor_pair() {
  local spid="$1" cpid="$2" timeout_s="$3" tag="$4"
  local elapsed=0
  while (( elapsed < timeout_s )); do
    local salive=0 calive=0
    kill -0 "$spid" 2>/dev/null && salive=1 || true
    kill -0 "$cpid" 2>/dev/null && calive=1 || true
    if (( salive == 0 && calive == 0 )); then
      wait "$spid" 2>/dev/null || true
      wait "$cpid" 2>/dev/null || true
      return 0
    fi
    if (( elapsed % 60 == 0 )); then
      echo "[$(date '+%F %T')] running $tag elapsed=${elapsed}s server_alive=$salive client_alive=$calive" | tee -a "$OUT/run_heliks_e2e.log"
    fi
    sleep 1
    elapsed=$((elapsed+1))
  done
  echo "[$(date '+%F %T')] TIMEOUT $tag after ${timeout_s}s" | tee -a "$OUT/run_heliks_e2e.log"
  cleanup
  return 124
}

extract_field() {
  local pattern="$1" file="$2"
  grep -F "$pattern" "$file" 2>/dev/null | tail -1 | awk -F'= ' '{print $2}' | awk '{print $1}' || true
}

ms_to_s() {
  awk -v x="${1:-}" 'BEGIN{if(x=="") print ""; else printf "%.3f", x/1000.0}'
}

status_of() {
  local file="$1"
  if grep -q "Successful Operation" "$file" 2>/dev/null; then echo OK; return; fi
  if grep -qi "assert\|segmentation\|terminate\|error\|failed\|Aborted" "$file" 2>/dev/null; then echo FAIL; return; fi
  echo UNKNOWN
}

run_one() {
  local tag="$1" inp="$2" port="$3"
  if row_exists "$tag"; then echo "skip existing $tag"; return 0; fi
  if [[ ! -s "$inp" ]]; then echo "missing input: $inp" >&2; return 2; fi
  cleanup
  local slog="$LOGDIR/${tag}_server.log" clog="$LOGDIR/${tag}_client.log"
  echo "[$(date '+%F %T')] start HELiKs e2e $tag port=$port NT=$NT OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset}" | tee -a "$OUT/run_heliks_e2e.log"
  (cd "$ROOT" && "$BIN" r=1 port="$port" nt="$NT" ell="$ELL" < "$MODEL" > "$slog" 2>&1) &
  local spid=$!
  sleep 2
  (cd "$ROOT" && "$BIN" r=2 ip=127.0.0.1 port="$port" nt="$NT" ell="$ELL" < "$inp" > "$clog" 2>&1) &
  local cpid=$!
  monitor_pair "$spid" "$cpid" "$TIMEOUT_S" "$tag" || true

  local st_ms ct_ms st ct sstatus cstatus total data comm conv matmul bn trunc relu maxpool avgpool argmax
  st_ms=$(extract_field "Total time taken" "$slog")
  ct_ms=$(extract_field "Total time taken" "$clog")
  st=$(ms_to_s "${st_ms:-}")
  ct=$(ms_to_s "${ct_ms:-}")
  total="$st"; [[ -z "$total" ]] && total="$ct"
  data=$(extract_field "Total data sent" "$slog")
  [[ -z "$data" ]] && data=$(extract_field "Total data sent" "$clog")
  comm=$(extract_field "Total comm (sent+received)" "$slog")
  [[ -z "$comm" ]] && comm=$(extract_field "Total comm (sent+received)" "$clog")
  conv=$(extract_field "Total time in Conv" "$slog")
  matmul=$(extract_field "Total time in MatMul" "$slog")
  bn=$(extract_field "Total time in BatchNorm" "$slog")
  trunc=$(extract_field "Total time in Truncation" "$slog")
  relu=$(extract_field "Total time in Relu" "$slog")
  maxpool=$(extract_field "Total time in MaxPool" "$slog")
  avgpool=$(extract_field "Total time in AvgPool" "$slog")
  argmax=$(extract_field "Total time in ArgMax" "$slog")
  sstatus=$(status_of "$slog")
  cstatus=$(status_of "$clog")
  [[ -n "${st:-}" && "$sstatus" == "UNKNOWN" ]] && sstatus=OK
  [[ -n "${ct:-}" && "$cstatus" == "UNKNOWN" ]] && cstatus=OK
  echo "HELiKs e2e,ResNet50 e2e,$tag,1,${total:-NA},${data:-NA},${comm:-NA},${conv:-NA},${matmul:-NA},${bn:-NA},${trunc:-NA},${relu:-NA},${maxpool:-NA},${avgpool:-NA},${argmax:-NA},${st:-NA},${ct:-NA},$sstatus,$cstatus,$slog,$clog" >> "$CSV"
  echo "[$(date '+%F %T')] done HELiKs e2e $tag server_status=$sstatus client_status=$cstatus total_s=${total:-NA} sent_MiB=${data:-NA} comm_MiB=${comm:-NA}" | tee -a "$OUT/run_heliks_e2e.log"
}

case "${1:-all_no_val2}" in
  smoke)
    run_one val_1 /root/imagenet_robust/inps/ILSVRC2012_val_00000001.inp 49101
    ;;
  all_no_val2)
    run_one val_1 /root/imagenet_robust/inps/ILSVRC2012_val_00000001.inp 49101
    run_one val_3 /root/imagenet_robust/inps/ILSVRC2012_val_00000003.inp 49103
    run_one val_4 /root/imagenet_robust/inps/ILSVRC2012_val_00000004.inp 49104
    run_one val_5 /root/imagenet_robust/inps/ILSVRC2012_val_00000005.inp 49105
    ;;
  *) echo "usage: $0 [smoke|all_no_val2]" >&2; exit 2 ;;
esac
