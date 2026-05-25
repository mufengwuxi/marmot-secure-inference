#!/usr/bin/env bash
# Runs DELPHI port on val_1..val_3 across LAN + 3 WAN conditions matched to
# /root/run_network_compare_5_aliyun.sh, so the resulting rows can be placed
# directly into Fig 5 / Table III / Appendix A alongside Cheetah/Marmot/CrypTFlow2/HELiKs.
#
# For each (network, method, input) we record:
#   - end-to-end wall-clock (Total time taken)
#   - total client bytes sent (Total data sent)
#   - per-operator comm (Conv/MatMul/BN/Truncation/Relu/Maxpool/Avgpool/ArgMax)
#   - DELPHI port summary (offline + online time/comm per Conv/FC/BN)
#   - predicted label
#
# Two methods are evaluated:
#   1. cryptflow2_sci_he : baseline (no preprocessing) — matches paper's CrypTFlow2 row.
#   2. delphi             : DELPHI port — single-mask preprocessing on BFV SIMD HE.
#
set -uo pipefail
cd /root/OpenCheetah-main

OUT=/root/delphi_port/results_3img
LOGDIR=$OUT/logs
MODEL=pretrained/resnet50_model_scale12.inp
BIN=./build/bin/resnet50-SCI_HE
DEV=lo

mkdir -p "$LOGDIR"
RESULT=$OUT/results.csv
SUMMARY=$OUT/summary.csv
PROBE=$OUT/probe.csv
RUNLOG=$OUT/run.log

if [[ ! -f "$RESULT" ]]; then
  echo "network,method,input,total_s,total_MiB,relu_MiB,maxpool_MiB,truncation_MiB,matmul_MiB,bn_MiB,conv_MiB,argmax_MiB,avgpool_MiB,delphi_conv_off_s,delphi_conv_off_MiB,delphi_conv_on_s,delphi_conv_on_MiB,delphi_fc_off_s,delphi_fc_off_MiB,delphi_fc_on_s,delphi_fc_on_MiB,delphi_bn_off_s,delphi_bn_off_MiB,delphi_bn_on_s,delphi_bn_on_MiB,label,reference_label,match" > "$RESULT"
fi
if [[ ! -f "$PROBE" ]]; then
  echo "network,delay,rate,ping_avg_ms,throughput_mbps" > "$PROBE"
fi

declare -a INPUTS=(
  "val_1:/root/imagenet_robust/inps/ILSVRC2012_val_00000001.inp"
)

declare -a NETWORKS=(
  "lan:none:native"
  "wan1:10ms:100mbit"
  "wan2:25ms:100mbit"
  "wan3:50ms:40mbit"
)

declare -A REF
REF[val_1]=465
REF[val_2]=672
REF[val_3]=231

cleanup_netem() { tc qdisc del dev "$DEV" root 2>/dev/null || true; }
cleanup_procs() { pkill -9 -x resnet50-SCI_HE 2>/dev/null || true; sleep 2; }
on_exit() { cleanup_procs; cleanup_netem; }
trap on_exit EXIT

set_network() {
  local network="$1" delay="$2" rate="$3"
  cleanup_netem
  if [[ "$network" != "lan" ]]; then
    tc qdisc add dev "$DEV" root netem delay "$delay" rate "$rate"
    echo "[$(date '+%F %T')] netem delay=$delay rate=$rate" | tee -a "$RUNLOG"
    tc qdisc show dev "$DEV" | tee -a "$RUNLOG"
  fi
}

row_exists() {
  local n="$1" m="$2" i="$3"
  awk -F, -v n="$n" -v m="$m" -v i="$i" \
    'NR>1 && $1==n && $2==m && $3==i && $4!="NA" {f=1} END{exit f?0:1}' "$RESULT"
}

extract_field() {
  # $1 = clog/slog ; $2 = regex prefix
  grep -E "$2" "$1" 2>/dev/null | tail -1 | awk '{print $NF}'
}

parse_delphi_block() {
  # Extract from "Conv  offline: time=X.XXXs comm=Y.YYYMiB"  -> echo "X.XXX Y.YYY"
  local log="$1" what="$2"
  awk -v w="$what" '
    BEGIN{FS="[= s]"}
    $0 ~ w && /offline/ {
      match($0, /time=[0-9.]+/); t = substr($0, RSTART+5, RLENGTH-5);
      match($0, /comm=[0-9.]+/); c = substr($0, RSTART+5, RLENGTH-5);
      print t, c
    }
  ' "$log" | tail -1
}

run_one() {
  local network="$1" method="$2" tag="$3" inp="$4" port="$5"
  if row_exists "$network" "$method" "$tag"; then
    echo "[$(date '+%F %T')] skip $network $method $tag" | tee -a "$RUNLOG"
    return
  fi
  cleanup_procs

  local slog="$LOGDIR/${network}_${method}_${tag}_server.log"
  local clog="$LOGDIR/${network}_${method}_${tag}_client.log"
  local extra=""
  if [[ "$method" == "delphi" ]]; then extra="delphi=1"; else extra="delphi=0"; fi

  echo "[$(date '+%F %T')] start $network $method $tag port=$port" | tee -a "$RUNLOG"
  (cat "$MODEL" | "$BIN" r=1 k=12 ell=41 nt=4 p="$port" $extra > "$slog" 2>&1) &
  local spid=$!
  sleep 4
  (cat "$inp" | "$BIN" r=2 k=12 ell=41 nt=4 ip=127.0.0.1 p="$port" $extra > "$clog" 2>&1) &
  local cpid=$!

  # Adaptive timeout — WAN3 cryptflow2_sci_he can take ~1 hour
  local budget=10800
  for _ in $(seq 1 $budget); do
    sleep 1
    kill -0 "$spid" 2>/dev/null || break
  done
  if kill -0 "$spid" 2>/dev/null; then
    echo "[$(date '+%F %T')] TIMEOUT $network $method $tag" | tee -a "$RUNLOG"
    kill -9 "$spid" "$cpid" 2>/dev/null || true
  fi
  wait "$spid" 2>/dev/null
  wait "$cpid" 2>/dev/null

  # Parse from client log
  local total_s total_MiB
  total_s=$(grep "Total time taken" "$clog" | tail -1 | awk '{printf "%.2f", $5/1000}')
  total_MiB=$(grep "^Total data sent" "$clog" | tail -1 | awk '{print $5}')

  local relu_MiB maxpool_MiB trunc_MiB matmul_MiB bn_MiB conv_MiB argmax_MiB avgpool_MiB
  relu_MiB=$(grep "^Relu data sent " "$clog" | tail -1 | awk '{print $5}')
  maxpool_MiB=$(grep "^Maxpool data sent " "$clog" | tail -1 | awk '{print $5}')
  trunc_MiB=$(grep "^Truncation data sent " "$clog" | tail -1 | awk '{print $5}')
  matmul_MiB=$(grep "^MatMul data sent " "$clog" | tail -1 | awk '{print $5}')
  bn_MiB=$(grep "^BatchNorm data sent " "$clog" | tail -1 | awk '{print $5}')
  conv_MiB=$(grep "^Conv data sent " "$clog" | tail -1 | awk '{print $5}')
  argmax_MiB=$(grep "^ArgMax data sent " "$clog" | tail -1 | awk '{print $5}')
  avgpool_MiB=$(grep "^Avgpool data sent " "$clog" | tail -1 | awk '{print $5}')

  local d_conv_off d_conv_on d_fc_off d_fc_on d_bn_off d_bn_on
  if [[ "$method" == "delphi" ]]; then
    read -r d_co_t d_co_c <<<"$(grep '^Conv  offline:' "$clog" | tail -1 | awk -F'[=s ]' '{print $4, $7}')"
    read -r d_cn_t d_cn_c <<<"$(grep '^Conv  online :' "$clog" | tail -1 | awk -F'[=s ]' '{print $4, $7}')"
    read -r d_fo_t d_fo_c <<<"$(grep '^FC    offline:' "$clog" | tail -1 | awk -F'[=s ]' '{print $4, $7}')"
    read -r d_fn_t d_fn_c <<<"$(grep '^FC    online :' "$clog" | tail -1 | awk -F'[=s ]' '{print $4, $7}')"
    read -r d_bo_t d_bo_c <<<"$(grep '^BN    offline:' "$clog" | tail -1 | awk -F'[=s ]' '{print $4, $7}')"
    read -r d_bn_t d_bn_c <<<"$(grep '^BN    online :' "$clog" | tail -1 | awk -F'[=s ]' '{print $4, $7}')"
    d_conv_off="${d_co_t:-NA},${d_co_c:-NA}"
    d_conv_on="${d_cn_t:-NA},${d_cn_c:-NA}"
    d_fc_off="${d_fo_t:-NA},${d_fo_c:-NA}"
    d_fc_on="${d_fn_t:-NA},${d_fn_c:-NA}"
    d_bn_off="${d_bo_t:-NA},${d_bo_c:-NA}"
    d_bn_on="${d_bn_t:-NA},${d_bn_c:-NA}"
  else
    d_conv_off="NA,NA"; d_conv_on="NA,NA"
    d_fc_off="NA,NA";   d_fc_on="NA,NA"
    d_bn_off="NA,NA";   d_bn_on="NA,NA"
  fi

  local label
  label=$(grep "predicted label" "$clog" | tail -1 | awk -F= '{print $2}' | tr -d ' \r\n')
  local ref="${REF[$tag]}"
  local match="NA"
  if [[ "$label" == "$ref" ]]; then match=MATCH; elif [[ -n "$label" ]]; then match=FLIP; fi

  for v in total_s total_MiB relu_MiB maxpool_MiB trunc_MiB matmul_MiB bn_MiB conv_MiB argmax_MiB avgpool_MiB label; do
    eval "[[ -n \"\$$v\" ]] || $v=NA"
  done

  echo "${network},${method},${tag},${total_s},${total_MiB},${relu_MiB},${maxpool_MiB},${trunc_MiB},${matmul_MiB},${bn_MiB},${conv_MiB},${argmax_MiB},${avgpool_MiB},${d_conv_off},${d_conv_on},${d_fc_off},${d_fc_on},${d_bn_off},${d_bn_on},${label},${ref},${match}" >> "$RESULT"
  echo "[$(date '+%F %T')] done $network $method $tag total=${total_s}s comm=${total_MiB}MiB label=$label match=$match" | tee -a "$RUNLOG"
}

# Run order: cryptflow2_sci_he and delphi per (network, input)
netidx=0
for net_entry in "${NETWORKS[@]}"; do
  IFS=':' read -r network delay rate <<<"$net_entry"
  set_network "$network" "$delay" "$rate"
  idx=0
  for entry in "${INPUTS[@]}"; do
    IFS=':' read -r tag inp <<<"$entry"
    port=$((39000 + netidx * 200 + idx * 20))
    run_one "$network" "delphi" "$tag" "$inp" "$port"
    idx=$((idx + 1))
  done
  netidx=$((netidx + 1))
done
cleanup_netem

# Per-method aggregates (mean of val_1..val_3 per network)
python3 - "$RESULT" "$SUMMARY" <<'PY'
import csv, sys, math
src, dst = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(src)))
metrics_num = [k for k in rows[0].keys() if k not in ("network","method","input","label","reference_label","match")] if rows else []
def num(v):
  try: return float(v)
  except: return None
groups = {}
for r in rows:
  k = (r["network"], r["method"])
  groups.setdefault(k, []).append(r)
with open(dst,"w",newline="") as f:
  w = csv.writer(f)
  w.writerow(["network","method","n","match"] + [f"avg_{m}" for m in metrics_num])
  for (n,m), rs in groups.items():
    matched = sum(r["match"]=="MATCH" for r in rs)
    avgs=[]
    for k in metrics_num:
      xs=[num(r[k]) for r in rs if num(r[k]) is not None]
      avgs.append(f"{sum(xs)/len(xs):.3f}" if xs else "NA")
    w.writerow([n,m,len(rs),f"{matched}/{len(rs)}",*avgs])
print("wrote", dst)
PY

echo
echo "=== Final summary ==="
column -t -s, "$SUMMARY"
