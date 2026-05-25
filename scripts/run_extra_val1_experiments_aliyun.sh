#!/usr/bin/env bash
set -uo pipefail

cd /root/OpenCheetah-main

OUT=/root/extra_val1_experiments
LOGDIR="$OUT/logs"
mkdir -p "$LOGDIR"

BIN=./build-cmpot/bin/resnet50-cheetah
MODEL=pretrained/resnet50_model_scale12.inp
INPUT=/root/imagenet_robust/inps/ILSVRC2012_val_00000001.inp
TBL=/root/relu_bw_all38.tbl
CACHE=/tmp/r50split_v3
DEV=lo
REF_LABEL=465

SENS=$OUT/network_sensitivity_val1.csv
SENS_SUM=$OUT/network_sensitivity_summary.csv
ABL=$OUT/ablation_val1.csv
ABL_SUM=$OUT/ablation_summary.csv
PROBE=$OUT/network_probe.csv
AMORT=$OUT/offline_amortization.csv
RUNLOG=$OUT/run.log

[[ -f "$SENS" ]] || echo "setting,family,delay,rate,method,total_s,total_MiB,relu_MiB,maxpool_MiB,matmul_MiB,fc_online_client_MiB,fc_online_server_MiB,label,reference_label,match" > "$SENS"
[[ -f "$ABL" ]] || echo "network,delay,rate,variant,total_s,total_MiB,relu_MiB,maxpool_MiB,matmul_MiB,fc_online_client_MiB,fc_online_server_MiB,label,reference_label,match" > "$ABL"
[[ -f "$PROBE" ]] || echo "setting,delay,rate,ping_avg_ms,throughput_mbps" > "$PROBE"

cleanup_netem() {
  tc qdisc del dev "$DEV" root 2>/dev/null || true
}

cleanup_procs() {
  pkill -9 -x resnet50-cheetah 2>/dev/null || true
}

on_exit() {
  cleanup_procs
  cleanup_netem
}
trap on_exit EXIT

log() {
  echo "[$(date '+%F %T')] $*" | tee -a "$RUNLOG"
}

set_network() {
  local name="$1" delay="$2" rate="$3"
  cleanup_netem
  if [[ "$delay" == "none" ]]; then
    log "network=$name no netem"
  else
    tc qdisc add dev "$DEV" root netem delay "$delay" rate "$rate"
    log "network=$name delay=$delay rate=$rate"
    tc qdisc show dev "$DEV" | tee -a "$RUNLOG"
  fi
}

probe_exists() {
  local setting="$1"
  awk -F, -v s="$setting" 'NR > 1 && $1 == s {found=1} END {exit found ? 0 : 1}' "$PROBE"
}

probe_network() {
  local setting="$1" delay="$2" rate="$3"
  if probe_exists "$setting"; then
    log "probe skip $setting"
    return
  fi
  local ping_avg
  ping_avg=$(ping -c 5 -q 127.0.0.1 | awk -F'/' '/rtt/ {print $5}')
  local throughput
  throughput=$(python3 - <<'PY'
import socket, threading, time
HOST='127.0.0.1'
PORT=39223
N=8*1024*1024
ready=threading.Event()
def server():
    s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((HOST, PORT)); s.listen(1); ready.set()
    c,_=s.accept(); rec=0
    while rec<N:
        data=c.recv(1024*1024)
        if not data: break
        rec += len(data)
    c.close(); s.close()
th=threading.Thread(target=server); th.start(); ready.wait()
c=socket.socket(); c.connect((HOST, PORT))
buf=b'x'*65536; sent=0; t0=time.time()
while sent<N:
    c.sendall(buf); sent += len(buf)
c.close(); th.join()
dt=time.time()-t0
print(f"{N*8/dt/1e6:.3f}")
PY
)
  echo "$setting,$delay,$rate,$ping_avg,$throughput" >> "$PROBE"
  log "probe $setting ping=${ping_avg}ms throughput=${throughput}Mbps"
}

sens_exists() {
  local setting="$1" method="$2"
  awk -F, -v s="$setting" -v m="$method" \
    'NR > 1 && $1 == s && $5 == m && $6 != "NA" {found=1} END {exit found ? 0 : 1}' "$SENS"
}

abl_exists() {
  local network="$1" variant="$2"
  awk -F, -v n="$network" -v v="$variant" \
    'NR > 1 && $1 == n && $4 == v && $5 != "NA" {found=1} END {exit found ? 0 : 1}' "$ABL"
}

run_protocol() {
  local tag="$1" method_or_variant="$2" port="$3" slog="$4" clog="$5"
  local extra=""

  unset OPENCHEETAH_RELU_BW_TABLE
  unset OPENCHEETAH_MAXPOOL_BW
  unset OPENCHEETAH_RELU_SHARE_DUMP_DIR

  case "$method_or_variant" in
    cheetah|A_cheetah)
      extra=""
      ;;
    B_bw38)
      export OPENCHEETAH_RELU_BW_TABLE="$TBL"
      extra=""
      ;;
    C_beaver_conv_bn)
      export OPENCHEETAH_RELU_BW_TABLE="$TBL"
      extra="beaver=0 beaver_bn=1 beaver_conv=1 online_only=1 beaver_cache=$CACHE"
      ;;
    ours|D_full)
      export OPENCHEETAH_RELU_BW_TABLE="$TBL"
      extra="beaver=1 beaver_bn=1 beaver_conv=1 online_only=1 beaver_cache=$CACHE"
      ;;
    *)
      echo "unknown method/variant: $method_or_variant" >&2
      return 2
      ;;
  esac

  cleanup_procs
  sleep 3
  log "start $tag $method_or_variant port=$port"
  (cat "$MODEL" | "$BIN" r=1 k=12 ell=41 nt=4 p="$port" $extra > "$slog" 2>&1) &
  local spid=$!
  sleep 3
  (cat "$INPUT" | "$BIN" r=2 k=12 ell=41 nt=4 ip=127.0.0.1 p="$port" $extra > "$clog" 2>&1) &
  local cpid=$!

  local one_sided=0
  for _ in $(seq 1 3600); do
    sleep 1
    local s_alive=0 c_alive=0
    kill -0 "$spid" 2>/dev/null && s_alive=1
    kill -0 "$cpid" 2>/dev/null && c_alive=1
    if [[ "$s_alive" -eq 0 && "$c_alive" -eq 0 ]]; then
      break
    fi
    if [[ "$s_alive" -ne "$c_alive" ]]; then
      one_sided=$((one_sided + 1))
      if [[ "$one_sided" -ge 60 ]]; then
        log "PEER_EXIT_TIMEOUT $tag $method_or_variant"
        kill -9 "$spid" "$cpid" 2>/dev/null || true
        sleep 2
        break
      fi
    else
      one_sided=0
    fi
  done
  if kill -0 "$spid" 2>/dev/null || kill -0 "$cpid" 2>/dev/null; then
    log "TIMEOUT $tag $method_or_variant"
    kill -9 "$spid" "$cpid" 2>/dev/null || true
    sleep 2
  fi
  wait "$spid" 2>/dev/null
  wait "$cpid" 2>/dev/null
}

extract_metrics() {
  local clog="$1" slog="$2"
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
  if [[ "$label" == "$REF_LABEL" ]]; then match="MATCH"; else match="FLIP"; fi
  echo "$total_s,$total_MiB,$relu_MiB,$mp_MiB,$matmul_MiB,$fc_client,$fc_server,$label,$REF_LABEL,$match"
}

run_sensitivity() {
  declare -a SETTINGS=(
    "rtt0_lan:rtt:none:native"
    "rtt10:rtt:5ms:100mbit"
    "rtt20:rtt:10ms:100mbit"
    "rtt50:rtt:25ms:100mbit"
    "rtt100:rtt:50ms:100mbit"
    "rtt150:rtt:75ms:100mbit"
    "bw1000:bw:25ms:1000mbit"
    "bw200:bw:25ms:200mbit"
    "bw40:bw:25ms:40mbit"
    "bw20:bw:25ms:20mbit"
  )
  local idx=0
  for spec in "${SETTINGS[@]}"; do
    IFS=: read -r setting family delay rate <<< "$spec"
    set_network "$setting" "$delay" "$rate"
    probe_network "$setting" "$delay" "$rate"
    for method in cheetah ours; do
      if sens_exists "$setting" "$method"; then
        log "skip sensitivity $setting $method"
        continue
      fi
      local method_offset=0
      if [[ "$method" == "ours" ]]; then
        method_offset=1
      fi
      local port=$((40000 + idx * 20 + method_offset))
      local slog="$LOGDIR/sens_${setting}_${method}_server.log"
      local clog="$LOGDIR/sens_${setting}_${method}_client.log"
      run_protocol "sens_${setting}" "$method" "$port" "$slog" "$clog"
      local metrics
      metrics=$(extract_metrics "$clog" "$slog")
      echo "$setting,$family,$delay,$rate,$method,$metrics" >> "$SENS"
      log "done sensitivity $setting $method metrics=$metrics"
    done
    cleanup_netem
    write_summaries
    idx=$((idx + 1))
  done
}

run_ablation() {
  declare -a NETS=(
    "lan:none:native"
    "wan2:25ms:100mbit"
  )
  declare -a VARIANTS=(A_cheetah B_bw38 C_beaver_conv_bn D_full)
  local idx=0
  for spec in "${NETS[@]}"; do
    IFS=: read -r network delay rate <<< "$spec"
    set_network "ab_${network}" "$delay" "$rate"
    probe_network "ab_${network}" "$delay" "$rate"
    for variant in "${VARIANTS[@]}"; do
      if abl_exists "$network" "$variant"; then
        log "skip ablation $network $variant"
        continue
      fi
      local port=$((41000 + idx * 40))
      local slog="$LOGDIR/abl_${network}_${variant}_server.log"
      local clog="$LOGDIR/abl_${network}_${variant}_client.log"
      run_protocol "abl_${network}" "$variant" "$port" "$slog" "$clog"
      local metrics
      metrics=$(extract_metrics "$clog" "$slog")
      echo "$network,$delay,$rate,$variant,$metrics" >> "$ABL"
      log "done ablation $network $variant metrics=$metrics"
      idx=$((idx + 1))
    done
    cleanup_netem
    write_summaries
  done
}

write_summaries() {
  python3 - "$SENS" "$SENS_SUM" "$ABL" "$ABL_SUM" <<'PY'
import csv, sys
sens, sens_sum, abl, abl_sum = sys.argv[1:5]
with open(sens_sum, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["setting","family","delay","rate","cheetah_s","ours_s","speedup","cheetah_MiB","ours_MiB","comm_reduction_pct","match"])
    rows = list(csv.DictReader(open(sens, newline="")))
    keys = []
    for r in rows:
        k=(r["setting"], r["family"], r["delay"], r["rate"])
        if k not in keys: keys.append(k)
    for setting,family,delay,rate in keys:
        c = next((r for r in rows if r["setting"]==setting and r["method"]=="cheetah" and r["total_s"]!="NA"), None)
        o = next((r for r in rows if r["setting"]==setting and r["method"]=="ours" and r["total_s"]!="NA"), None)
        if not c or not o: continue
        cs, os = float(c["total_s"]), float(o["total_s"])
        cc, oc = float(c["total_MiB"]), float(o["total_MiB"])
        w.writerow([setting,family,delay,rate,f"{cs:.3f}",f"{os:.3f}",f"{cs/os:.3f}",f"{cc:.3f}",f"{oc:.3f}",f"{(1-oc/cc)*100:.2f}",o["match"]])
with open(abl_sum, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["network","variant","total_s","total_MiB","relu_MiB","maxpool_MiB","matmul_MiB","fc_online_client_MiB","fc_online_server_MiB","match"])
    rows = list(csv.DictReader(open(abl, newline="")))
    for r in rows:
        if r["total_s"] == "NA": continue
        w.writerow([r["network"],r["variant"],r["total_s"],r["total_MiB"],r["relu_MiB"],r["maxpool_MiB"],r["matmul_MiB"],r["fc_online_client_MiB"],r["fc_online_server_MiB"],r["match"]])
PY
  write_amortization
}

write_amortization() {
  python3 - "$AMORT" <<'PY'
import csv, os, re
out = os.sys.argv[1]
offline = "/root/compare_cheetah_ours_5/offline_summary.csv"
summary = "/root/network_compare_5/summary_by_network.csv"
offline_comm = None
cache_bytes = None
if os.path.exists(offline):
    row = next(csv.DictReader(open(offline, newline="")))
    cache_bytes = int(row["party1_cache_bytes"]) + int(row["party2_cache_bytes"])
    vals = []
    for k,v in row.items():
        if k.endswith("_MiB"):
            try: vals.append(float(v))
            except Exception: pass
    offline_comm = sum(vals) if vals else None
online = {}
if os.path.exists(summary):
    for r in csv.DictReader(open(summary, newline="")):
        if r["method"] == "ours":
            online[r["network"]] = (float(r["avg_total_s"]), float(r["avg_total_MiB"]))
queries = [1,5,10,20,50,100]
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["network","queries","online_s","online_MiB","offline_cache_MiB","offline_comm_MiB_if_available","amortized_comm_MiB_if_available"])
    for net,(time_s, comm) in online.items():
        for q in queries:
            amort_comm = "" if offline_comm is None else f"{comm + offline_comm/q:.3f}"
            w.writerow([net,q,f"{time_s:.3f}",f"{comm:.3f}",f"{(cache_bytes or 0)/1024/1024:.3f}", "" if offline_comm is None else f"{offline_comm:.3f}", amort_comm])
PY
}

log "extra val1 experiments start"
run_sensitivity
run_ablation
write_summaries
cleanup_netem
log "extra val1 experiments done"
echo "=== sensitivity summary ==="
cat "$SENS_SUM"
echo "=== ablation summary ==="
cat "$ABL_SUM"
echo "=== amortization ==="
cat "$AMORT"
echo EXTRA_VAL1_DONE
