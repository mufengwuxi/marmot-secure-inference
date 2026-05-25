#!/usr/bin/env bash
set -uo pipefail

cd /root/OpenCheetah-main

OUT=/root/network_compare_5
LOGDIR="$OUT/logs"
MODEL=pretrained/resnet50_model_scale12.inp
TBL=/root/relu_bw_all38.tbl
CACHE=/tmp/r50split_v3
BIN=./build-cmpot/bin/resnet50-cheetah
DEV=lo

mkdir -p "$LOGDIR"

RESULT=$OUT/results_online.csv
SUMMARY=$OUT/summary_by_network.csv
PROBE=$OUT/network_probe.csv
OFFLINE=$OUT/offline_summary.csv
RUNLOG=$OUT/run.log

if [[ ! -f "$RESULT" ]]; then
  echo "network,method,input,total_s,total_MiB,relu_MiB,maxpool_MiB,matmul_MiB,fc_online_client_MiB,fc_online_server_MiB,label,reference_label,match" > "$RESULT"
fi
if [[ ! -f "$PROBE" ]]; then
  echo "network,delay,rate,ping_avg_ms,throughput_mbps" > "$PROBE"
fi

declare -a INPUTS=(
  "val_1:/root/imagenet_robust/inps/ILSVRC2012_val_00000001.inp"
  "val_2:/root/imagenet_robust/inps/ILSVRC2012_val_00000002.inp"
  "val_3:/root/imagenet_robust/inps/ILSVRC2012_val_00000003.inp"
  "val_4:/root/imagenet_robust/inps/ILSVRC2012_val_00000004.inp"
  "val_5:/root/imagenet_robust/inps/ILSVRC2012_val_00000005.inp"
)

declare -a NETWORKS=(
  "lan:none:native"
  "wan1:10ms:100mbit"
  "wan2:25ms:100mbit"
  "wan3:50ms:40mbit"
)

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

row_exists() {
  local network="$1"
  local method="$2"
  local input="$3"
  awk -F, -v n="$network" -v m="$method" -v i="$input" \
    'NR > 1 && $1 == n && $2 == m && $3 == i && $4 != "NA" {found=1} END {exit found ? 0 : 1}' "$RESULT"
}

probe_exists() {
  local network="$1"
  awk -F, -v n="$network" 'NR > 1 && $1 == n {found=1} END {exit found ? 0 : 1}' "$PROBE"
}

set_network() {
  local network="$1"
  local delay="$2"
  local rate="$3"
  cleanup_netem
  if [[ "$network" == "lan" ]]; then
    echo "[$(date '+%F %T')] network=$network no netem" | tee -a "$RUNLOG"
  else
    tc qdisc add dev "$DEV" root netem delay "$delay" rate "$rate"
    echo "[$(date '+%F %T')] network=$network delay=$delay rate=$rate" | tee -a "$RUNLOG"
    tc qdisc show dev "$DEV" | tee -a "$RUNLOG"
  fi
}

probe_network() {
  local network="$1"
  local delay="$2"
  local rate="$3"
  if probe_exists "$network"; then
    echo "[$(date '+%F %T')] probe skip $network" | tee -a "$RUNLOG"
    return
  fi

  local ping_avg
  ping_avg=$(ping -c 5 -q 127.0.0.1 | awk -F'/' '/rtt/ {print $5}')

  local throughput
  throughput=$(python3 - <<'PY'
import socket, threading, time
HOST='127.0.0.1'
PORT=39123
N=8*1024*1024
ready=threading.Event()

def server():
    s=socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((HOST, PORT))
    s.listen(1)
    ready.set()
    c, _ = s.accept()
    rec = 0
    while rec < N:
        data = c.recv(1024 * 1024)
        if not data:
            break
        rec += len(data)
    c.close()
    s.close()

th=threading.Thread(target=server)
th.start()
ready.wait()
c=socket.socket()
c.connect((HOST, PORT))
buf=b'x'*65536
t0=time.time()
sent=0
while sent<N:
    c.sendall(buf)
    sent += len(buf)
c.close()
th.join()
dt=time.time()-t0
print(f"{N*8/dt/1e6:.3f}")
PY
)
  echo "${network},${delay},${rate},${ping_avg},${throughput}" >> "$PROBE"
  echo "[$(date '+%F %T')] probe $network ping=${ping_avg}ms throughput=${throughput}Mbps" | tee -a "$RUNLOG"
}

reference_label() {
  local input="$1"
  awk -F, -v i="$input" '$1 == "lan" && $2 == "cheetah" && $3 == i {print $11}' "$RESULT" | tail -1
}

run_one() {
  local network="$1"
  local method="$2"
  local inp_tag="$3"
  local inp_path="$4"
  local reference="$5"
  local port="$6"

  if row_exists "$network" "$method" "$inp_tag"; then
    echo "[$(date '+%F %T')] skip $network $method $inp_tag" | tee -a "$RUNLOG"
    return
  fi

  cleanup_procs
  sleep 3

  local slog="$LOGDIR/${network}_${method}_${inp_tag}_server.log"
  local clog="$LOGDIR/${network}_${method}_${inp_tag}_client.log"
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

  echo "[$(date '+%F %T')] start $network $method $inp_tag port=$port" | tee -a "$RUNLOG"
  (cat "$MODEL" | "$BIN" r=1 k=12 ell=41 nt=4 p="$port" $extra > "$slog" 2>&1) &
  local spid=$!
  sleep 3
  (cat "$inp_path" | "$BIN" r=2 k=12 ell=41 nt=4 ip=127.0.0.1 p="$port" $extra > "$clog" 2>&1) &
  local cpid=$!

  for _ in $(seq 1 2400); do
    sleep 1
    kill -0 "$spid" 2>/dev/null || break
  done
  if kill -0 "$spid" 2>/dev/null; then
    echo "[$(date '+%F %T')] TIMEOUT $network $method $inp_tag" | tee -a "$RUNLOG"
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
  [[ -n "$reference" ]] || reference="NA"

  if [[ "$reference" == "NA" ]]; then
    match="REFERENCE"
  elif [[ "$label" == "$reference" ]]; then
    match="MATCH"
  else
    match="FLIP"
  fi

  echo "${network},${method},${inp_tag},${total_s},${total_MiB},${relu_MiB},${mp_MiB},${matmul_MiB},${fc_client},${fc_server},${label},${reference},${match}" >> "$RESULT"
  echo "[$(date '+%F %T')] done $network $method $inp_tag label=$label ref=$reference $match total=${total_s}s comm=${total_MiB}MiB" | tee -a "$RUNLOG"
}

write_summary() {
  python3 - "$RESULT" "$SUMMARY" <<'PY'
import csv, math, sys
src, dst = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(src, newline="")))
metrics = ["total_s", "total_MiB", "relu_MiB", "maxpool_MiB", "matmul_MiB", "fc_online_client_MiB", "fc_online_server_MiB"]
networks = ["lan", "wan1", "wan2", "wan3"]
methods = ["cheetah", "ours"]
with open(dst, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["network", "method", "n", "match", *[f"avg_{m}" for m in metrics], *[f"std_{m}" for m in metrics]])
    for network in networks:
        for method in methods:
            rs = [r for r in rows if r["network"] == network and r["method"] == method and r["total_s"] not in ("", "NA")]
            if not rs:
                continue
            if method == "cheetah" and network == "lan":
                match = "REFERENCE"
            else:
                match = f"{sum(r['match']=='MATCH' for r in rs)}/{len(rs)}"
            avgs, stds = [], []
            for m in metrics:
                xs = [float(r[m]) for r in rs if r[m] not in ("", "NA")]
                avg = sum(xs) / len(xs) if xs else float("nan")
                var = sum((x - avg) ** 2 for x in xs) / len(xs) if xs else float("nan")
                avgs.append(f"{avg:.3f}")
                stds.append(f"{math.sqrt(var):.3f}")
            w.writerow([network, method, len(rs), match, *avgs, *stds])
PY

  party1_size=$(stat -c%s "${CACHE}.party1.bin" 2>/dev/null || echo 0)
  party2_size=$(stat -c%s "${CACHE}.party2.bin" 2>/dev/null || echo 0)
  echo "method,cache,party1_cache_bytes,party2_cache_bytes,covers" > "$OFFLINE"
  echo "ours,$CACHE,$party1_size,$party2_size,Conv+BN+FC" >> "$OFFLINE"
}

echo "[$(date '+%F %T')] network compare start" | tee -a "$RUNLOG"
cleanup_netem

net_idx=0
for spec in "${NETWORKS[@]}"; do
  network="${spec%%:*}"
  rest="${spec#*:}"
  delay="${rest%%:*}"
  rate="${rest##*:}"

  set_network "$network" "$delay" "$rate"
  probe_network "$network" "$delay" "$rate"

  inp_idx=0
  for entry in "${INPUTS[@]}"; do
    inp_tag="${entry%%:*}"
    inp_path="${entry#*:}"
    ref=$(reference_label "$inp_tag")
    if [[ "$network" == "lan" && -z "$ref" ]]; then
      ref="NA"
    fi
    port=$((35000 + net_idx * 1000 + inp_idx * 20))
    run_one "$network" "cheetah" "$inp_tag" "$inp_path" "$ref" "$port"
    inp_idx=$((inp_idx + 1))
  done

  inp_idx=0
  for entry in "${INPUTS[@]}"; do
    inp_tag="${entry%%:*}"
    inp_path="${entry#*:}"
    ref=$(reference_label "$inp_tag")
    port=$((35500 + net_idx * 1000 + inp_idx * 20))
    run_one "$network" "ours" "$inp_tag" "$inp_path" "$ref" "$port"
    inp_idx=$((inp_idx + 1))
  done

  cleanup_netem
  write_summary
  net_idx=$((net_idx + 1))
done

write_summary
cleanup_netem

echo "[$(date '+%F %T')] network compare done" | tee -a "$RUNLOG"
echo "=== network probe ==="
cat "$PROBE"
echo "=== summary ==="
cat "$SUMMARY"
echo NETWORK_COMPARE_DONE
