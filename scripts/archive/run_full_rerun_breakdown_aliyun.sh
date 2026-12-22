#!/usr/bin/env bash
set -uo pipefail

OUT=/root/full_rerun_breakdown
LOGDIR="$OUT/logs"
DEV=lo
mkdir -p "$LOGDIR"

OPENC_ROOT=/root/OpenCheetah-main
MODEL=$OPENC_ROOT/pretrained/resnet50_model_scale12.inp
TBL=/root/relu_bw_all38.tbl
CACHE=/tmp/r50split_v4
CHEETAH_BIN=$OPENC_ROOT/build-cmpot/bin/resnet50-cheetah
SCI_HE_BIN=$OPENC_ROOT/build/bin/resnet50-SCI_HE
HELIKS_ROOT=/root/heliks_probe/HELiKs/SCI/build_main
HELIKS_CONV=$HELIKS_ROOT/bin/conv-HE
HELIKS_RESNET=$HELIKS_ROOT/bin/resnet50-HE

MAIN=$OUT/main_online_breakdown.csv
MAIN_SUM=$OUT/main_online_summary.csv
OFFLINE=$OUT/offline_summary.csv
AMORT=$OUT/offline_amortization.csv
ABL=$OUT/ablation_breakdown.csv
NET=$OUT/network_breakdown.csv
PROBE=$OUT/network_probe.csv
HELIKS=$OUT/heliks_layer_microbench.csv
RUNLOG=$OUT/run.log

declare -a INPUTS=(
  "val_1:/root/imagenet_robust/inps/ILSVRC2012_val_00000001.inp"
  "val_2:/root/imagenet_robust/inps/ILSVRC2012_val_00000002.inp"
  "val_3:/root/imagenet_robust/inps/ILSVRC2012_val_00000003.inp"
  "val_4:/root/imagenet_robust/inps/ILSVRC2012_val_00000004.inp"
  "val_5:/root/imagenet_robust/inps/ILSVRC2012_val_00000005.inp"
)

COMPONENTS=(Conv MatMul BatchNorm Truncation Relu Maxpool Avgpool ArgMax MatAdd MatAddBroadCast MulCir ScalarMul Sigmoid Tanh Sqrt NormaliseL2)

log() { echo "[$(date '+%F %T')] $*" | tee -a "$RUNLOG"; }

cleanup_netem() { tc qdisc del dev "$DEV" root 2>/dev/null || true; }
cleanup_procs() {
  pkill -9 -x resnet50-cheetah 2>/dev/null || true
  pkill -9 -x resnet50-SCI_HE 2>/dev/null || true
  pkill -9 -x conv-HE 2>/dev/null || true
  pkill -9 -x resnet50-HE 2>/dev/null || true
  pkill -9 -f '/root/OpenCheetah-main/.*/resnet50-cheetah' 2>/dev/null || true
  pkill -9 -f '/root/OpenCheetah-main/.*/resnet50-SCI_HE' 2>/dev/null || true
  pkill -9 -f '/root/heliks_probe/HELiKs/SCI/.*/conv-HE' 2>/dev/null || true
}
on_exit() { cleanup_procs; cleanup_netem; }
trap on_exit EXIT

init_csvs() {
  if [[ ! -f "$MAIN" ]]; then
    {
      printf "method,scope,input,total_s_client,label,reference_label,match,client_total_sent_MiB,server_total_sent_MiB,both_total_sent_MiB"
      for c in "${COMPONENTS[@]}"; do
        printf ",client_%s_sent_MiB,server_%s_sent_MiB,both_%s_sent_MiB" "$c" "$c" "$c"
      done
      printf ",client_fc_online_time_s,server_fc_online_time_s,client_fc_online_sent_MiB,server_fc_online_sent_MiB,both_fc_online_sent_MiB"
      printf ",client_bn_online_time_s,server_bn_online_time_s,client_bn_online_sent_MiB,server_bn_online_sent_MiB,both_bn_online_sent_MiB"
      printf ",client_conv_online_time_s,server_conv_online_time_s,client_conv_online_sent_MiB,server_conv_online_sent_MiB,both_conv_online_sent_MiB\n"
    } > "$MAIN"
  fi
  [[ -f "$ABL" ]] || sed 's/^method,/network,variant,delay,rate,/' "$MAIN" | head -1 > "$ABL"
  [[ -f "$NET" ]] || sed 's/^method,/network,delay,rate,/' "$MAIN" | head -1 > "$NET"
  [[ -f "$PROBE" ]] || echo "setting,delay,rate,ping_avg_ms,throughput_mbps" > "$PROBE"
  [[ -f "$HELIKS" ]] || echo "layer,mode,op,h,fh,ci,co,stride,pad,total_online_s,server_online_s,client_sent_MiB,server_sent_MiB,both_sent_MiB,status" > "$HELIKS"
}

row_exists() {
  local file="$1" pattern="$2"
  grep -Fq "$pattern" "$file" 2>/dev/null
}

completed_run_exists() {
  local file="$1" method="$2" input="$3"
  awk -F, -v m="$method" -v i="$input" \
    'NR > 1 && $1 == m && $3 == i && $4 != "NA" {found=1} END {exit found ? 0 : 1}' "$file" 2>/dev/null
}

completed_net_exists() {
  local net="$1" method="$2" input="$3"
  awk -F, -v n="$net" -v m="$method" -v i="$input" \
    'NR > 1 && $1 == n && $4 == m && $6 == i && $7 != "NA" {found=1} END {exit found ? 0 : 1}' "$NET" 2>/dev/null
}

completed_ablation_exists() {
  local net="$1" variant="$2" input="$3"
  awk -F, -v n="$net" -v v="$variant" -v i="$input" \
    'NR > 1 && $1 == n && $2 == v && $7 == i && $8 != "NA" {found=1} END {exit found ? 0 : 1}' "$ABL" 2>/dev/null
}

csv_num() {
  local x="$1"
  [[ -n "$x" ]] && printf "%s" "$x" || printf "NA"
}

sum_num() {
  python3 - "$1" "$2" <<'PY'
import sys, math
def f(x):
    try: return float(x)
    except Exception: return float("nan")
a,b = f(sys.argv[1]), f(sys.argv[2])
print("NA" if math.isnan(a) or math.isnan(b) else f"{a+b:.6g}")
PY
}

extract_sent() {
  local logf="$1" name="$2"
  grep "^${name} data sent " "$logf" 2>/dev/null | tail -1 | awk '{print $5}'
}

extract_phase_sent() {
  local logf="$1" phase="$2"
  grep "^${phase} Online data sent" "$logf" 2>/dev/null | tail -1 | awk '{print $6}'
}

extract_phase_time() {
  local logf="$1" phase="$2"
  grep "^Total time in ${phase} Online" "$logf" 2>/dev/null | tail -1 | awk '{print $(NF-1)}'
}

extract_run_csv_tail() {
  local method="$1" scope="$2" input="$3" ref="$4" clog="$5" slog="$6"
  local total_s label match client_total server_total both_total
  total_s=$(grep "Total time taken" "$clog" 2>/dev/null | tail -1 | awk '{printf "%.3f", $5/1000}')
  label=$(grep "predicted label" "$clog" 2>/dev/null | awk -F= '{print $2}' | head -1 | tr -d ' \r\n')
  [[ -n "$label" ]] || label="NA"
  [[ -n "$ref" ]] || ref="NA"
  if [[ "$ref" == "NA" ]]; then match="REFERENCE"; elif [[ "$label" == "$ref" ]]; then match="MATCH"; else match="FLIP"; fi
  client_total=$(grep "^Total data sent" "$clog" 2>/dev/null | tail -1 | awk '{print $5}')
  server_total=$(grep "^Total data sent" "$slog" 2>/dev/null | tail -1 | awk '{print $5}')
  both_total=$(sum_num "${client_total:-NA}" "${server_total:-NA}")
  printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s" "$method" "$scope" "$input" "$(csv_num "$total_s")" "$label" "$ref" "$match" "$(csv_num "$client_total")" "$(csv_num "$server_total")" "$both_total"
  for c in "${COMPONENTS[@]}"; do
    local cs ss bs
    cs=$(extract_sent "$clog" "$c")
    ss=$(extract_sent "$slog" "$c")
    bs=$(sum_num "${cs:-NA}" "${ss:-NA}")
    printf ",%s,%s,%s" "$(csv_num "$cs")" "$(csv_num "$ss")" "$bs"
  done
  for p in FC BN Conv; do
    local ct st cs ss bs
    ct=$(extract_phase_time "$clog" "$p")
    st=$(extract_phase_time "$slog" "$p")
    cs=$(extract_phase_sent "$clog" "$p")
    ss=$(extract_phase_sent "$slog" "$p")
    bs=$(sum_num "${cs:-NA}" "${ss:-NA}")
    printf ",%s,%s,%s,%s,%s" "$(csv_num "$ct")" "$(csv_num "$st")" "$(csv_num "$cs")" "$(csv_num "$ss")" "$bs"
  done
  printf "\n"
}

run_pair() {
  local method="$1" scope="$2" input_tag="$3" inp="$4" ref="$5" port="$6" bin="$7" extra="$8" out_csv="$9" prefix="${10}" timeout_s="${11:-7200}"
  if completed_run_exists "$out_csv" "$method" "$input_tag"; then
    log "skip $prefix $method $input_tag"
    return
  fi
  cleanup_procs
  sleep 3
  local slog="$LOGDIR/${prefix}_${method}_${input_tag}_server.log"
  local clog="$LOGDIR/${prefix}_${method}_${input_tag}_client.log"
  log "start $prefix $method $input_tag port=$port"
  (cat "$MODEL" | "$bin" r=1 k=12 ell=41 nt=4 p="$port" $extra > "$slog" 2>&1) &
  local spid=$!
  sleep 3
  (cat "$inp" | "$bin" r=2 k=12 ell=41 nt=4 ip=127.0.0.1 p="$port" $extra > "$clog" 2>&1) &
  local cpid=$!
  monitor_pair "$spid" "$cpid" "$timeout_s" "$prefix $method $input_tag"
  extract_run_csv_tail "$method" "$scope" "$input_tag" "$ref" "$clog" "$slog" >> "$out_csv"
  local label total
  label=$(tail -1 "$out_csv" | awk -F, '{print $5}')
  total=$(tail -1 "$out_csv" | awk -F, '{print $4}')
  log "done $prefix $method $input_tag label=$label total=${total}s"
}

monitor_pair() {
  local spid="$1" cpid="$2" timeout_s="$3" tag="$4"
  local one_sided=0
  for _ in $(seq 1 "$timeout_s"); do
    sleep 1
    local sa=0 ca=0
    kill -0 "$spid" 2>/dev/null && sa=1
    kill -0 "$cpid" 2>/dev/null && ca=1
    [[ "$sa" -eq 0 && "$ca" -eq 0 ]] && break
    if [[ "$sa" -ne "$ca" ]]; then
      one_sided=$((one_sided+1))
      if [[ "$one_sided" -ge 60 ]]; then
        log "PEER_EXIT_TIMEOUT $tag"
        kill -9 "$spid" "$cpid" 2>/dev/null || true
        break
      fi
    else
      one_sided=0
    fi
  done
  if kill -0 "$spid" 2>/dev/null || kill -0 "$cpid" 2>/dev/null; then
    log "TIMEOUT $tag"
    kill -9 "$spid" "$cpid" 2>/dev/null || true
  fi
  wait "$spid" 2>/dev/null
  wait "$cpid" 2>/dev/null
}

run_offline() {
  if [[ -f "$OFFLINE" && -s "${CACHE}.party1.bin" && -s "${CACHE}.party2.bin" ]]; then
    log "skip offline v4"
    return
  fi
  cleanup_procs
  rm -f "${CACHE}".party*.bin
  local slog="$LOGDIR/offline_v4_server.log" clog="$LOGDIR/offline_v4_client.log"
  log "start offline cache=$CACHE"
  (cat "$MODEL" | "$CHEETAH_BIN" r=1 k=12 ell=41 nt=4 p=43000 beaver=1 beaver_bn=1 beaver_conv=1 offline_only=1 beaver_cache="$CACHE" > "$slog" 2>&1) &
  local spid=$!
  sleep 3
  (cat "$OPENC_ROOT/pretrained/resnet50_input_scale12_pred249.inp" | "$CHEETAH_BIN" r=2 k=12 ell=41 nt=4 ip=127.0.0.1 p=43000 beaver=1 beaver_bn=1 beaver_conv=1 offline_only=1 beaver_cache="$CACHE" > "$clog" 2>&1) &
  local cpid=$!
  monitor_pair "$spid" "$cpid" 7200 "offline v4"
  local p1 p2
  p1=$(stat -c%s "${CACHE}.party1.bin" 2>/dev/null || echo 0)
  p2=$(stat -c%s "${CACHE}.party2.bin" 2>/dev/null || echo 0)
  {
    echo "method,cache,party1_cache_bytes,party2_cache_bytes,client_fc_offline_MiB,client_bn_offline_MiB,client_conv_offline_MiB,server_fc_offline_MiB,server_bn_offline_MiB,server_conv_offline_MiB,covers"
    echo "ours,$CACHE,$p1,$p2,$(grep '^FC Offline data sent' "$clog" | tail -1 | awk '{print $6}'),$(grep '^BN Offline data sent' "$clog" | tail -1 | awk '{print $6}'),$(grep '^Conv Offline data sent' "$clog" | tail -1 | awk '{print $6}'),$(grep '^FC Offline data sent' "$slog" | tail -1 | awk '{print $6}'),$(grep '^BN Offline data sent' "$slog" | tail -1 | awk '{print $6}'),$(grep '^Conv Offline data sent' "$slog" | tail -1 | awk '{print $6}'),Conv+BN+FC"
  } > "$OFFLINE"
  log "done offline party1=$p1 party2=$p2"
}

set_network() {
  local delay="$1" rate="$2" name="$3"
  cleanup_netem
  if [[ "$delay" == "none" ]]; then
    log "network $name native"
  else
    tc qdisc add dev "$DEV" root netem delay "$delay" rate "$rate"
    log "network $name delay=$delay rate=$rate"
    tc qdisc show dev "$DEV" | tee -a "$RUNLOG"
  fi
}

probe_network() {
  local name="$1" delay="$2" rate="$3"
  row_exists "$PROBE" "$name," && return
  local ping_avg throughput
  ping_avg=$(ping -c 5 -q 127.0.0.1 | awk -F'/' '/rtt/ {print $5}')
  throughput=$(python3 - <<'PY'
import socket, threading, time
HOST='127.0.0.1'; PORT=39291; N=8*1024*1024
ready=threading.Event()
def server():
    s=socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((HOST,PORT)); s.listen(1); ready.set()
    c,_=s.accept(); rec=0
    while rec<N:
        d=c.recv(1024*1024)
        if not d: break
        rec += len(d)
    c.close(); s.close()
t=threading.Thread(target=server); t.start(); ready.wait()
c=socket.socket(); c.connect((HOST,PORT)); buf=b'x'*65536; sent=0; t0=time.time()
while sent<N:
    c.sendall(buf); sent += len(buf)
c.close(); t.join(); print(f"{N*8/(time.time()-t0)/1e6:.3f}")
PY
)
  echo "$name,$delay,$rate,$ping_avg,$throughput" >> "$PROBE"
}

run_main_lan() {
  set_network none native lan
  local idx=0
  declare -A REF
  for e in "${INPUTS[@]}"; do
    local tag="${e%%:*}" inp="${e#*:}" port=$((44000 + idx*20))
    unset OPENCHEETAH_RELU_BW_TABLE
    run_pair cheetah e2e "$tag" "$inp" NA "$port" "$CHEETAH_BIN" "" "$MAIN" main_lan 3600
    REF[$tag]=$(awk -F, -v m=cheetah -v i="$tag" '$1==m && $3==i {print $5}' "$MAIN" | tail -1)
    idx=$((idx+1))
  done
  idx=0
  for e in "${INPUTS[@]}"; do
    local tag="${e%%:*}" inp="${e#*:}" port=$((44200 + idx*20))
    export OPENCHEETAH_RELU_BW_TABLE="$TBL"
    run_pair ours_full e2e "$tag" "$inp" "${REF[$tag]:-NA}" "$port" "$CHEETAH_BIN" "beaver=1 beaver_bn=1 beaver_conv=1 online_only=1 beaver_cache=$CACHE" "$MAIN" main_lan 3600
    idx=$((idx+1))
  done
  idx=0
  for e in "${INPUTS[@]}"; do
    local tag="${e%%:*}" inp="${e#*:}" port=$((44400 + idx*20))
    unset OPENCHEETAH_RELU_BW_TABLE
    run_pair cryptflow2_sci_he e2e "$tag" "$inp" "${REF[$tag]:-NA}" "$port" "$SCI_HE_BIN" "" "$MAIN" main_lan 14400
    idx=$((idx+1))
  done
}

run_ablation() {
  local e="${INPUTS[0]}" tag="${e%%:*}" inp="${e#*:}" ref
  ref=$(awk -F, -v m=cheetah -v i="$tag" '$1==m && $3==i {print $5}' "$MAIN" | tail -1)
  [[ -n "$ref" ]] || ref=465
  declare -a nets=("lan:none:native" "wan2:25ms:100mbit")
  declare -a vars=("A_cheetah::" "B_bw38:$TBL:" "C_beaver_conv_bn:$TBL:beaver=0 beaver_bn=1 beaver_conv=1 online_only=1 beaver_cache=$CACHE" "D_full:$TBL:beaver=1 beaver_bn=1 beaver_conv=1 online_only=1 beaver_cache=$CACHE")
  local nidx=0
  for ns in "${nets[@]}"; do
    IFS=: read -r net delay rate <<< "$ns"
    set_network "$delay" "$rate" "ab_$net"
    probe_network "ab_$net" "$delay" "$rate"
    local vidx=0
    for vs in "${vars[@]}"; do
      IFS=: read -r variant tbl extra <<< "$vs"
      local tmp="$OUT/.abl_tmp.csv"
      head -1 "$MAIN" > "$tmp"
      if completed_ablation_exists "$net" "$variant" "$tag"; then
        log "skip ablation $net $variant $tag"
        vidx=$((vidx+1))
        continue
      fi
      if [[ -n "$tbl" ]]; then export OPENCHEETAH_RELU_BW_TABLE="$tbl"; else unset OPENCHEETAH_RELU_BW_TABLE; fi
      run_pair "$variant" "$variant" "$tag" "$inp" "$ref" $((45000+nidx*200+vidx*20)) "$CHEETAH_BIN" "$extra" "$tmp" "ab_${net}" 3600
      tail -1 "$tmp" | sed "s/^/${net},${variant},${delay},${rate},/" >> "$ABL"
      vidx=$((vidx+1))
    done
    nidx=$((nidx+1))
  done
  cleanup_netem
}

run_network() {
  declare -a nets=("lan:none:native" "wan1:10ms:100mbit" "wan2:25ms:100mbit" "wan3:50ms:40mbit")
  local netidx=0
  declare -A REF
  for e in "${INPUTS[@]}"; do
    local tag="${e%%:*}"
    REF[$tag]=$(awk -F, -v m=cheetah -v i="$tag" '$1==m && $3==i {print $5}' "$MAIN" | tail -1)
  done
  for ns in "${nets[@]}"; do
    IFS=: read -r net delay rate <<< "$ns"
    set_network "$delay" "$rate" "net_$net"
    probe_network "net_$net" "$delay" "$rate"
    local idx=0
    for e in "${INPUTS[@]}"; do
      local tag="${e%%:*}" inp="${e#*:}" tmp="$OUT/.net_tmp.csv"
      head -1 "$MAIN" > "$tmp"
      if completed_net_exists "$net" cheetah "$tag"; then
        log "skip network $net cheetah $tag"
      else
      unset OPENCHEETAH_RELU_BW_TABLE
      run_pair cheetah e2e "$tag" "$inp" "${REF[$tag]:-NA}" $((46000+netidx*400+idx*40)) "$CHEETAH_BIN" "" "$tmp" "net_${net}" 7200
      tail -1 "$tmp" | sed "s/^/${net},${delay},${rate},/" >> "$NET"
      fi
      head -1 "$MAIN" > "$tmp"
      if completed_net_exists "$net" ours_full "$tag"; then
        log "skip network $net ours_full $tag"
      else
      export OPENCHEETAH_RELU_BW_TABLE="$TBL"
      run_pair ours_full e2e "$tag" "$inp" "${REF[$tag]:-NA}" $((46001+netidx*400+idx*40)) "$CHEETAH_BIN" "beaver=1 beaver_bn=1 beaver_conv=1 online_only=1 beaver_cache=$CACHE" "$tmp" "net_${net}" 7200
      tail -1 "$tmp" | sed "s/^/${net},${delay},${rate},/" >> "$NET"
      fi
      idx=$((idx+1))
    done
    netidx=$((netidx+1))
  done
  cleanup_netem
}

run_heliks_layer() {
  local layer="$1" h="$2" fh="$3" ci="$4" co="$5" stride="$6" pad="$7" op="$8" mode="$9" port="${10}"
  row_exists "$HELIKS" "${layer},${mode},${op}," && { log "skip heliks $layer $mode"; return; }
  cleanup_procs
  local slog="$LOGDIR/heliks_${layer}_${mode}_server.log" clog="$LOGDIR/heliks_${layer}_${mode}_client.log"
  log "start heliks $layer mode=$mode op=$op h=$h fh=$fh ci=$ci co=$co"
  (cd "$HELIKS_ROOT" && "$HELIKS_CONV" r=1 nt=4 l=32 p="$port" h="$h" f="$fh" i="$ci" o="$co" s="$stride" pl="$pad" pr="$pad" fp=12 op="$op" > "$slog" 2>&1) &
  local spid=$!
  sleep 2
  (cd "$HELIKS_ROOT" && "$HELIKS_CONV" r=2 nt=4 l=32 ip=127.0.0.1 p="$port" h="$h" f="$fh" i="$ci" o="$co" s="$stride" pl="$pad" pr="$pad" fp=12 op="$op" > "$clog" 2>&1) &
  local cpid=$!
  monitor_pair "$spid" "$cpid" 7200 "heliks $layer $mode"
  local st cs ss status total
  st=$(grep "Total online processing time" "$slog" 2>/dev/null | tail -1 | awk '{print $5/1000000}')
  cs=$(grep "\[Conv\] Client Sent" "$clog" 2>/dev/null | tail -1 | awk '{print $4}')
  ss=$(grep "\[Conv\] Server Sent" "$slog" 2>/dev/null | tail -1 | awk '{print $4}')
  status=$(grep -q "Successful Operation" "$slog" && grep -q "Successful Operation" "$clog" && echo OK || echo FAIL)
  total="${st:-NA}"
  echo "$layer,$mode,$op,$h,$fh,$ci,$co,$stride,$pad,${total:-NA},${st:-NA},${cs:-NA},${ss:-NA},$(sum_num "${cs:-NA}" "${ss:-NA}"),$status" >> "$HELIKS"
  log "done heliks $layer $mode status=$status online=${total}s"
}

run_heliks() {
  declare -a layers=(
    "l01 230 7 3 64 2 0"
    "l02 56 1 64 256 1 0"
    "l03 56 1 64 64 1 0"
    "l04 56 3 64 64 1 1"
    "l05 56 1 256 64 1 0"
    "l06 56 1 256 512 2 0"
    "l07 56 1 256 128 1 0"
    "l08 58 3 128 128 2 0"
    "l09 28 1 128 512 1 0"
    "l10 28 1 512 128 1 0"
    "l11 28 3 128 128 1 1"
    "l12 28 1 512 1024 2 0"
    "l13 28 1 512 256 1 0"
    "l14 30 3 256 256 2 0"
    "l15 14 1 256 1024 1 0"
    "l16 14 1 1024 256 1 0"
    "l17 14 3 256 256 1 1"
    "l18 14 1 1024 2048 2 0"
    "l19 14 1 1024 512 1 0"
    "l20 16 3 512 512 2 0"
    "l21 7 1 512 2048 1 0"
    "l22 7 1 2048 512 1 0"
    "l23 7 3 512 512 1 1"
  )
  local idx=0
  for spec in "${layers[@]}"; do
    read -r layer h fh ci co stride pad <<< "$spec"
    run_heliks_layer "$layer" "$h" "$fh" "$ci" "$co" "$stride" "$pad" 1111 heliks_full $((48000+idx*10))
    run_heliks_layer "$layer" "$h" "$fh" "$ci" "$co" "$stride" "$pad" 1101 cryptflow2_convhe $((48001+idx*10))
    idx=$((idx+1))
  done
}

write_summaries() {
  python3 - "$MAIN" "$MAIN_SUM" "$OFFLINE" "$AMORT" <<'PY'
import csv, math, sys, os
main, main_sum, offline, amort = sys.argv[1:5]
rows=list(csv.DictReader(open(main, newline=""))) if os.path.exists(main) else []
num_cols=[c for c in rows[0].keys() if rows and (c.endswith("_MiB") or c.endswith("_s"))]
with open(main_sum,"w",newline="") as f:
    w=csv.writer(f); w.writerow(["method","scope","n","match",*["avg_"+c for c in num_cols]])
    for key in [] if not rows else sorted({(r["method"],r["scope"]) for r in rows}):
        rs=[r for r in rows if (r["method"],r["scope"])==key and r["total_s_client"]!="NA"]
        if not rs: continue
        match="REFERENCE" if key[0]=="cheetah" else f"{sum(r['match']=='MATCH' for r in rs)}/{len(rs)}"
        vals=[]
        for c in num_cols:
            xs=[]
            for r in rs:
                try: xs.append(float(r[c]))
                except Exception: pass
            vals.append("" if not xs else f"{sum(xs)/len(xs):.3f}")
        w.writerow([key[0],key[1],len(rs),match,*vals])
off_comm=None
cache=0
if os.path.exists(offline):
    rs=list(csv.DictReader(open(offline, newline="")))
    if rs:
        r=rs[0]; cache=(int(r["party1_cache_bytes"])+int(r["party2_cache_bytes"]))/1024/1024
        vals=[]
        for k,v in r.items():
            if k.endswith("_MiB"):
                try: vals.append(float(v))
                except Exception: pass
        off_comm=sum(vals) if vals else None
online=None
ours=[r for r in rows if r["method"]=="ours_full" and r["scope"]=="e2e"]
if ours:
    vals=[float(r["both_total_sent_MiB"]) for r in ours if r["both_total_sent_MiB"]!="NA"]
    online=sum(vals)/len(vals) if vals else None
with open(amort,"w",newline="") as f:
    w=csv.writer(f); w.writerow(["queries","online_both_sent_MiB","offline_cache_MiB","offline_comm_MiB","amortized_comm_MiB"])
    for q in [1,5,10,20,50,100]:
        if online is None or off_comm is None:
            w.writerow([q,online or "",f"{cache:.3f}","",""])
        else:
            w.writerow([q,f"{online:.3f}",f"{cache:.3f}",f"{off_comm:.3f}",f"{online+off_comm/q:.3f}"])
PY
}

main() {
  init_csvs
  log "full rerun start"
  run_offline
  write_summaries
  run_main_lan
  write_summaries
  run_heliks
  run_ablation
  run_network
  write_summaries
  cleanup_netem
  log "full rerun done"
  echo FULL_RERUN_DONE
}

main "$@"
