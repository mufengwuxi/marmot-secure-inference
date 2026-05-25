#!/usr/bin/env bash
set -uo pipefail
NET=${NET:-lan}
PORT=${PORT:-33800}
CACHE=${CACHE:-/tmp/r50split_n}
SLOG=${SLOG:-/tmp/r50_n_server.log}
CLOG=${CLOG:-/tmp/r50_n_client.log}
DEV=${DEV:-lo}

# Only kill processes on our specific PORT, not any resnet50-cheetah
pkill -9 -f "p=$PORT" 2>/dev/null
sleep 1

tc qdisc del dev "$DEV" root 2>/dev/null
case "$NET" in
  lan)  ;;
  wan1) tc qdisc add dev "$DEV" root netem delay 10ms rate 100mbit ;;
  wan2) tc qdisc add dev "$DEV" root netem delay 25ms rate 100mbit ;;
  wan3) tc qdisc add dev "$DEV" root netem delay 50ms rate 40mbit ;;
  *) echo "unknown NET=$NET"; exit 2 ;;
esac

cd /root/OpenCheetah-main
BIN=./build-cmpot/bin/resnet50-cheetah
export HEXL_DISABLE_AVX512DQ=1
export HEXL_DISABLE_AVX512IFMA=1
export HEXL_DISABLE_AVX512VBMI2=1

rm -f "$SLOG" "$CLOG" "${CACHE}".party*.bin

T0=$(date +%s.%N)
(
  cat pretrained/resnet50_model_scale12.inp \
  | $BIN r=1 k=12 ell=41 nt=4 p=$PORT \
      beaver=1 beaver_bn=1 beaver_conv=1 offline_only=1 beaver_cache="$CACHE" \
  > "$SLOG" 2>&1
) &
spid=$!
sleep 1
(
  cat pretrained/resnet50_input_scale12_pred249.inp \
  | $BIN r=2 k=12 ell=41 nt=4 ip=127.0.0.1 p=$PORT \
      beaver=1 beaver_bn=1 beaver_conv=1 offline_only=1 beaver_cache="$CACHE" \
  > "$CLOG" 2>&1
) &
cpid=$!
wait $spid; src=$?
wait $cpid; crc=$?
T1=$(date +%s.%N)
WALL=$(awk -v a="$T0" -v b="$T1" 'BEGIN{printf "%.3f", b-a}')

tc qdisc del dev "$DEV" root 2>/dev/null

echo "NET=$NET RC: server=$src client=$crc WALL_S=$WALL"
if [ -f "${CACHE}.party1.bin" ] && [ -f "${CACHE}.party2.bin" ]; then
  echo "STATUS=OK"
else
  echo "STATUS=FAIL"
fi
grep -E "Total time in|Offline data sent" "$CLOG" | sed "s/^/CLIENT_/"
grep -E "Total time in|Offline data sent" "$SLOG" | sed "s/^/SERVER_/"
