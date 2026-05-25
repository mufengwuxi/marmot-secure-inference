#!/usr/bin/env bash
set -uo pipefail
cd /root/OpenCheetah-main
CACHE=${CACHE:-/tmp/r50split_exp}
SLOG=${SLOG:-/tmp/r50_offline_exp_server.log}
CLOG=${CLOG:-/tmp/r50_offline_exp_client.log}
PORT=${PORT:-32400}
BIN=./build-cmpot-noavx512/bin/resnet50-cheetah

pkill -9 -f "build-cmpot-noavx512/bin/resnet50-cheetah" 2>/dev/null || true
sleep 1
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
WALL=$(awk -v a="$T0" -v b="$T1" "BEGIN{printf \"%.3f\", b-a}")

echo "RC: server=$src client=$crc"
echo "WALLCLOCK_S=$WALL"
ls -la "${CACHE}".party*.bin 2>/dev/null
echo "==CLIENT BEAVER SUMMARY=="
grep -E "Total time in|Offline data sent|Online data sent|Saved Beaver" "$CLOG" 2>/dev/null
echo "==SERVER BEAVER SUMMARY=="
grep -E "Total time in|Offline data sent|Online data sent|Saved Beaver" "$SLOG" 2>/dev/null
echo OFFLINE_DONE
