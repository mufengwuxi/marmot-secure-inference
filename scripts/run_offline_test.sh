#!/usr/bin/env bash
set -uo pipefail
cd /root/OpenCheetah-main
CACHE=${CACHE:-/tmp/r50split_t}
SLOG=${SLOG:-/tmp/r50_t_server.log}
CLOG=${CLOG:-/tmp/r50_t_client.log}
PORT=${PORT:-33700}
BIN=./build-cmpot/bin/resnet50-cheetah
export HEXL_DISABLE_AVX512DQ=1
export HEXL_DISABLE_AVX512IFMA=1
export HEXL_DISABLE_AVX512VBMI2=1

pkill -9 -f "build-cmpot/bin/resnet50-cheetah" 2>/dev/null
sleep 2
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
echo "RC: server=$src client=$crc WALL_S=$WALL"
ls -la "${CACHE}".party*.bin 2>/dev/null || echo NO_CACHE
echo "==CLIENT TAIL=="; tail -25 "$CLOG"
echo "==SERVER TAIL=="; tail -25 "$SLOG"
