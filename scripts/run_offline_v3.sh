#!/usr/bin/env bash
set -uo pipefail
cd /root/OpenCheetah-main
CACHE=/tmp/r50split_v3
SLOG=/tmp/r50_offline_v3_server.log
CLOG=/tmp/r50_offline_v3_client.log

pkill -9 -x resnet50-cheetah 2>/dev/null
sleep 2
rm -f "$SLOG" "$CLOG" "${CACHE}".party*.bin

(
  cat pretrained/resnet50_model_scale12.inp \
  | ./build-cmpot/bin/resnet50-cheetah \
      r=1 k=12 ell=41 nt=4 p=32200 \
      beaver=1 beaver_bn=1 beaver_conv=1 offline_only=1 beaver_cache="$CACHE" \
  > "$SLOG" 2>&1
) &
spid=$!
sleep 2
(
  cat pretrained/resnet50_input_scale12_pred249.inp \
  | ./build-cmpot/bin/resnet50-cheetah \
      r=2 k=12 ell=41 nt=4 ip=127.0.0.1 p=32200 \
      beaver=1 beaver_bn=1 beaver_conv=1 offline_only=1 beaver_cache="$CACHE" \
  > "$CLOG" 2>&1
) &
cpid=$!
wait $spid; src=$?
wait $cpid; crc=$?
echo "RC: server=$src client=$crc"
ls -la "${CACHE}".party*.bin 2>/dev/null
grep "Saved Beaver" "$CLOG" "$SLOG" 2>/dev/null
echo OFFLINE_DONE
