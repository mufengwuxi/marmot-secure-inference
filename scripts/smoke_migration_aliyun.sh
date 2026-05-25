#!/usr/bin/env bash
set -uo pipefail

cd /root/OpenCheetah-main

OUT=/root/migration_smoke
mkdir -p "$OUT"
pkill -9 -x resnet50-cheetah 2>/dev/null || true
sleep 2

export OPENCHEETAH_RELU_BW_TABLE=/root/relu_bw_all38.tbl
extra="beaver=1 beaver_bn=1 beaver_conv=1 online_only=1 beaver_cache=/tmp/r50split_v3"

(cat pretrained/resnet50_model_scale12.inp \
  | ./build-cmpot/bin/resnet50-cheetah r=1 k=12 ell=41 nt=4 p=34200 $extra \
  > "$OUT/val_1_server.log" 2>&1) &
spid=$!

sleep 3

(cat /root/imagenet_robust/inps/ILSVRC2012_val_00000001.inp \
  | ./build-cmpot/bin/resnet50-cheetah r=2 k=12 ell=41 nt=4 ip=127.0.0.1 p=34200 $extra \
  > "$OUT/val_1_client.log" 2>&1) &
cpid=$!

for _ in $(seq 1 300); do
  sleep 1
  kill -0 "$spid" 2>/dev/null || break
done

if kill -0 "$spid" 2>/dev/null; then
  echo TIMEOUT
  kill -9 "$spid" "$cpid" 2>/dev/null || true
fi

wait "$spid"; src=$?
wait "$cpid"; crc=$?
echo "RC server=$src client=$crc"
grep -E 'predicted label|Total time taken|Total data sent|MatMul data sent|FC Online data sent|Total time in FC Online|Time in sec for FC online|Loaded Beaver cache|missing precomputed|not found|Illegal instruction' \
  "$OUT/val_1_client.log" "$OUT/val_1_server.log" 2>/dev/null || true
