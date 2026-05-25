#!/usr/bin/env bash
set -euo pipefail
pkill -f resnet50-cheetah || true
rm -f /tmp/r50_server_final4.log /tmp/r50_client_final4.log
(
  cat /root/OpenCheetah-main/pretrained/resnet50_model_scale12.inp \
  | /root/OpenCheetah-main/build/bin/resnet50-cheetah r=1 k=12 ell=41 nt=4 p=32133 beaver_bn=1 \
  > /tmp/r50_server_final4.log 2>&1
) &
server_pid=$!
sleep 2
(
  cat /root/OpenCheetah-main/pretrained/resnet50_input_scale12_pred249.inp \
  | /root/OpenCheetah-main/build/bin/resnet50-cheetah r=2 k=12 ell=41 nt=4 ip=127.0.0.1 p=32133 beaver_bn=1 \
  > /tmp/r50_client_final4.log 2>&1
) &
client_pid=$!
wait "$server_pid"
server_rc=$?
wait "$client_pid"
client_rc=$?
echo SERVER_RC:$server_rc
echo CLIENT_RC:$client_rc
echo ====CLIENT_LAST====
tail -120 /tmp/r50_client_final4.log
echo ====SERVER_LAST====
tail -60 /tmp/r50_server_final4.log