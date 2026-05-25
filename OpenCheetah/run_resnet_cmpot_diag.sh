#!/bin/bash
set -u

cd /root/OpenCheetah-main || exit 1

prefix="${1:-diag}"
cmpot_port="${2:-23000}"
nt="${3:-1}"

pkill -f 'build-cmpot/bin/resnet50-cheetah' >/dev/null 2>&1 || true
rm -f "/tmp/${prefix}_server.log" "/tmp/${prefix}_client.log" \
      "/tmp/${prefix}_server.rc" "/tmp/${prefix}_client.rc"

(
  build-cmpot/bin/resnet50-cheetah \
    r=1 p=32000 ip=127.0.0.1 nt="${nt}" \
    cmpot=1 cmpot_ip=127.0.0.1 cmpot_port="${cmpot_port}" \
    < pretrained/resnet50_model_scale12.inp \
    > "/tmp/${prefix}_server.log" 2>&1
  printf "%s" "$?" > "/tmp/${prefix}_server.rc"
) &

sleep 3

(
  build-cmpot/bin/resnet50-cheetah \
    r=2 p=32000 ip=127.0.0.1 nt="${nt}" \
    cmpot=1 cmpot_ip=127.0.0.1 cmpot_port="${cmpot_port}" \
    < pretrained/resnet50_input_scale12_pred249.inp \
    > "/tmp/${prefix}_client.log" 2>&1
  printf "%s" "$?" > "/tmp/${prefix}_client.rc"
) &

echo "started prefix=${prefix} cmpot_port=${cmpot_port} nt=${nt}"
