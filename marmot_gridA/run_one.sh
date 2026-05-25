#!/usr/bin/env bash
# Plain-mode resnet50-cheetah runner with proper cleanup + server-ready polling.
# Usage: run_one.sh <tag> <input_inp> <port> [<tbl_path>] [<extra_flags>]
set -uo pipefail
cd /root/OpenCheetah-main || exit 1
tag=$1; inp=$2; port=$3; tbl=${4:-}; extra=${5:-}
OUT=/root/marmot_gridA/runs/$tag
mkdir -p "$OUT"
SLOG=$OUT/server.log
CLOG=$OUT/client.log

# Cleanup: kill by truncated comm (15 chars) to handle kernel TASK_COMM_LEN
pkill -9 -x resnet50-cheeta 2>/dev/null || true
sleep 2

if [ -n "$tbl" ]; then export OPENCHEETAH_RELU_BW_TABLE="$tbl"; else unset OPENCHEETAH_RELU_BW_TABLE; fi
export HEXL_DISABLE_AVX512=1
export HEXL_DISABLE_AVX512DQ=1
export HEXL_DISABLE_AVX512IFMA=1
export HEXL_DISABLE_AVX512VBMI2=1

(cat /root/OpenCheetah-main/pretrained/resnet50_model_scale12.inp   | ./build-cmpot-noavx512/bin/resnet50-cheetah r=1 k=12 ell=41 nt=4 p=$port $extra   > "$SLOG" 2>&1) &
spid=$!

# Wait for server to bind $port (avoids client TCP self-connect race)
for i in $(seq 1 30); do
  if ss -tln 2>/dev/null | grep -q ":$port "; then break; fi
  if ! kill -0 $spid 2>/dev/null; then echo SERVER_DIED; tail -10 "$SLOG"; exit 2; fi
  sleep 1
done

(cat "$inp"   | ./build-cmpot-noavx512/bin/resnet50-cheetah r=2 k=12 ell=41 nt=4 ip=127.0.0.1 p=$port $extra   > "$CLOG" 2>&1) &
cpid=$!
for i in $(seq 1 600); do sleep 1; kill -0 $spid 2>/dev/null || break; done
if kill -0 $spid 2>/dev/null; then echo TIMEOUT_$tag; kill -9 $spid $cpid 2>/dev/null; sleep 2; fi
wait $spid 2>/dev/null; wait $cpid 2>/dev/null

total_s=$(grep 'Total time taken' "$CLOG" | awk '{printf "%.2f", $5/1000}')
total_MiB=$(grep '^Total data sent' "$CLOG" | awk '{print $5}')
relu_MiB=$(grep '^Relu data sent' "$CLOG" | awk '{print $5}')
mp_MiB=$(grep '^Maxpool data sent' "$CLOG" | awk '{print $5}')
label=$(grep 'predicted label' "$CLOG" | awk -F= '{print $2}' | head -1 | tr -d ' \r\n')
echo "$tag,$label,$total_s,$total_MiB,$relu_MiB,$mp_MiB,$tbl"
