#!/usr/bin/env bash
# Final config: Beaver linear (Conv+BN+FC) + bw=38_all, no maxpool opt.
# val_1/2/3, 1 rep each.
set -uo pipefail
cd /root/OpenCheetah-main
OUT=/root/final_bw38_fc_check
mkdir -p "$OUT"
RESULT=$OUT/results.csv
> "$RESULT"
echo "input,total_s,total_MiB,relu_MiB,mp_MiB,fc_MiB,label,baseline" > "$RESULT"

MODEL=pretrained/resnet50_model_scale12.inp
TBL=/root/relu_bw_all38.tbl
CACHE=/tmp/r50split_v3

declare -a INPUTS=(
  "val_1:/root/imagenet_robust/inps/ILSVRC2012_val_00000001.inp:465"
  "val_2:/root/imagenet_robust/inps/ILSVRC2012_val_00000002.inp:672"
  "val_3:/root/imagenet_robust/inps/ILSVRC2012_val_00000003.inp:231"
)

idx=0
for entry in "${INPUTS[@]}"; do
  inp_tag="${entry%%:*}"
  rest="${entry#*:}"
  inp_path="${rest%%:*}"
  baseline="${rest##*:}"
  port=$((32400 + 50*idx))
  SLOG="$OUT/${inp_tag}_server.log"
  CLOG="$OUT/${inp_tag}_client.log"
  pkill -9 -x resnet50-cheetah 2>/dev/null
  sleep 5
  unset OPENCHEETAH_MAXPOOL_BW OPENCHEETAH_RELU_SHARE_DUMP_DIR
  export OPENCHEETAH_RELU_BW_TABLE="$TBL"
  extra="beaver=1 beaver_bn=1 beaver_conv=1 online_only=1 beaver_cache=$CACHE"

  (cat $MODEL | ./build-cmpot/bin/resnet50-cheetah r=1 k=12 ell=41 nt=4 p=$port $extra > "$SLOG" 2>&1) &
  spid=$!; sleep 3
  (cat "$inp_path" | ./build-cmpot/bin/resnet50-cheetah r=2 k=12 ell=41 nt=4 ip=127.0.0.1 p=$port $extra > "$CLOG" 2>&1) &
  cpid=$!
  for i in $(seq 1 250); do sleep 1; kill -0 $spid 2>/dev/null || break; done
  if kill -0 $spid 2>/dev/null; then echo "TIMEOUT $inp_tag"; kill -9 $spid $cpid 2>/dev/null; sleep 2; fi
  wait $spid 2>/dev/null; wait $cpid 2>/dev/null

  total_s=$(grep "Total time taken" "$CLOG" | awk "{printf \"%.2f\", \$5/1000}")
  total_MiB=$(grep "^Total data sent" "$CLOG" | awk "{print \$5}")
  relu_MiB=$(grep "^Relu data sent " "$CLOG" | awk "{print \$5}")
  mp_MiB=$(grep "^Maxpool data sent " "$CLOG" | awk "{print \$5}")
  fc_MiB=$(grep "^MatMul data sent " "$CLOG" | awk "{print \$5}")
  label=$(grep "predicted label" "$CLOG" | awk -F= "{print \$2}" | head -1 | tr -d " \r\n")

  echo "${inp_tag},${total_s},${total_MiB},${relu_MiB},${mp_MiB},${fc_MiB},${label},${baseline}" >> "$RESULT"
  if [ "$label" = "$baseline" ]; then verdict=MATCH; else verdict=FLIP; fi
  echo "OK ${inp_tag}: label=${label} baseline=${baseline} ${verdict} total=${total_s}s comm=${total_MiB}MiB fc=${fc_MiB}MiB"
  idx=$((idx+1))
done

echo
echo "=== final ==="
cat $RESULT
echo ALL_DONE
