#!/usr/bin/env bash
# AX compare: Cheetah original (A) vs our full opt (X)
# 4 inputs x 2 schemes x 3 reps = 24 runs
set -uo pipefail
cd /root/OpenCheetah-main
OUT=/root/AX_compare
mkdir -p "$OUT"
RESULT=$OUT/results.csv
> "$RESULT"
echo "scheme,input,rep,total_s,total_MiB,conv_s,conv_MiB,bn_offline_MiB,bn_online_s,bn_online_MiB,relu_s,relu_MiB,trunc_s,trunc_MiB,mp_s,mp_MiB,fc_MiB,rcot,label" > "$RESULT"

MODEL=pretrained/resnet50_model_scale12.inp
TBL=/root/relu_bw_mixed_recommended.tbl

declare -a INPUTS=(
  "pred249:/root/OpenCheetah-main/pretrained/resnet50_input_scale12_pred249.inp"
  "val_1:/root/imagenet_robust/inps/ILSVRC2012_val_00000001.inp"
  "val_2:/root/imagenet_robust/inps/ILSVRC2012_val_00000002.inp"
  "val_3:/root/imagenet_robust/inps/ILSVRC2012_val_00000003.inp"
)

run_one() {
  scheme=$1; inp_tag=$2; inp=$3; rep=$4; port=$5
  SLOG="$OUT/${scheme}_${inp_tag}_r${rep}_server.log"
  CLOG="$OUT/${scheme}_${inp_tag}_r${rep}_client.log"
  pkill -9 -f resnet50-cheetah 2>/dev/null
  sleep 5
  unset OPENCHEETAH_RELU_BW_TABLE OPENCHEETAH_MAXPOOL_BW OPENCHEETAH_RELU_SHARE_DUMP_DIR

  if [ "$scheme" = "A_cheetah" ]; then
    extra=""    # 全部 cheetah 默认
  else
    # X_ours: full opt
    extra="beaver_bn=1 beaver_conv=1 online_only=1 beaver_cache=/tmp/r50split_v2"
    export OPENCHEETAH_RELU_BW_TABLE="$TBL"
    export OPENCHEETAH_MAXPOOL_BW=35
  fi

  (cat $MODEL | ./build-cmpot/bin/resnet50-cheetah r=1 k=12 ell=41 nt=4 p=$port $extra > "$SLOG" 2>&1) &
  spid=$!; sleep 3
  (cat "$inp" | ./build-cmpot/bin/resnet50-cheetah r=2 k=12 ell=41 nt=4 ip=127.0.0.1 p=$port $extra > "$CLOG" 2>&1) &
  cpid=$!
  for i in $(seq 1 250); do sleep 1; kill -0 $spid 2>/dev/null || break; done
  if kill -0 $spid 2>/dev/null; then echo "TIMEOUT $scheme $inp_tag rep$rep"; kill -9 $spid $cpid 2>/dev/null; sleep 2; fi
  wait $spid 2>/dev/null; wait $cpid 2>/dev/null

  total_s=$(grep "Total time taken" "$CLOG" | awk "{printf \"%.2f\", \$5/1000}")
  total_MiB=$(grep "^Total data sent" "$CLOG" | awk "{print \$5}")
  conv_s=$(grep "^Total time in Conv " "$CLOG" | awk "{print \$6}")
  conv_MiB=$(grep "^Conv data sent " "$CLOG" | awk "{print \$5}")
  bn_off_MiB=$(grep "BN Offline data sent" "$CLOG" | awk "{print \$6}")
  bn_on_s=$(grep "Total time in BN Online" "$CLOG" | awk "{print \$7}")
  bn_on_MiB=$(grep "BN Online data sent" "$CLOG" | awk "{print \$6}")
  relu_s=$(grep "^Total time in Relu " "$CLOG" | awk "{print \$6}")
  relu_MiB=$(grep "^Relu data sent " "$CLOG" | awk "{print \$5}")
  trunc_s=$(grep "^Total time in Truncation " "$CLOG" | awk "{print \$6}")
  trunc_MiB=$(grep "^Truncation data sent " "$CLOG" | awk "{print \$5}")
  mp_s=$(grep "^Total time in MaxPool " "$CLOG" | awk "{print \$6}")
  mp_MiB=$(grep "^Maxpool data sent " "$CLOG" | awk "{print \$5}")
  fc_MiB=$(grep "^MatMul data sent " "$CLOG" | awk "{print \$5}")
  rcot=$(grep "RCOT" "$CLOG" | awk "{print \$4}" | head -1)
  label=$(grep "predicted label" "$CLOG" | awk -F= "{print \$2}" | head -1 | tr -d " \r\n")

  echo "${scheme},${inp_tag},${rep},${total_s},${total_MiB},${conv_s},${conv_MiB},${bn_off_MiB},${bn_on_s},${bn_on_MiB},${relu_s},${relu_MiB},${trunc_s},${trunc_MiB},${mp_s},${mp_MiB},${fc_MiB},${rcot},${label}" >> "$RESULT"
  echo "OK ${scheme} ${inp_tag} rep${rep}: label=${label} total=${total_s}s comm=${total_MiB}MiB"
}

# Port allocation: 30000 + 50*idx, idx ranges 0..23
idx=0
for scheme in A_cheetah X_ours; do
  for entry in "${INPUTS[@]}"; do
    inp_tag="${entry%%:*}"
    inp_path="${entry#*:}"
    for rep in 1 2 3; do
      port=$((30000 + 50*idx))
      run_one "$scheme" "$inp_tag" "$inp_path" "$rep" "$port"
      idx=$((idx+1))
    done
  done
done

echo
echo "=== final ==="
cat $RESULT
echo
echo ALL_DONE