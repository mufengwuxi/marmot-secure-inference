#!/usr/bin/env bash
# Patch MaxPool funcMaxMPC to optionally use approx ReLU with effective_bw
# Activated by OPENCHEETAH_MAXPOOL_BW env var (e.g. 35)
# Rebuild required after applying.
set -euo pipefail
F=/root/OpenCheetah-main/SCI/src/NonLinear/maxpool.h
[ -f "$F.bak_maxpool_bw" ] || cp "$F" "$F.bak_maxpool_bw"
cp "$F.bak_maxpool_bw" "$F"

python3 - "$F" <<PYEOF
import re, sys
P = sys.argv[1]
src = open(P).read()
# Insert env-var read at top of funcMaxMPC
new_top = """  void funcMaxMPC(int rows, int cols, type *inpArr, type *maxi, type *maxiIdx,
                  bool computeMaxIdx = false) {
    int maxpool_bw = -1;
    {
      const char *e = std::getenv("OPENCHEETAH_MAXPOOL_BW");
      if (e != nullptr && *e != 0) maxpool_bw = std::atoi(e);
    }
    const bool use_approx_mp = (maxpool_bw > 0);
    type *max_temp = new type[rows];"""
old_top = """  void funcMaxMPC(int rows, int cols, type *inpArr, type *maxi, type *maxiIdx,
                  bool computeMaxIdx = false) {
    type *max_temp = new type[rows];"""
assert old_top in src, "anchor old_top not found"
src = src.replace(old_top, new_top)

# Replace RING relu call
old_call = """relu_oracle->relu(max_temp, compare_with, rows);"""
new_call = """relu_oracle->relu(max_temp, compare_with, rows,
                            nullptr, false, false, use_approx_mp,
                            maxpool_bw);"""
assert old_call in src, "anchor old_call not found"
src = src.replace(old_call, new_call)
open(P,"w").write(src)
print("patched", P)
PYEOF

# Make sure cstdlib for getenv/atoi is included (relu-ring.h has it transitively but be safe)
grep -q "<cstdlib>" "$F" || sed -i "/^#include.*relu-interface/a #include <cstdlib>" "$F"

echo "=== patched function head ==="
sed -n "85,120p" "$F"