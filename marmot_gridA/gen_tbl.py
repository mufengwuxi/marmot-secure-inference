#!/usr/bin/env python3
"""
Generate per-layer ReLU bit-width .tbl from calibration CSV.

Inputs:
  --maxabs CSV with columns: input,relu_idx,shape,n,max_abs,bits  (one row per (image,layer))
  --alpha (>=1.0)  inflation factor on max_abs
  --m     (>=0)    safety margin in bits
  --mode  one of {raw, perlayer_bucket, bucketup_worst}
            raw: ell_i = 1 + ceil(log2(B_i+1)) + m, written verbatim
            perlayer_bucket: ell_i bucketed to nearest higher radix-aligned bucket per Table II
            bucketup_worst: use worst-layer ell_i bucketed up, applied uniformly to all layers
  --out   output .tbl path
  --report  optional: emit JSON sidecar with cost summary

Aggregation across images: take per-layer max(max_abs) over all images in CSV
(simulating calibration over a multi-image set).
"""
import argparse, csv, json, math, os, sys

# Table II bucket map (Marmot paper, ResNet-50 truncation path, f=12, o=18, radix b=4)
# ell_eff bucket -> compare bits
BUCKETS = [
    (range(41, 38, -1), 20),  # 41,40,39
    (range(38, 34, -1), 16),  # 38,37,36,35
    (range(34, 30, -1), 12),  # 34,33,32,31
    (range(30, 26, -1), 8),   #  30,29,28,27
    (range(26, 22, -1), 4),   #  26,25,24,23
]

def bucket_compare_bits(ell):
    ell = int(ell)
    for r, cb in BUCKETS:
        for v in r:
            if v == ell:
                return cb
    return None  # outside table

def bucket_up(ell):
    """Return the upper edge of the smallest bucket that contains ell.
    Buckets share a compare-bit cost; we pick the upper edge for headroom (matches paper's choice of 38 for the {35..38} bucket)."""
    ell = int(ell)
    if ell <= 23:
        return 23
    for r, _ in BUCKETS:  # iterates high-bucket first
        rl = list(r)
        lo, hi = min(rl), max(rl)
        if lo <= ell <= hi:
            return hi
    if ell <= 26:
        return 26
    return ell  # > 41, out of bound  # caller should treat as out-of-bound
    # walk down through buckets, return min ell in bucket >= ell
    for r, _ in reversed(BUCKETS):  # 23..41 ascending
        for v in sorted(r):
            if v >= ell:
                return v
    return ell

def calc_ell(max_abs, alpha, m):
    B = math.ceil(alpha * max_abs)
    return 1 + math.ceil(math.log2(B + 1)) + m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--maxabs', required=True)
    ap.add_argument('--alpha', type=float, required=True)
    ap.add_argument('--m', type=int, required=True)
    ap.add_argument('--mode', choices=['raw', 'perlayer_bucket', 'bucketup_worst'], required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--report', default=None)
    args = ap.parse_args()

    # aggregate per-layer max_abs across images
    per_layer_max = {}
    with open(args.maxabs) as f:
        r = csv.DictReader(f)
        for row in r:
            li = int(row['relu_idx'])
            ma = int(row['max_abs'])
            if li not in per_layer_max or ma > per_layer_max[li]:
                per_layer_max[li] = ma

    layers = sorted(per_layer_max.keys())
    raw_ell = {li: calc_ell(per_layer_max[li], args.alpha, args.m) for li in layers}
    worst_ell = max(raw_ell.values())

    if args.mode == 'raw':
        sel = dict(raw_ell)
    elif args.mode == 'perlayer_bucket':
        sel = {li: bucket_up(v) for li, v in raw_ell.items()}
    elif args.mode == 'bucketup_worst':
        bu = bucket_up(worst_ell)
        sel = {li: bu for li in layers}

    # write .tbl
    with open(args.out, 'w') as f:
        f.write(f'# alpha={args.alpha} m={args.m} mode={args.mode} worst_raw_ell={worst_ell}\n')
        for li in layers:
            f.write(f'{li} {sel[li]} # max_abs={per_layer_max[li]} raw_ell={raw_ell[li]}\n')

    # report
    cb_per_layer = {li: bucket_compare_bits(sel[li]) for li in layers}
    sum_cb = sum(v for v in cb_per_layer.values() if v is not None)
    rep = {
        'alpha': args.alpha, 'm': args.m, 'mode': args.mode,
        'n_layers': len(layers),
        'worst_raw_ell': worst_ell,
        'min_ell': min(sel.values()),
        'max_ell': max(sel.values()),
        'unique_ell': sorted(set(sel.values())),
        'unique_compare_bits': sorted({v for v in cb_per_layer.values() if v is not None}),
        'sum_compare_bits': sum_cb,
        'out': args.out,
    }
    print(json.dumps(rep))
    if args.report:
        with open(args.report, 'w') as f:
            json.dump(rep, f, indent=2)

if __name__ == '__main__':
    main()
