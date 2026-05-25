# Marmot

**Adaptive Bit-Width and Offline Precomputation for Two-Party Secure Inference**

This repository is the artifact accompanying the paper
*"Marmot: Adaptive Bit-Width and Offline Precomputation for Two-Party Secure Inference"*.
It contains the modified protocol implementations, end-to-end orchestration scripts, and
analysis utilities used to produce the paper's results.

## Overview

Marmot is a two-party secure neural-inference system that lowers the **online**
(request-path) cost of evaluating deep networks under the standard
semi-honest two-party model. Two protocol-level optimizations are integrated end to end:

1. **Offline precomputation for linear layers.** The input-independent part of
   convolution, batch normalization, and fully connected layers is moved to the
   offline phase, so each online linear-layer execution reduces to a single
   masked exchange.
2. **Per-layer adaptive comparison bit-widths.** ReLU/MaxPool comparison
   protocols use bit-widths chosen from measured per-layer ranges rather than
   a single conservative width applied across the whole network.

On ResNet-50 over LAN, Marmot finishes online inference in **19.15 s** with
**794.80 MiB** of online traffic — 2.67× faster than Cheetah (USENIX Security '22)
with 59.0% less communication, 13.27× faster than CrypTFlow2 (CCS '20), 12.14×
faster than HELiKs (CCS '23), and 5.76× faster than DELPHI (USENIX Security '20).
Similar speedups hold on SqueezeNet and DenseNet-121 across LAN and three
emulated WAN settings.

## Repository layout

```
.
├── delphi/             Modified DELPHI protocol (Rust + Python)
├── OpenCheetah/        Modified Cheetah-based linear/nonlinear protocols + networks/, scripts/, patches
├── HELiKs/             Modified HELiKs HE linear-algebra kernels (baseline integration)
├── 2PC_eq_cmp/         Adaptive-bit-width equality/comparison primitives (C++)
├── marmot_gridA/       Grid-search experiment scripts for the adaptive-bit-width sweep
├── configs/            ReLU bit-width tables used in the paper (relu_bw_*.tbl)
└── scripts/            Top-level orchestration & analysis scripts (run_*.sh, build_*.sh,
                        aggregate.py, amortize.py, reframe.py, final_analysis.py, ...)
```

Pretrained model files used by the OpenCheetah-based binaries live under
`OpenCheetah/pretrained/` (`resnet50_model_scale12.inp`,
`densenet121_model_scale12.inp`, `sqnet_model_scale12.inp`).

## Building

Each modified upstream tree retains its original build system; refer to
the per-subtree READMEs for the canonical instructions. The high-level
flow used in the paper's evaluation:

```bash
# OpenCheetah / SCI (C++)
cd OpenCheetah && mkdir -p build && cd build
cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_NETWORKS=ON ..
make -j$(nproc) resnet50-cheetah resnet50-SCI_HE

# HELiKs (C++)
cd HELiKs && bash build_sci.sh

# DELPHI (Rust + Python preprocessing)
cd delphi/rust && cargo build --release
# DELPHI also depends on a libtorch install; see delphi/README.md.

# Adaptive comparison primitives (C++)
cd 2PC_eq_cmp && cmake -B build && cmake --build build -j
```

The pre-built `scripts/build_all.sh` chains these stages on a single Ubuntu 22.04
host the way the paper's measurements were collected; it expects the directory
layout above.

## Running the paper's experiments

The orchestration scripts under `scripts/` drive the comparisons between
Marmot, Cheetah, CrypTFlow2, HELiKs, and DELPHI on ResNet-50, SqueezeNet,
and DenseNet-121:

```bash
scripts/run_compare_cheetah_ours_5.sh         # main LAN online comparison
scripts/run_AX_compare.sh                     # adaptive-bit-width ablation
scripts/run_full_rerun_breakdown_aliyun.sh    # per-operator breakdown on Aliyun ECS
scripts/run_network_compare_5_aliyun.sh       # WAN/LAN network comparison sweep
scripts/run_extra_val1_experiments_aliyun.sh  # extra validation inputs
scripts/run_offline_net.sh                    # offline-phase network measurements
scripts/run_heliks_e2e_real.sh                # HELiKs end-to-end baseline
scripts/run_delphi_3img.sh                    # DELPHI 3-image baseline
```

Analysis scripts post-process the raw output into the CSVs/tables used in the
paper:

- `scripts/aggregate.py` — gather per-operator offline measurements into one CSV
- `scripts/amortize.py` — amortize offline cost over batched queries
- `scripts/reframe.py` — reframe results into the paper's table layout
- `scripts/final_analysis.py` — final offline-cost + amortization summary
- `marmot_gridA/summarize.py`, `marmot_gridA/gen_tbl.py` — adaptive-bit-width
  sweep summarization and ReLU-bw table generation

## Per-layer ReLU bit-width tables

`configs/relu_bw_*.tbl` are the per-layer bit-width plans referenced by the
runners (`-relu_bw_tbl=...`). The defaults used in the paper:

- `relu_bw_all38.tbl` — uniform 38-bit baseline
- `relu_bw_perlayer_safe.tbl` / `relu_bw_perlayer_safe2.tbl` — safe per-layer plans
- `relu_bw_mixed*.tbl` — mixed/late/tail variants explored in §V
- `relu_bw_mixed_recommended.tbl` — the configuration used for the headline numbers

## Environment

Measurements in the paper were taken on Ubuntu 22.04 (kernel 5.15) on an
Aliyun ECS instance with 12 vCPU and 48 GiB RAM, using AVX-512–capable
CPUs (`ecs.hfg6.3xlarge`). The WAN scenarios are emulated with `tc netem`
(see `scripts/test_wan_netem_aliyun.sh`).

## Acknowledgements

This artifact builds on the open-source releases of
[OpenCheetah](https://github.com/Alibaba-Gemini-Lab/OpenCheetah),
[DELPHI](https://github.com/mc2-project/delphi),
[HELiKs](https://github.com/shashankballa/HELiKs),
and the [SEAL](https://github.com/microsoft/SEAL) /
[HEXL](https://github.com/intel/hexl) homomorphic-encryption libraries.
We thank their authors.

## License

This repository is released under the MIT License (see `LICENSE`). Vendored
upstream code retains its original licensing (DELPHI: MIT/Apache-2.0;
OpenCheetah: MIT; HELiKs: see `HELiKs/LICENSE`).
