# Evaluation data

## Reported results

The CSV files below transcribe the paper's tables at their printed precision.
Times are in seconds and traffic is in MiB.

| File | Scope |
| --- | --- |
| [table3.csv](table3.csv) | ResNet-50 online time and traffic by operator |
| [table4.csv](table4.csv) | LAN measurements for SqueezeNet, ResNet-50 and DenseNet-121 |
| [table5.csv](table5.csv) | Per-query online and offline costs for ResNet-50 |

Section 6.1 describes two Ubuntu 22.04 hosts and Linux traffic control for
the WAN profiles. Table 5 rounds the LAN timings to two decimal places.
For example, the 19.147 s measurement in Tables 3 and 4 appears as 19.15 s
in Table 5. The total columns preserve the printed values.

An empty offline field for Cheetah means the table lists no separate
preprocessing phase. An empty WAN time for Marmot or DELPHI indicates that
the original table did not report that measurement. The additional Marmot
measurements below use a different setup.

## Supplementary preprocessing measurements

[offline-runs.csv](offline-runs.csv) contains the two endpoint timings and
combined traffic for each completed ResNet-50 run. Each row represents a
fresh set of preprocessing material.

| Profile | Rate per direction | Added one-way delay | Time (s), mean ± sample SD | Mean traffic (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Local reference | Unshaped | 0 ms | 38.80 ± 1.32 | 1,597.66 |
| WAN1 | 100 Mbps | 10 ms | 169.95 ± 1.20 | 1,597.66 |
| WAN2 | 100 Mbps | 25 ms | 171.73 ± 1.33 | 1,597.66 |
| WAN3 | 40 Mbps | 50 ms | 375.57 ± 1.75 | 1,597.66 |

Both processes ran on one Intel Xeon Platinum 8470Q host under Ubuntu 22.04.
The local reference used loopback. A TCP relay shared the configured rate
across four connections in each direction. Concurrent jobs used separate CPU
sets on the same host. The supplementary runs used the released ResNet-50
runner settings (`k=12 ell=41 nt=4`) with HEXL acceleration enabled.
These runs differ from the setup in Section 6.1. Adding these times to
online results from Table 5 would mix experiments.

We timed `RunResNet50BeaverOffline()` on each side and took the larger
duration. This excludes setup, model loading and cache writes. Traffic sums
the bytes sent by both parties for the fully connected, batch normalization
and convolution layers. Each profile has five completed runs. One interrupted
WAN2 run was repeated.

Run `node evaluation/check.mjs` from the repository root to check the shared
LAN entries, Table 5 traffic totals and the supplementary statistics.
These checks operate on recorded values and do not execute inference.
