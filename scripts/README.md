# Experiment scripts

These scripts record the commands used on individual experiment hosts.
They assume a particular filesystem layout. For example, the ResNet-50
runners expect the source under `/root/OpenCheetah-main` and the executable
under `build-cmpot/bin/`. The CMake files also refer to local installations
of libOTe and the comparison code. Check these paths against your checkout.

| Script | Purpose |
| --- | --- |
| [run_compare_cheetah_ours_5.sh](run_compare_cheetah_ours_5.sh) | LAN comparison |
| [run_network_compare_5_aliyun.sh](run_network_compare_5_aliyun.sh) | Online inference across network profiles |
| [run_offline_net.sh](run_offline_net.sh) | Earlier loopback experiment using Linux traffic control |
| [run_AX_compare.sh](run_AX_compare.sh) | Component ablation |
| [run_heliks_e2e_real.sh](run_heliks_e2e_real.sh) | HELiKs baseline |
| [run_delphi_3img.sh](run_delphi_3img.sh) | DELPHI baseline |

The network comparison script loads [relu_bw_all38.tbl](../configs/relu_bw_all38.tbl)
from a host-specific path. It also expects validation inputs and a prepared
cache. Generate fresh preprocessing material for each query.

Use an isolated test host. Some scripts change the root queueing discipline,
stop processes, or remove files under fixed paths. In particular, `build_all.sh`
removes `/root/OpenCheetah` on startup. The older offline runner disables
HEXL acceleration and includes process startup in its shell timer. See
[measurement notes](../evaluation/) for the supplementary timing procedure.

[Archived analyses](archive/) contain earlier runs and estimates. The
[table checks](../evaluation/check.mjs) read only the CSV files in
`evaluation/`.
