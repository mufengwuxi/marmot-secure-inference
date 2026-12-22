# Marmot

Code for *Marmot: Adaptive Bit-Width and Offline Precomputation for Two-Party Secure Inference*.

Marmot splits convolution, batch normalization and fully connected layers into
preprocessing and online evaluation. The online phase uses the client's input
and the material prepared for that query. ReLU and MaxPool use comparison
widths selected from calibration data.

## Measurements

[Evaluation data](evaluation/) includes the ResNet-50 operator breakdown,
the three-model LAN comparison and the per-query costs from Tables 3–5.
The [supplementary runs](evaluation/offline-runs.csv) record preprocessing
times separately for the client and server.

For example, Table 5 reports the following LAN measurements for ResNet-50.

| Method | Offline (s) | Online (s) | Online traffic (MiB) | Total traffic (MiB) |
| --- | ---: | ---: | ---: | ---: |
| Cheetah | — | 51.14 | 1,940.72 | 1,940.72 |
| Marmot | 35.10 | 19.15 | 794.80 | 2,392.46 |

With preprocessing complete, Marmot used 19.15 s for online inference.
Running both phases in sequence took 54.25 s. The [measurement notes](evaluation/README.md)
describe the timing boundaries and the separate WAN experiment.

## Code

| Path | Contents |
| --- | --- |
| [OpenCheetah/networks](OpenCheetah/networks/) | Network entry points, including [ResNet-50](OpenCheetah/networks/main_resnet50.cpp) |
| [OpenCheetah/SCI/src](OpenCheetah/SCI/src/) | Linear layers, comparisons and preprocessing |
| [OpenCheetah/pretrained](OpenCheetah/pretrained/) | Model parameters and example inputs |
| [configs](configs/) | Layer settings read through `OPENCHEETAH_RELU_BW_TABLE` |
| [marmot_gridA](marmot_gridA/) | Calibration sweeps and table generation |
| [2PC_eq_cmp](2PC_eq_cmp/) | Standalone comparison code |
| [HELiKs](HELiKs/) and [delphi](delphi/) | Baseline implementations |

## Working with the code

See [OpenCheetah](OpenCheetah/README.md) for the C++ dependencies and
[the experiment scripts](scripts/README.md) for the layout used by the runners.
Check local paths and network settings before running a script.

To inspect the reported values and recompute the supplementary statistics
without building the inference code, run this command from the repository root
with Node.js 18 or later.

```sh
node evaluation/check.mjs
```

## License

The [MIT license](LICENSE) covers the Marmot code. Included projects retain
their own licenses. Marmot builds on [OpenCheetah](https://github.com/Alibaba-Gemini-Lab/OpenCheetah),
[DELPHI](https://github.com/mc2-project/delphi), [HELiKs](https://github.com/shashankballa/HELiKs),
[Microsoft SEAL](https://github.com/microsoft/SEAL) and [Intel HEXL](https://github.com/intel/hexl).
