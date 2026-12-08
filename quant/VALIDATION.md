# CUDA quantization performance and accuracy

[简体中文](VALIDATION.zh-CN.md) · [Quantization guide](README.md)

These measurements were taken on 2026-11-14 using the same 7.2B model and one RTX PRO 6000 Blackwell Workstation Edition. W4 led single-row decode and used the least memory. W8 led decode from batch 4 onward. FP16 led long prefill. W6 had a smaller PPL change than W8 on the two measured excerpts.

| Format | File GiB | Loaded weight MiB | B1 decode token/s | 1024-token prefill ms | 4K PPL increase | 16K PPL increase |
|---|---:|---:|---:|---:|---:|---:|
| FP16 | 13.411 | 13,634 | 141.23 | 56.529 | Baseline | Baseline |
| W8A16 | 7.163 | 7,237 | 225.36 | 74.737 | +0.246% | +0.220% |
| SB6 W4 | 4.449 | 4,856 | 251.99 | 126.295 | +2.637% | +2.615% |
| SB6 W6 | 5.989 | 6,434 | 194.19 | 158.141 | +0.159% | +0.183% |

The file column covers the whole archive. FP16 uses the source BF16 PTH converted at runtime. Loaded weight memory excludes state, activations, workspace and the 512 MiB CPU embedding table.

![Decode throughput and perplexity comparison](validation/comparison.svg)

## Setup and performance

The model was `rwkv7-g1l-7.2b-20261031-ctx34304.pth` with 32 layers, width 4096, FFN width 16384 and a 65536-token vocabulary. The backend used FP16 activations, FP32 WKV state and `cmix-sparse=no-fc`. SB6 used activation weighting and least squares with 16 calibration samples of 256 tokens each, batch 4 and seed 42. W4 quantized 192 projections, keeping layer 0 attention output in BF16. W6 quantized 193 projections. The GPU had 97,887 MiB of memory with driver 615.78.08. Another idle service held about 16.3 GiB.

`rwkv_model_bench` used seed 1380668983, 32-token initial prefill, three warmups and ten samples per point, repeated for three rounds with model order rotated. The tables report the median across rounds. Forward timing includes CUDA stream synchronization and excludes model loading, autotuning, tokenizer, sampling and HTTP. Decode throughput sums all rows.

| Batch | FP16 token/s | W8 token/s | SB6 W4 token/s | SB6 W6 token/s |
|---:|---:|---:|---:|---:|
| 1 | 141.23 | 225.36 | 251.99 | 194.19 |
| 2 | 271.58 | 424.40 | 460.59 | 356.14 |
| 4 | 504.42 | 771.71 | 700.59 | 571.52 |
| 8 | 960.63 | 1443.19 | 919.53 | 665.34 |
| 16 | 1549.85 | 2580.82 | 1766.28 | 1291.93 |
| 32 | 2981.13 | 4298.10 | 2901.13 | 2045.76 |
| 64 | 5561.54 | 7069.60 | 4673.58 | 3551.83 |

| Prompt tokens | FP16 ms | W8 ms | SB6 W4 ms | SB6 W6 ms |
|---:|---:|---:|---:|---:|
| 128 | 12.948 | 12.574 | 17.907 | 23.244 |
| 512 | 31.115 | 38.486 | 63.314 | 79.545 |
| 1024 | 56.529 | 74.737 | 126.295 | 158.141 |

## Accuracy

The 4,096-position English text is a prefix of the 16,384-position multilingual text. State carries across the texts' reporting blocks. Neither evaluation sequence shared a consecutive 16-token span with the calibration text. PPL is the exponent of mean next-token negative log likelihood. RMSE spans all prediction positions and vocabulary logits. Top-1 agreement compares argmax against FP16. These fixed texts are a regression check for this model.

| Sequence | Format | PPL | Relative to FP16 | Logit RMSE | Top-1 agreement |
|---|---|---:|---:|---:|---:|
| 4K English | FP16 Baseline | 7.114895 | — | — | — |
| 4K English | FP16 repeat | 7.115122 | +0.0032% | 0.01915 | 99.731% |
| 4K English | W8A16 | 7.132429 | +0.2464% | 0.12167 | 97.754% |
| 4K English | SB6 W4 | 7.302516 | +2.6370% | 0.46988 | 91.479% |
| 4K English | SB6 W6 | 7.126211 | +0.1591% | 0.12374 | 98.022% |
| 16K Multilingual | FP16 Baseline | 5.821123 | — | — | — |
| 16K Multilingual | FP16 repeat | 5.820610 | -0.0088% | 0.01962 | 99.719% |
| 16K Multilingual | W8A16 | 5.833934 | +0.2201% | 0.13116 | 97.961% |
| 16K Multilingual | SB6 W4 | 5.973329 | +2.6147% | 0.47857 | 92.291% |
| 16K Multilingual | SB6 W6 | 5.831783 | +0.1831% | 0.12558 | 98.029% |

## Reproduce

Prepare the source model, the three quantized models and both evaluation texts. Set the paths in a local JSON configuration using the keys `source`, `w8a16`, `sb6_w4`, `sb6_w6`, `english` and `multilingual`.

```bash
python tools/validate_quantization.py /path/to/validation-config.json \
  --output artifacts/quantization/validation --rounds 3
```

Use `--stage performance`, `--stage accuracy` or `--stage summarize` for individual stages. See [results.json](validation/results.json), [performance.csv](validation/performance.csv) and [accuracy.csv](validation/accuracy.csv) for the recorded inputs and results.
