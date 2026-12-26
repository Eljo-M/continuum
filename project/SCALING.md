# CONTINUUM at 3.17 and 5.28 million parameters

**Choose FP32 CUDA Graphs for throughput on this laptop.** For a tight weight budget, the same models with packed projections used about 85% fewer parameter bytes. Replaying the packed models as CUDA Graphs raised throughput by 7.7% to 46.8% over eager packed execution. FP32 CUDA Graphs remained faster in every matched interval.

This experiment used two trained next-byte classifiers, four held-out source files, five execution paths and three batch sizes. The original package is byte-identical to the previous release. The new work adds an end-to-end graph execution example, a sustained benchmark, an independent encoder and additional audits. The [earlier terrain experiment](EVALUATION.md) remains separate.

## Measured rates

The table shows completed eight-byte contexts per second, rounded to whole contexts. Each result includes host input, both learned projections and the complete 256-value FP32 output back on the CPU. One context yields a next-byte distribution. This workload does not model sequential text generation.

| Model | Batch | CPU FP32 | CUDA FP32 | CUDA packed | Graph FP32 | Graph packed |
|---|---:|---:|---:|---:|---:|---:|
| Compact | 1 | 1,706 | 4,791 | 2,375 | 6,555 | 3,486 |
| Compact | 64 | 12,316 | 209,760 | 127,867 | 271,201 | 171,975 |
| Compact | 512 | 15,044 | 603,928 | 272,895 | 684,852 | 293,786 |
| Wide | 1 | 1,273 | 4,137 | 2,099 | 5,624 | 2,731 |
| Wide | 64 | 6,895 | 179,506 | 96,185 | 234,944 | 125,101 |
| Wide | 512 | 7,408 | 332,336 | 149,071 | 415,947 | 169,772 |

The run completed 126,080 queries involving 8,858,216 repeated context evaluations in 300 balanced measurement intervals totaling 60.511 seconds. Every interval lasted at least 200 ms. Each width and batch combination uses ten matched intervals per execution path. P95 is the observed query latency at the 95th percentile.

| Model | Batch | Graph packed P50 / P95 | Versus eager packed | Matched wins | Versus graph FP32 | Versus one CPU thread |
|---|---:|---:|---:|---:|---:|---:|
| Compact | 1 | 270 / 384 µs | 1.468× | 10 / 10 | 0.532× | 2.04× |
| Compact | 64 | 358 / 468 µs | 1.345× | 10 / 10 | 0.634× | 13.96× |
| Compact | 512 | 1,705 / 1,952 µs | 1.077× | 8 / 10 | 0.429× | 19.53× |
| Wide | 1 | 349 / 459 µs | 1.301× | 10 / 10 | 0.486× | 2.15× |
| Wide | 64 | 491 / 620 µs | 1.301× | 10 / 10 | 0.532× | 18.14× |
| Wide | 512 | 2,954 / 3,397 µs | 1.139× | 10 / 10 | 0.408× | 22.92× |

Ratios use pooled throughput. Above 1 favors graph packed. The preset speed rule required a rate ratio above 1.05 and at least eight matched wins for each width at that batch. The graph improvement met this rule for all three batches. The compact model at batch 512 just met the win threshold. Packed graphs had 60 wins against CPU FP32 and zero against FP32 graphs. The improvement over CPU includes the change of hardware and single-thread CPU setting. It cannot be attributed to quantization alone.

## Accuracy and storage

The models predict a byte from eight preceding bytes with learned embeddings, one hidden ReLU layer and a 256-class output. The compact projections have dimensions 768 → 3,072 → 256. The wide projections use 1,024 → 4,096 → 256.

| Model | Parameters | Original bytes | Packed bytes | Reduction |
|---|---:|---:|---:|---:|
| Compact | 3,173,632 | 12,694,528 | 1,881,096 | 85.18% |
| Wide | 5,280,000 | 21,120,000 | 3,097,608 | 85.33% |

Both weight matrices use CONTINUUM's standard encoding. The counts include the packed nibbles, scales, FP32 embeddings and FP32 biases. They exclude allocator overhead, intermediate activations, graph buffers and any simultaneously retained dense reference copies. They measure parameter storage rather than process memory.

There are 4,096 held-out positions per domain. Accuracy is the fraction of top predictions matching the next byte. Lower bits per byte (BPC) indicates better probabilities.

| Model | Held-out files | CUDA FP32 accuracy | Packed accuracy | FP32 BPC | Packed BPC | Packed BPC on unseen contexts |
|---|---|---:|---:|---:|---:|---:|
| Compact | Matplotlib | 52.44% | 52.22% | 2.7579 | 2.7600 | 3.2450 |
| Compact | NumPy | 44.68% | 44.70% | 3.3398 | 3.3389 | 3.7229 |
| Wide | Matplotlib | 52.88% | 52.95% | 2.7123 | 2.7108 | 3.1870 |
| Wide | NumPy | 45.73% | 45.75% | 3.3242 | 3.3201 | 3.7066 |

The largest accuracy loss was nine additional errors in 4,096 positions, or 0.220 percentage points. The largest BPC increase was 0.00207. Small positive and negative changes on these files do not demonstrate a general improvement in prediction quality. Of the 8,192 test positions, 5,555 have an eight-byte prefix absent from the sampled fitting windows. Error is higher on those unseen prefixes. The effective test population remains 8,192 positions across all replays.

## Independent checks and limits

All nine preset conditions per width passed. Two CPU training processes, one running optimized Python, reproduced the same parameter hashes. A separate NumPy nearest-even codebook implementation matched every one of the 4,718,608 packed matrix bytes from the GPU. The five routes at both widths were compared with matching FP64 predictions across 20,971,520 logits. The largest absolute disagreement was 0.00003121. Captured and eager logits matched byte for byte within each GPU precision at batch 512. The test additionally checked the final batch of each timing interval. The [recorded protocol and replay steps](scaling/REPLAY.md) define the thresholds and exclusions.

The tests ran on Windows x64 with a single GeForce RTX 5060 Laptop GPU. Background load and thermal conditions were uncontrolled. Separate hardware checks ran earlier on this shared machine. Across the packed graph profiles, second-half rates ranged from 0.906× to 1.113× the corresponding first half. The intervals are repeated measurements within one session. They do not constitute an independent machine replication or a service-level guarantee.

The current Triton implementation decodes compact weights to FP32 before multiplication. This test establishes no native hardware FP4 acceleration. Two small feedforward classifiers, one seed and related Python source domains cannot establish transformer serving performance or general code-generation quality. The graph example uses fixed batch shapes, serialized calls and a reusable private static input buffer. Keep model plans and captured buffers alive until all calls finish. Concurrent callers require separate buffers or their own serialization.

## Check this copy

```text
python -I -B -S check_release.py
python -I -B -S -O check_release.py
python -I -B -S scaling/negative.py
```

These commands require only the standard library. They verify the preserved source inventory, recalculate rates and latency percentiles, check domain metrics, validate the paired comparisons and exercise 25 invalid cases. The release checker compares overall and unseen-context hit counts with the independent FP64 record. It also rejects a consistently recomputed report if any required gate fails. The [raw timing record](evidence/byte_timing.json), [independent CPU predictions and wire fingerprints](evidence/byte_cpu.json), [fit fingerprints](evidence/byte_fits.json) and [locked protocol](scaling/plan.json) are included. Input source files and model binaries stay outside the release. Prior attribution and the publication limitation stated in OPERATIONS.md still apply.
