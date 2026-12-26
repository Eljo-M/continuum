# CONTINUUM terrain evaluation

**Use FP32 on the CPU for this small host-resident workload.** The packed CUDA model needs 229 bytes of weight data versus 1,600 bytes for FP32, an 85.69% reduction. Its root mean squared error rose 0.62% relative to CUDA FP32. It cleared the six preset minimum requirements, but it was slower than both dense routes. This measurement supports compact storage. It gives no evidence of a speedup.

## What changed

The installed wheel is byte-identical to the previous candidate. The new work evaluates a different model and dataset, adds an independent standard-library reconstruction, and compares complete warm queries on the same 6,080 held-out cells. Historical CPU and GPU reports under evidence/ are retained as prior measurements. The older digit models and digit holdout do not enter this task.

### Primary results

| Method | Weight bytes | RMSE | Mean absolute error | Within 5 units | Median query | P95 query | Million cells/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Four-corner average | 0 | 8.29428 | 6.42669 | 3,013 / 6,080 | — | — | — |
| CPU FP32 | 1,600 | 6.64861 | 5.10881 | 3,555 / 6,080 | 106.00 µs | 125.7 µs | 57.36 |
| CUDA FP32 | 1,600 | 6.64861 | 5.10881 | 3,555 / 6,080 | 207.15 µs | 298.1 µs | 29.35 |
| CUDA packed | 229 | 6.69011 | 5.14173 | 3,526 / 6,080 | 235.60 µs | 277.9 µs | 25.81 |

The four-corner average is the quality baseline. Only the three learned routes were timed. One NVIDIA GeForce RTX 5060 Laptop GPU and a single-thread PyTorch CPU route were used on one Windows x64 host. CPU timings are for in-process FP32 inference. They exclude the separate isolated worker's startup and interprocess costs. The packed path uses the existing Triton kernel that decodes to FP32 for matrix multiplication. These measurements cannot establish native FP4 hardware acceleration.

### Acceptance criteria

The split, fit, tolerances, timing schedule and controls were written to [the plan](evaluation/plan.json) before fitting or evaluating the elevation values. Its SHA-256 is `cc4f795d7c2ce561496e2682eba63624d830f4a364a04ca79ef3f9cf0e075877`. The digest identifies the local protocol. It supplies no independent timestamp or outside registration.

| Criterion | Required | Primary result |
|---|---:|---:|
| Packed RMSE divided by CUDA FP32 RMSE | ≤ 1.02 | 1.00624 |
| Packed RMSE divided by four-corner RMSE | ≤ 1.05 | 0.80659 |
| Fraction within 5 units, packed minus CUDA FP32 | ≥ −1 percentage point | −0.477 percentage points |
| Maximum absolute deviation from route-specific scalar reference | ≤ 0.002 | 0.0000330 |
| Median packed processing rate | ≥ 1.52 million cells/s | 25.81 million cells/s |
| Median packed rate divided by CUDA FP32 rate | ≥ 0.25 | 0.87924 |

The absolute throughput floor permits four milliseconds for the full query. The relative floor tolerates up to four times the dense GPU latency for a storage-oriented model. Neither floor requires a win. A separate speedup claim required higher median rates and at least 24 paired wins out of 30 against each comparator. Packed won 4 queries against CUDA FP32 and zero against CPU FP32.

A second run used optimized Python with the same data, same fit and identical output digests. Median rates were 51.92, 26.60 and 22.77 million cells/s for CPU FP32, CUDA FP32 and packed CUDA. Packed won 2 queries against CUDA FP32 and zero against CPU FP32. This is a repeated measurement on the same holdout. The effective test set remains 380 patches.

## Data, split and fit

The source is the Jacksboro fault digital elevation model distributed with Matplotlib 3.11.2. The file `matplotlib/mpl-data/sample_data/jacksboro_fault_dem.npz` has SHA-256 `d493f50a33e82a4420494c54d1fca1539d177bdc27ab190bc5fe6e92f62fb637`. The original sample remains with Matplotlib. This release includes no copy of the grid or model binaries. Errors use the original elevation array's units.

Partition the top-left 342 by 396 region of the 344 by 403 grid into 38 rows and 44 columns of disjoint 9 by 9 patches. Train on columns 0 through 32, omit column 33 as a spatial buffer and evaluate on columns 34 through 43. The right and bottom remainder are discarded. The fit uses 1,254 training patches. No test anchors or targets determine that fit.

Each patch supplies 25 anchors at even row and column offsets. Its 16 prediction targets lie at odd row and column offsets. A shared 25-input, 16-output linear ridge model predicts corrections to the average of the four corners surrounding each target. The model centers each patch's anchors by their own mean. The penalty equals 0.02 times the mean diagonal of the training Gram matrix. Fit one solution in FP64, round its weights to FP32 and encode those same weights with standard CONTINUUM packing. No selection between alternative packers took place. The packed weight payload contains 200 bytes of nibbles, 25 bytes of scales and a four-byte global multiplier. Device allocations, activations and code are excluded from weight size.

| Test patch rows | Cells | Four-corner RMSE | CUDA FP32 RMSE | Packed RMSE |
|---|---:|---:|---:|---:|
| 0–7 | 1,280 | 9.73499 | 7.19601 | 7.29167 |
| 8–15 | 1,280 | 7.46428 | 6.20652 | 6.26488 |
| 16–23 | 1,280 | 8.58483 | 7.02576 | 7.04095 |
| 24–31 | 1,280 | 8.50989 | 6.94133 | 6.95588 |
| 32–37 | 960 | 6.34281 | 5.43105 | 5.44327 |

The five regions were fixed before measurement. Each had slightly higher error after compression. Spatial dependence remains within and across those regions. One contiguous holdout and one fitted regression cannot establish population uncertainty, results on other grids, language-model quality or deployment readiness.

## Timing and controls

A query begins with a contiguous CPU int16 anchor tensor of shape 380 by 5 by 5. The timer covers device placement, FP32 conversion, interpolation, feature centering, the learned product, residual addition and a contiguous CPU FP32 result. Each CUDA query synchronizes before the start and again before the end. Loading, patch extraction, fitting, weight preparation, compiler startup, eight warmups per route, post-query byte checks and scoring are outside the timed path. CPU and GPU run serially. All six route orderings are repeated five times. The p95 is the 29th ordered time out of 30. Timings represent this shared host's observed wall time.

Every timed output matched its route's warmup digest. The original trial rejected overlapping tiles, buffer use, a mismatched data fingerprint and a modified plan. A one-unit output change exceeded the numerical tolerance. Shifting predictions by 190 patches raised RMSE to 126.46. A synthetic one-second median failed the throughput requirement. Additional read-only mutation tests independently check 17 ways to corrupt the trial or fail a quality or timing condition.

## Reproduce offline

Run from a clean source root with Python 3.12. The following commands validate prior source fingerprints and recalculate the recorded rates, quality summaries, paired wins, controls and decisions. They require neither Torch nor the dataset.

```text
python -I -B -S check_release.py
python -I -B -S -O check_release.py
python -I -B -S evaluation/negative.py
```

For an independent fit, supply a local copy of the exact Matplotlib file. This script reads its array using the standard library, builds integer sufficient statistics, solves with a scalar Cholesky factorization, rounds to FP32 and reconstructs the packed bytes. It verifies all 400 learned weights, 229 wire bytes, test feature and target identities, decoded weights and 20 regional comparisons. The recorded checks passed with Windows CPython 3.12.14 and Linux CPython 3.12.3 under WSL, including optimized Python. The Linux run validates the independent scalar calculations. GPU timing occurred on Windows only.

```text
python -I -B -S evaluation/refit.py PATH/TO/jacksboro_fault_dem.npz
```

For a hardware replay, use the pinned Windows environment from OPERATIONS.md with Matplotlib 3.11.2 installed. Use a trusted dependency environment and a short existing scratch directory outside the source root. Each command builds an offline wheel in a disposable environment and checks that its bytes match the original measured wheel. Local Triton compiler execution is required. Replays write a new report and never update the frozen results. Expect elapsed times to vary.

```text
python -I -B evaluation/run.py --scratch .. --report ../terrain-new.json
python -I -B -O evaluation/run.py --scratch .. --report ../terrain-repeat-new.json
```

The [primary record](evidence/terrain.json), [repeat](evidence/terrain_repeat.json) and [independent reference](evidence/refit.json) contain the measurements. The [prior inventory](evidence/release24.json) binds the unchanged runtime, packaging, earlier evidence and documentation. Only its original top-level review script was extended. No license grant for the supplied CONTINUUM implementation has been inferred.
