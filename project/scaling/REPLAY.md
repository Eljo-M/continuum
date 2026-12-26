# Two-width byte prediction protocol

The test fits two feedforward classifiers on CPU, packs both weight matrices through the existing CONTINUUM interface, and measures all routes from an input byte buffer on the host to complete FP32 logits back on the host. It compares sizes and batches on the same two sets of examples. The runtime, source distribution metadata and prior test scripts remain unchanged.

## Frozen design

The local [protocol](plan.json) was recorded before either fit. Its SHA-256 is `f5188bbec2df2454dc2117c95922d013f4d80c5085d27c061c01afab260ef8bb`. This identifies the design but supplies no external timestamp. Both fits use the final training step. No model, route or checkpoint was selected on held-out outcomes.

Each input contains eight successive bytes from one source file. The target is the immediately following byte. Package files are read as bytes with CRLF normalized to LF. No window crosses a file boundary. The local inputs are from Matplotlib 3.11.2 and NumPy 2.3.5. The protocol records the names, versions, lengths and digests. No third-party source corpus or model checkpoint is distributed here.

The fit pool comprises 15 Matplotlib modules. A seeded PCG64 stream selects 49,152 training windows with replacement from the full range of valid starts. Both models see those windows in identical order. Each fit uses FP32 and two CPU intra-op threads with deterministic PyTorch operations, AdamW, 192 updates and 256 contexts per update. The two embeddings have 96 and 128 dimensions. The flattened inputs are projected to 3,072 and 4,096 hidden units, respectively. A ReLU and a 256-class projection produce the next-byte scores. Both large matrices are quantized with the standard four-bit encoder. Embeddings and biases remain in FP32.

Held-out Matplotlib files are transforms.py and ticker.py. Held-out NumPy files are _function_base_impl.py and _npyio_impl.py. Each contributes 2,048 evenly spaced positions. The 8,192 positions are reused across both widths and all execution paths. These Python libraries share syntax, vocabulary and formatting. A held-out file can contain contexts observed in training. Among the test windows, 1,544 Matplotlib contexts and 1,093 NumPy contexts match eight-byte input sequences from the sampled training windows. A supplementary breakdown reports performance on the remaining 2,552 and 3,003 positions. The novelty breakdown was added after checking those overlap counts and before hardware inference. It is descriptive. Overlapping positions, files, training seeds and repeated query windows cannot be treated as independent samples.

## What the timer includes

Each query starts with a contiguous CPU uint8 tensor. It covers device placement, conversion to embedding indices, embedding lookup, flattening, both projections, biases, ReLU and receipt of a contiguous FP32 score matrix on the CPU. Each GPU result returns through a synchronous device-to-host transfer. Both graph variants include copying new inputs into static buffers and replaying the graph. CPU FP32 is an in-process one-thread PyTorch route. It excludes the isolated worker's startup costs.

Five paths share the same learned parameters. They are CPU FP32, ordinary CUDA FP32, ordinary CUDA packed, graphed CUDA FP32 and graphed CUDA packed. The dense path uses the framework's linear operation. The packed path uses two existing PreparedWeight plans, each initialized for capture outside the graph. The graph comparison controls for host launch overhead. The GPU decodes packed weights into FP32 before its dot products. The measurement does not involve a native FP4 matrix instruction.

For each combination of model width and batch size, each path has eight warmup queries followed by ten timed intervals of at least 200 ms. Five cyclic orders and their reverses place every path in each position twice. Queries cycle through the same mixed-domain input ring. A matched round starts at the same batch for all paths. Faster paths complete more queries in each interval. The result of each interval's last query is compared with the corresponding FP64 reference. All three batch sizes use the same untimed 8,192-example prediction test at batch 512. There is no new quality test population per interval.

The rate is total completed contexts divided by total wall time for a path. This includes loop overhead. The latency histogram covers each query call from invocation to receipt. P50 averages the two middle samples when the count is even. P95 uses the ceiling rank. The timing file contains all 300 raw intervals, every observed latency value with its frequency, route order, final-input index and deviation. Fitting, data loading, allocation of the input ring, model preparation, initial compilation, capture, warmup, metric calculations and output verification lie outside the intervals. Unobserved background work on this shared laptop can influence the measurements. No clock, power or cooling policy was overridden.

## Acceptance and comparison

The gates in plan.json apply independently to both widths. A lower bits-per-byte value is better. The reference baseline uses full-training-file byte counts with Laplace smoothing.

| Measure | Requirement |
|---|---:|
| Packed total parameter bytes including embeddings and biases | At most 20% of FP32 |
| Maximum absolute logit error versus the matching FP64 calculations | At most 0.003 |
| Packed increase in mean bits per byte versus matching FP32 | At most 0.20 |
| Packed next-byte accuracy loss versus matching FP32 | At most 2.5 percentage points |
| Packed reduction in bits per byte versus unigram | At least 0.20 |
| Packed graph at batch 1, 64 and 512 | At least 500, 6,400 and 51,200 contexts/s respectively |
| Packed graph versus CPU FP32 at batch 512 | Rate ratio at least 1 |

The service floors correspond to average query budgets of 2, 10 and 10 milliseconds. The quality comparisons apply to both domains and both eager and graph execution. A speed comparison qualifies only for the named pair and batch when the left route is above 1.05 times the right route's pooled rate and wins at least eight matched intervals out of ten at **each** width. A storage or accuracy gate cannot substitute for that comparison.

## Offline reproduction

Start at the project root in a clean copy. These commands use the Python standard library and read recorded evidence only.

```text
python -I -B -S check_release.py
python -I -B -S -O check_release.py
python -I -B -S scaling/negative.py
```

The following optional commands execute the full workflow using a trusted Windows x64 environment with CPython 3.12.14, PyTorch 2.11.0+cu128, NumPy 2.3.5, Matplotlib 3.11.2 and triton-windows 3.6.0.post26. The build tools are pinned in evidence/cuda.json. Use a short path, a compatible CUDA device and permission to run Triton's bundled compiler. No downloads are needed. Supply an existing external directory such as `../scratch` and unused output paths.

```text
python -I -B scaling/fit.py ../scratch/fit1
python -I -B -O scaling/fit.py ../scratch/fit2
python -I -B -O scaling/cpu_replay.py ../scratch/fit2 ../scratch/cpu.json
python -I -B scaling/run.py --fit ../scratch/fit1 --scratch ../scratch --report ../scratch/timing.json
```

The CPU replay uses a separate NumPy implementation of nearest-even codebook selection followed by independent packed-value decoding and FP64 matrix operations. Set OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and OMP_NUM_THREADS to 1 in the disposable CPU replay environment to reproduce the recorded arithmetic. The hardware launcher builds and verifies the prior wheel digest in a disposable virtual environment, reuses trusted dependencies and sets those limits for the measured process. A `--probe` flag on the hardware command checks the compiler and a tiny constant product only.

The fitted arrays stay in the external directory. Use `allow_pickle=False` when reading the NumPy fit files. The script accepts only finite arrays of the specified shape and checks their digest against fit.json. Treat the entire local dependency and working environment as trusted. Byte digests reveal accidental changes and do not authenticate untrusted third-party inputs. Hardware timing will vary across runs.
