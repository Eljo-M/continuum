# CONTINUUM operator guide

## Install offline

Use a disposable Windows x64 CPython 3.12 environment preloaded with NumPy 2.3.5 and PyTorch 2.11.0+cu128. The tested build tools were pip 25.0.1, setuptools 78.1.0 and wheel 0.48.0. The CPU worker checks for MKL and OpenMP even when CUDA is unavailable. CUDA testing additionally used triton-windows 3.6.0.post26, its TinyCC compiler and an RTX 5060 Laptop GPU. No dependency binaries are included.

From the project directory, first run the read-only check. Build from a separate working copy because setuptools may create temporary metadata there. Run these commands only in a new environment with the stated dependencies already installed.

```text
python -I -B -S check_release.py
python -I -B -m pip install --no-index --no-deps --no-build-isolation .
python -I -B tests/installed.py
python -I -B tests/cuda.py
```

The final command is optional. Run it before relying on GPU execution. The distribution name is `continuum-nvfp4`. The import name is `continuum_nvfp4`.

For independent replay from the clean tree, use `python -I -B replay.py` and optionally `python -I -B replay.py --cuda`. Each builds a wheel offline from a temporary copy, creates a fresh virtual environment, exposes the caller's preinstalled dependency directories via a temporary .pth file, installs just the candidate, then runs both interpreter modes. Only use trusted dependency environments. The CUDA replay directs temporary files, compilation and cache writes into its scratch directory. Compiler execution must be allowed by the host. Choose an external build directory with `--scratch PATH` and save results with `--report NEW_FILE.json`. No preinstalled project is used for the test.

## Choose an inference path

| Operation | Input | Result |
|---|---|---|
| Product.from_tensors(x, w) | Detached CPU matrices [m,k] and [n,k] | Immutable snapshot |
| Product(m,n,k,x,w,activation,weight) | Contiguous little-endian bytes with fp32, fp16 or bf16 tags | Immutable exact-length snapshot |
| isolated_cpu(jobs) | Tuple of 1 to 32 snapshots | FP32 byte strings and worker report |
| batch.to_tensors(jobs) | Original tuple in the original order | Owned FP32 CPU matrices [m,n] |
| PreparedWeight.from_tensor(w) | Dense finite [n,k] on CPU or CUDA | Reusable, privately owned quantized plan |
| plan(x) | Detached [m,k] on the same device | FP32 matrix [m,n] |

The isolated profile requires 1 ≤ m,n ≤ 256 and 1 ≤ k ≤ 1024. A batch is limited to 8 MiB of encoded input including headers, 4 MiB of output and 33,554,432 multiply-accumulates. Nonfinite inputs or output cause refusal of the entire batch. A child timeout is 180 seconds. The subprocess starts with single-thread environment settings and explicitly sets its inter-op limit. It checks four backend thread maxima, gradual underflow probes and precision policies before the first product and after each product. This is a restricted inference profile. It does not isolate malicious code, attest every CPU instruction or certify unrelated worker pools.

Snapshot only after input writes finish. Expanded inputs are bounded before materialization. A lazy sign uses the version-pinned PyTorch negative-view API, followed by integer reinterpretation and a sign-bit flip on owned bytes. The hash binding on result conversion detects accidental job reorder and changed bytes. It provides no authentication.

A plan flattens weights in row-major order, pairing low then high nibbles across row boundaries. Each group of 16 shares a nonnegative E4M3FN scale and the layer has a positive FP32 global multiplier. Trailing high padding must be zero. `pack_nvfp4_min_error` is an optional offline scale search. It minimizes a weight-space objective. Downstream accuracy still needs separate evaluation.

The direct plan requires stable process policies. On CPU all participating threads must support gradual underflow. Use the isolated path when this cannot be established. On CUDA prepare outside capture, order writes before use, call `plan.prepare_for_capture()`, warm up the exact shape and dtype on a side stream and keep the plan and static buffers alive through every replay. Check `plan.backend` before relying on Triton. Eligible devices have compute capability 8.9 or later. Very small global scales use a dense FP64 fallback. The direct path makes no general promise about subnormal CUDA inputs or overflow. Validate finite activations and outputs at your application boundary.

## Deployment and rollback

1. Save the unquantized weights, environment specification, candidate files and previous verified environment. Check the recorded evidence, then run fresh replay on the target hardware.
2. Run a shadow inference on representative shapes. Compare against an independent decoded-weight reference and separately measure task quality against the original model. Reject unexpected routes, nonfinite outputs or unacceptable drift.
3. Move a bounded batch to the new environment. Monitor worker refusals, timeouts, route changes, memory and application quality. Keep the previous version available.
4. To roll back, stop new jobs, finish active calls and graph replays, then switch back to the prior environment. Rebuild plans from its original weights. Never deserialize Python plan internals across versions.

## Scope and provenance

The recorded CPU oracle uses exact synthetic products and a separate scalar encoder plus FP64 matrix sums for off-grid weights. CUDA checks use odd tails, three activation types and graph replays. These are correctness observations on one host. They establish no serving throughput, cross-machine parity, quantized-model accuracy or production authorization.

This candidate adapts the supplied CONTINUUM v2.8 wire primitives and kernel, Precision-recovery-21 arithmetic guards, CONTINUUM-19 scalar oracle and CONTINUUM-host-22 isolated runner. The source archive hashes and individual upstream file hashes are in origin.json. The runtime omits historical experiments, alternate unguarded paths and unrelated speculative decoding helpers. The tensor snapshot adapter, input/result binding checks and installed-wheel tests are new here. No explicit redistribution license was supplied in those source materials. Keep this candidate under private review until rights and attribution have been confirmed.
