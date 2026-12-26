# CONTINUUM

**PyTorch · Triton · NVFP4**

CONTINUUM packs groups of 16 weights into four-bit values plus an eight-bit scale. It measures how much storage this saves, what happens to predictions and when the cost of unpacking outweighs the memory benefit.

## Measured results

Two trained classifiers used **85.18% and 85.33% fewer parameter bytes**. Across 8,192 held-out positions, the largest per-domain accuracy loss was 0.220 percentage points. CUDA Graphs improved packed throughput by 7.7% to 46.8% over eager packed execution.

Dense FP32 graphs were faster in every matched comparison on this laptop. The Triton kernel decodes weights to FP32. These results cover two feedforward classifiers, with no claim of native FP4 multiplication.

## Verify the included evidence

Use CPython 3.12 from the repository root. This checks the file inventory and recorded results using the standard library. It makes no network requests and needs no GPU.

```sh
python -I -B -S verify.py
```

## Run the project

Open the [project guide](project/README.md) for prerequisites and live tests. Run its commands from `project/`. That directory preserves the exact source, test fixtures and evidence from this build.

The [integration guide](integration/README.md) connects Kestrel, LatticeIR and CONTINUUM on one CUDA stream. A separate check runs HIVE in the same Python environment. The [release](https://github.com/Eljo-M/continuum/releases/tag/release-26) includes the complete offline example.

The [release](https://github.com/Eljo-M/continuum/releases/tag/release-26) contains the tested wheel and SHA-256 checksums. Its Python dependencies and hardware requirements are described in the project guide.

## Source and experiments

- [Runtime](project/src/continuum_nvfp4/)
- [Storage and throughput](project/SCALING.md)
- [Reproduce the trained models](project/scaling/REPLAY.md)
- [Terrain experiment](project/EVALUATION.md)
- [Operating limits](project/OPERATIONS.md)
