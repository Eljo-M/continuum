# A sparse update, two row operations and a four-bit projection

On a non-default CUDA stream, Kestrel applies 16 BF16 frames. LatticeIR transforms the snapshot with an FMA, either alone or followed by a second column bias. CONTINUUM projects each result using a prepared 33 × 512 weight matrix.

Four routes exercised both index widths and both update policies. Each Python mode compared 6,561,792 values and refused 20 invalid calls. A scalar reference independently reconstructs all five output streams. HIVE runs a separate durability test in the same four-wheel environment.

```sh
python -I -B -S verify_bundle.py --checks
```

Run the command above inside this directory for the offline reference check. Download [GPU-pipeline.zip](https://github.com/Eljo-M/continuum/releases/download/release-26/GPU-pipeline.zip) for the matching source of all four components, the wheel builder and the live GPU replay instructions.

[GPU results](pipeline/results.json) · [Reference implementation](pipeline/replay.py) · [Joint installation](pipeline/installed-four.json)
