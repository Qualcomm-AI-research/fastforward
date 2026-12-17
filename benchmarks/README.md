# Kernel benchmarks

Manual scripts that compare FastForward kernels with PyTorch baselines, in eager
mode and with `torch.compile`. Each script reports median latency, speedup over
its baseline, and the extra CUDA memory allocated per call.

| Script | Measures |
| --- | --- |
| [quantization.py](quantization.py) | Affine quantize/dequantize forward and backward |
| [linear.py](linear.py) | Quantized linear |
| [sdpa.py](sdpa.py) | Scaled dot product attention |

## Usage

From the repository root, with FastForward installed:

```bash
python -m benchmarks.quantization
python -m benchmarks.linear
python -m benchmarks.sdpa
```

Run a script with `--help` to see its workloads, baselines, and options.

Results are printed as Markdown tables and appended to a report in
`benchmarks/results/` (ignored by Git), or to the file given by `--output`.
Rows prefixed `ff` are FastForward kernels, `compiled` rows use
`torch.compile(fullgraph=True)`, and a speedup above 1 means the row is faster
than its baseline.

The scripts do not check outputs, and they have no timing thresholds. Kernel
correctness is tested in `tests/`.

## Adding a benchmark

Subclass `Benchmark` from [utils.py](utils.py): define `cases` and implement
`run_case`, which prepares inputs and calls `self.benchmark`. Use the existing
scripts as examples, and add the new script to the smoke tests in
[tests/test_benchmarks.py](../tests/test_benchmarks.py).
