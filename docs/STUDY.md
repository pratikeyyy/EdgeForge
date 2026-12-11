# When does a smaller classifier earn its accuracy cost?

Pilot experiment • EdgeForge 0.1.0 • CPU inference • 11 December 2026

## Question and decision rule

Given a trained reference classifier and a family of alternatives, how much storage can we save while staying within one percentage point of reference validation accuracy? A secondary question asks whether that choice improves latency. We minimize serialized ONNX bytes among candidates passing the validation gate. Ties favor higher validation accuracy, then smaller size, lower p95 and finally the model ID. Test accuracy is available for audit and excluded from the ranking. The one-point rule concerns validation only.

## Protocol

The scikit-learn digits subset contains 1,797 samples. Each seed defines stratified splits of 1,078 train, 359 validation and 360 test samples. Pixel intensities are scaled by 1/16. The first 128 training rows serve as calibration data. We train a ReLU classifier with widths 64 → 256 → 128 → 10 using AdamW for 48 epochs. A structured pruning score multiplies a hidden unit's mean activation on training data by the L2 norm of its outgoing weights. For 50% and 75% pruning we physically slice both hidden layers and fine-tune for 16 epochs.

A matched pair of 48/24 students starts from identical weights, uses identical shuffled batches and trains for 65 epochs. The compact student uses cross-entropy. The distilled student uses 0.35 times cross-entropy plus 0.65 times the KL divergence from teacher to student at temperature 3, scaled by temperature squared. This is a controlled comparison within that specific training schedule.

All five floating-point networks are exported as ONNX graphs and checked for parity with PyTorch on 32 training examples. Each also receives per-channel dynamic INT8 conversion. A calibrated static INT8 reference completes the 11 candidates. Floating-point teacher and student differences include training, architecture and optimization changes. The best compression ratio cannot be attributed to quantization alone.

Each candidate runs in a fresh process on an AMD EPYC 9V74 host, Linux, Python 3.12.16, PyTorch 2.8.0+cpu, NumPy 2.3.5, scikit-learn 1.8.0, ONNX 1.23.2 and ONNX Runtime 1.32.0. Batch size is 1, intra-op and inter-op thread counts are 1. Each process executes 40 warm-up calls followed by 2,000 timed calls cycling through validation inputs. Clock is perf_counter_ns. Latency includes Python call overhead and excludes file loading, preprocessing and session construction. RSS is sampled approximately every 3 ms and can miss peaks.

## Results

| Seed | Chosen model | Bytes | Storage saved | Validation, base → chosen | Test, base → chosen | Median µs, base → chosen |
|---:|---|---:|---:|---|---|---|
| 42 | Compact INT8 | 7,461 | 96.34% | 97.21 → 96.94 | 98.33 → 96.94 | 7.15 → 7.56 |
| 7 | Compact INT8 | 7,461 | 96.34% | 97.21 → 96.38 | 97.78 → 96.67 | 9.11 → 7.46 |
| 19 | Pruned 50% INT8 | 21,118 | 89.64% | 98.33 → 97.77 | 97.50 → 96.94 | 9.24 → 7.84 |
| 73 | Baseline INT8 | 56,271 | 72.38% | 96.94 → 96.94 | 98.33 → 98.06 | 9.30 → 12.07 |
| 101 | Pruned 50% INT8 | 21,118 | 89.64% | 98.05 → 97.21 | 97.22 → 97.78 | 9.40 → 10.92 |

The mean file reduction was **88.87%**. The mean test accuracy fell from **97.83% to 97.28%**, a 0.56 percentage point loss computed before rounding. Median latency averaged 8.84 µs for the reference and 9.17 µs for the chosen models. The size policy did not yield a consistent speedup. The held-out loss exceeded one point for two of five seeds.

## What the alternatives tell us

| Fixed strategy | Validation passes / 5 | Mean test accuracy | Mean of medians |
|---|---:|---:|---:|
| Baseline FP32 | 5 | 97.83% | 8.84 µs |
| Baseline dynamic INT8 | 5 | 97.83% | 11.48 µs |
| Pruned 50% FP32 | 4 | 97.17% | 6.67 µs |
| Pruned 75% FP32 | 1 | 95.50% | 6.93 µs |
| Compact FP32 | 2 | 96.89% | 6.42 µs |
| Distilled FP32 | 1 | 96.61% | 5.65 µs |

At the chosen temperature and schedule the distilled student had lower mean test accuracy than its matched control. A wider hyperparameter study would be needed to assess distillation generally. For seed 42 a deployer concerned about accuracy could retain the 56,271-byte baseline INT8 model and match 354/360 baseline test hits. The 7,461-byte option only saves the additional storage by switching architectures as well.

The second experiment imports an independently trained logistic regression graph for the three-class Wine dataset. The original is 311 bytes, the dynamic variant 762 bytes, and the static variant 1,455 bytes. All score 35/36 on the test split. Additional graph operations and scale information can outweigh the savings in a tiny matrix. EdgeForge selects the original.

## Limits and proposed extension

This is a pilot on small dense classifiers. The five splits overlap, and the results are descriptive. Random sample splitting does not establish generalization to unseen writers. The benchmark uses one host and fixed candidate order with no clock pinning. Do not generalize microsecond differences or RAM readings to laptops, GPUs or LLMs. Repeatedly revising the design after examining test performance would require a new holdout.

**Research proposal.** Can an uncertainty-aware selection rule reduce the rate of exceeding an accuracy-loss budget on unseen writers and devices? Compare the current point estimate with a paired bootstrap upper bound on validation loss. Freeze the policy before opening a writer-disjoint final set. Evaluate small CNN and dense architectures across a consumer laptop CPU, an NVIDIA GPU and an ARM device. Randomize execution order, repeat each measurement in several sessions, report interval estimates for file reduction, p95, rejection rate and test-budget violations. Compare against fixed INT8, fixed pruning and the uncompressed reference. A useful result would quantify the storage cost of conservative selection. This extension is a proposal, with no novelty or publication claim.

## Reproduction

After installation run `python examples/study.py` to recompute the aggregate table from the five supplied reports. To retrain, use the following Python from a fresh directory.

```python
from edgeforge.engine import run
for seed in (42, 7, 19, 73, 101):
    name = "digits" if seed == 42 else f"seed{seed}"
    run(f"replication/{name}", seed=seed, iterations=2000)
```

Then use `python examples/study.py replication`. Raw timings and per-sample predictions are stored beside report.json. Exact values can vary with libraries, host load and CPU instructions. Dataset credits and links appear in README.md.
