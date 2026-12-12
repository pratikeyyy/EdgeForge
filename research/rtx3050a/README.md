# RTX 3050 A Laptop GPU · 12 December 2026

[Working paper](../EdgeForge-Study.pdf) · [Paired comparison](comparison.md) · [Selection audit](choices.json)

The 95th-percentile rule selected ResNet-18 FP16 for all four objectives under a one-point validation loss budget. It classified 147 of 153 test photos correctly. MobileNetV3-Small FP16 used less board energy but missed the validation threshold. ViT-B/16 classified 152 correctly at higher cost.

Each model JSON contains 300 synchronized timings per precision, aligned predictions and three board-energy trials. The single.json file records the separate one-image memory experiment. Run `python research/audit_gpu.py` from the repository root with NumPy installed to check the archived results.
