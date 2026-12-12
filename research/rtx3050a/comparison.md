# Within-model comparisons

Losses and fixes count changes from the same network in FP32. Each pair lists losses first. Speedup divides FP32 median time by variant median time. N/A means no measurement.

Device | NVIDIA GeForce RTX 3050 A Laptop GPU

|Variant|Validation lost / fixed|Test lost / fixed|Median ms|p95 ms|Speedup|Peak allocated MiB|Board mJ/call|
|---|---:|---:|---:|---:|---:|---:|---:|
|mobile-fp32|0 / 0|0 / 0|8.027|12.325|1.000x|164.350|139.553|
|mobile-fp16|0 / 0|0 / 0|11.457|25.280|0.701x|86.755|75.457|
|resnet-fp32|0 / 0|0 / 0|4.891|11.473|1.000x|234.825|157.202|
|resnet-fp16|0 / 0|0 / 0|6.157|11.234|0.794x|126.588|114.913|
|vit-fp32|0 / 0|0 / 0|17.243|18.984|1.000x|530.459|679.242|
|vit-fp16|0 / 0|0 / 0|19.416|40.325|0.888x|280.773|414.833|
