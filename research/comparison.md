# Within-model comparisons

Losses and fixes count changes from the same network in FP32. Each pair lists losses first. Speedup divides FP32 median time by variant median time. N/A means no measurement.

Device | cpu

|Variant|Validation lost / fixed|Test lost / fixed|Median ms|p95 ms|Speedup|Peak allocated MiB|Board mJ/call|
|---|---:|---:|---:|---:|---:|---:|---:|
|mobile-fp32|0 / 0|0 / 0|4.273|5.639|1.000x|N/A|N/A|
|mobile-int8|36 / 1|74 / 3|5.732|10.887|0.745x|N/A|N/A|
|mobile-linear8|0 / 0|0 / 0|7.136|9.607|0.599x|N/A|N/A|
|resnet-fp32|0 / 0|0 / 0|15.162|22.951|1.000x|N/A|N/A|
|resnet-int8|0 / 0|0 / 0|4.108|4.899|3.690x|N/A|N/A|
|vit-fp32|0 / 0|0 / 0|163.278|225.960|1.000x|N/A|N/A|
|vit-int8|0 / 0|3 / 0|97.876|138.094|1.668x|N/A|N/A|
