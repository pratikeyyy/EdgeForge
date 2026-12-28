# Choosing smaller classifiers under an accuracy budget
## A paired validation study of model compression on digits and photographs
### Abstract
How much storage should a developer trade for a lower risk of losing accuracy? We evaluate a selection rule that uses paired validation predictions instead of only the difference between two accuracy scores. Across five overlapping splits of handwritten digits, a point estimate saved 88.87% of model bytes on average but exceeded a one percentage point test-loss target twice. A 95th-percentile bootstrap rule saved 75.83% and exceeded the target on none of these splits. A separate transfer-learning experiment compared seven configurations on ant and bee photographs. Quantized ResNet-18 retained 147 of 153 correct predictions by count, while static quantization of MobileNetV3-Small reduced its score from 144 to 73. On an RTX 3050 A Laptop GPU, FP16 preserved all observed FP32 decisions across three backbones. Median board energy per call fell by 27-46% while median latency rose by 13-43% in one session. These exploratory observations motivate independent evaluation of validation uncertainty and conversion failures.
### 1. Motivation
An accuracy allowance set on validation data does not ensure the same result on unseen inputs. Two candidates can have equal validation accuracy while disagreeing on many individual cases. Replacing aggregate comparisons with paired outcomes allows a selector to account for this difference. The practical question is whether a more cautious rule can reduce observed budget violations at an acceptable storage cost.
### 2. Related work
Integer inference can reduce computation and storage [1]. HAQ uses hardware feedback to select mixed precision [2]. Here the search space is a finite collection of trained models and conversions. We measure costs directly on the evaluation host. Risk-controlling prediction sets [3] illustrate how formal guarantees can be constructed for a different prediction task. Our percentile rule is a heuristic. It provides no distribution-free, simultaneous or post-selection coverage guarantee.
### 3. Scope and contribution
This study contributes an implementation, paired prediction logs and a reproducible comparison against the earlier EdgeForge rule. We use established resampling and compression techniques. Algorithmic novelty has not been established. The photographs add a second task and different software stack. Costs are compared within each task only.
---
# Decision rule and protocol
### 4. Paired loss on validation examples
For each labeled validation instance, assign +1 when the reference alone is correct, −1 when the candidate alone is correct and 0 otherwise. The mean of these values multiplied by 100 is the candidate’s accuracy loss in percentage points. Net loss can be negative. Errors shared by both models have zero contribution to the difference.
We resample the three outcome counts with a multinomial distribution using their empirical frequencies and the original validation size. This is equivalent to sampling aligned pairs with replacement for the mean statistic. For each candidate, 20,000 draws use NumPy generator seed 42. We compare the mean loss with the 90th and 95th percentiles of the resampled losses using the higher order statistic.
A candidate qualifies when its chosen statistic is at most one point and every requested resource ceiling is met. Missing required measurements disqualify it. Among qualifying candidates we minimize serialized bytes, then the chosen loss statistic, mean loss and identifier. The reference competes. If no model fits, the selector abstains. Additional goals include p95 latency, process RSS, GPU memory and energy where measured.
### 5. Handwritten digits
We reuse five earlier CPU runs on the scikit-learn subset of UCI optical digits [4]. Stratified splits use seeds 42, 7, 19, 73 and 101 with 1,078 training, 359 validation and 360 test samples each. We reconstruct labels and verify recorded correct counts before running the comparison. Test values enter evaluation only after each policy decision.
Each split has eleven ONNX graphs. The reference has hidden widths 256 and 128. Removing 50% or 75% of hidden units gives two pruned models. Two 48/24 students use labels alone or distillation with temperature 3. All five networks have FP32 and dynamic INT8 versions. A static INT8 reference uses 128 training examples for calibration. The archived training and timing protocol is documented in docs/STUDY.md.
### 6. Analysis boundaries
The digit results informed the design of this follow-up. Split overlap and prior inspection prevent a confirmatory interpretation. A bootstrap cannot invent an unobserved disagreement. Candidates with exactly matching validation correctness receive zero paired loss in every draw, even if their future errors differ.
---
# Results across tasks
### 7. Storage and validation uncertainty
Mean savings and test loss are computed relative to the reference in each run. A breach is a test accuracy loss strictly above one percentage point. The last column counts breaches over the five digit splits.
|Selector|Mean saving|Mean test loss|Breaches|
|---|---:|---:|---:|
|Point estimate|88.87%|0.556 pp|2 / 5|
|Bootstrap 90th|76.08%|0.278 pp|1 / 5|
|Bootstrap 95th|75.83%|0.111 pp|0 / 5|
The 95th-percentile rule chose the dynamically quantized reference four times and the half-pruned INT8 graph once. On seed 101 it gave up a candidate that improved test accuracy by 0.56 points. Conservatism has an opportunity cost. Always choosing the reference would avoid every breach but save no storage.
### 8. Transfer learning on photographs
We fit binary logistic heads on frozen ImageNet features from ResNet-18 [5], MobileNetV3-Small [6] and ViT-B/16 [7]. The PyTorch hymenoptera archive [8] supplied 244 training images. We allocated 164 to fitting and 80 to validation with stratified seed 42. The 153 supplied validation images serve as the final evaluation set. We used each model’s V1 weight transforms and logistic regression with C = 1. Static x86 FX quantization used 64 fitting inputs. Dynamic linear conversion was used for ViT and as an exploratory MobileNet follow-up.
|Configuration|MiB|Val / 80|Test / 153|p50 ms|p95 ms|
|---|---:|---:|---:|---:|---:|
|Mobile FP32|5.92|77|144|4.27|5.64|
|Mobile static INT8|1.74|42|73|5.73|10.89|
|Mobile linear INT8|4.23|77|144|7.14|9.61|
|ResNet FP32|42.71|79|147|15.16|22.95|
|ResNet static INT8|10.78|79|147|4.11|4.90|
|ViT FP32|327.36|80|152|163.28|225.96|
|ViT linear INT8|165.37|80|149|97.88|138.09|
All three rules chose ResNet INT8 using ResNet FP32 as the reference. The two ViT variants tied on validation and differed by three test hits. Full per-example predictions are archived alongside the measured latencies.
---
# Interpretation and next experiment
### 9. Measurements and limitations
The vision study used an AMD EPYC 9V74 CPU, four PyTorch threads, Python 3.12, torch 2.8.0+cpu and torchvision 0.23.0+cpu. Files are serialized state dictionaries. Accuracy used batches of up to eight, while latency used 12 warm-ups and 100 timed batch-one calls per candidate on preprocessed inputs. Dynamic quantization can depend on batch composition. It is important to remeasure accuracy at the deployment batch size. These CPU measurements exclude image decoding and model loading.
The smaller static MobileNet lost 71 correct decisions. A follow-up using dynamic linear quantization recovered the FP32 count but was slower in this run. We did not isolate which layer caused the failure. The follow-up was selected after observing the failure. Host sharing, including overlapping work during the follow-up, fixed candidate order and limited repetitions make timing differences descriptive. Appendix B reports the separate CUDA experiment.
### 10. Replication proposal and conclusion
Freeze the rule and budgets before opening a fresh holdout. Use writer-disjoint digits and an external photo dataset. Compare fixed INT8, the reference, point selection and paired resampling with identical candidate sets. Randomize execution order across at least five sessions per device. Record paired error rates, abstentions, file size, latency and energy where available. Test whether the observed reduction in breaches persists after accounting for selection over multiple candidates.
The result worth replicating is a trade-off. More cautious selection saved about 13 percentage points less storage while avoiding two observed digit breaches. A larger independent evaluation is needed before making operational reliability claims.
### References
[1] Jacob et al. Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. CVPR, 2018. arXiv:1712.05877.
[2] Wang et al. HAQ. Hardware-Aware Automated Quantization with Mixed Precision. CVPR, 2019. arXiv:1811.08886.
[3] Bates et al. Distribution-Free, Risk-Controlling Prediction Sets. 2021. arXiv:2101.02703.
[4] Alpaydin and Kaynak. Optical Recognition of Handwritten Digits. UCI, 1998. DOI 10.24432/C50P49.
[5] He et al. Deep Residual Learning for Image Recognition. CVPR, 2016. arXiv:1512.03385.
[6] Howard et al. Searching for MobileNetV3. ICCV, 2019. arXiv:1905.02244.
[7] Dosovitskiy et al. An Image is Worth 16x16 Words. ICLR, 2021. arXiv:2010.11929.
[8] PyTorch. Transfer Learning for Computer Vision Tutorial. docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html.

---
# Appendix A. Which predictions changed?

### Paired outcomes on the CPU benchmark
Each row compares a compressed model with its own FP32 version on the same images. A loss means compression changed a correct answer to an error. A fix means it corrected an error. Each cell shows losses / fixes.

|Compressed model|Validation (80)|Test (153)|
|---|---:|---:|
|MobileNetV3-Small static INT8|36 / 1|74 / 3|
|MobileNetV3-Small linear INT8|0 / 0|0 / 0|
|ResNet-18 static INT8|0 / 0|0 / 0|
|ViT-B/16 linear INT8|0 / 0|3 / 0|

### What the totals conceal
MobileNet static INT8 changed 77 test decisions. Three fixes offset part of the 74 losses, leaving a net decline of 71. Linear INT8 preserved every observed MobileNet decision, but increased median CPU latency from 4.27 to 7.14 ms.
ResNet static INT8 matched all 153 FP32 test predictions, including six shared errors. Its median CPU latency fell from 15.16 to 4.11 ms. Agreement on these images cannot establish equivalence on new inputs.

### Why the validation rule needs another test
Both ViT variants classified all 80 validation images correctly. Resampling those pairs always yields zero observed loss. On the test split, compression introduced three errors and fixed none, a 1.96 percentage point drop relative to ViT FP32. This comparison uses a different reference from the deployment selector, which compares every model with ResNet FP32.
Appendix B evaluates a different conversion on the same photos. The repeated images provide no independent test of generalization.

### Reproduction
Run python research/paired_report.py research/results from the repository root. The report uses recorded labels, predictions and timings. No model retraining is required.
---
# Appendix B. Inference on a 4 GB GPU
### Protocol and hardware
On 12 December 2026 we ran the three frozen backbones from Section 8 on an NVIDIA GeForce RTX 3050 A Laptop GPU (4,094 MiB, 35 W cap). Windows used Balanced mode, driver 617.71, PyTorch 2.11.0+cu128 and torchvision 0.26.0+cu128. The original CPU fitting procedure preceded CUDA inference. Each architecture ran in a fresh process, FP32 first. Both precisions used the same fitted head.
After 12 warm-ups we timed 300 synchronized batch-one calls per row on resident validation tensors. Times include host dispatch and synchronization. Three subsequent windows of at least three seconds apiece measured the change in the NVIDIA cumulative board energy counter divided by completed calls. We give the median in mJ per call, including idle draw. This excludes the rest of the laptop.
### Performance and peak allocated memory
|Model|Val|Test|p50 ms|p95 ms|mJ/call|Full MiB|One MiB|
|---|---:|---:|---:|---:|---:|---:|---:|
|mobile-fp32|77|144|8.03|12.32|139.55|164.35|17.52|
|mobile-fp16|77|144|11.46|25.28|75.46|86.76|13.37|
|resnet-fp32|79|147|4.89|11.47|157.20|234.82|62.09|
|resnet-fp16|79|147|6.16|11.23|114.91|126.59|35.73|
|vit-fp32|80|152|17.24|18.98|679.24|530.46|345.13|
|vit-fp16|80|152|19.42|40.32|414.83|280.77|184.41|
Val and Test count correct answers out of 80 and 153. FP16 preserved every FP32 prediction. A second pass with one image at a time reproduced all predictions from evaluation batches of up to eight.
Full includes 233 resident images and evaluation workspaces. One streams a single image from host memory. Both report peak PyTorch allocation, excluding driver overhead. The streaming pass retained a 9.125 MiB baseline after the first configuration. Peaks include this baseline. For ResNet FP16, the model added 21.36 MiB and the allocator reserved up to 48 MiB.
### What the budget changes
MobileNet FP16 drew the least energy per call but scored 6.25 points of loss at the bootstrap 95th percentile against ResNet FP32. Both MobileNet variants exceeded the one-point limit. ResNet FP16 won all four remaining comparisons for bytes, p95 latency, energy and full peak allocation. ViT FP16 got five more test photos right at 3.61 times the board energy per call.
ResNet FP16 saved 26.9% in median energy but took 25.9% longer at the median. Its p95 advantage was only 0.24 ms. Energy and latency used separate loops. ViT FP32 energy ranged from 600 to 880 mJ per call across windows. Fixed order, changing clocks and background activity may influence these results. A single session cannot establish a stable ranking.
---
# Appendix C. Windows ONNX verification
### A second runtime on the same laptop
On 28 December 2026 we evaluated the digit pipeline with ONNX Runtime GPU 1.23.2, ONNX 1.19.1, Python 3.12.10 and PyTorch 2.11.0+cu128 on Windows. The RTX 3050 A Laptop GPU used driver 617.71. The demo used seed 42, with 1,078 training, 359 validation and 360 test digits. Training ran on CPU. Each inference worker required CUDAExecutionProvider and disabled CPU fallback.
The converter initially placed an input cast after its consumer. We sorted the converted graph topologically and checked each model before inference. All ten graphs passed. Each worker used one thread, 40 warm-up calls and 300 timed batch-one calls. Times include host dispatch and transfers. Rows give correct counts and latency in microseconds.
### Accuracy and latency by exported graph
|Graph|Bytes|Val / 359|Test / 360|p50 us|p95 us|
|---|---:|---:|---:|---:|---:|
|baseline|203742|349|354|178.4|566.1|
|baseline-fp16|102506|349|354|205.5|440.19|
|distilled|18611|345|348|183.8|381.84|
|distilled-fp16|9926|345|348|217.55|408.92|
|prune50|69338|346|349|161.4|228.41|
|prune50-fp16|35299|346|349|284.05|750.54|
|prune75|26709|342|342|172.35|579.41|
|prune75-fp16|13974|342|342|218.85|696.17|
|small|18607|348|349|261.7|622.26|
|small-fp16|9922|348|349|172.6|514.13|
### The validation allowance did not transfer
The size objective selected small-fp16. It retained 348 of 359 validation hits against 349 for the reference, a loss of 0.28 points. On test data it lost five correct answers, or 1.39 points. The valid selection therefore missed the one-point target on the test set. The two compact variants achieved equal test counts. Most storage savings came from the smaller architecture, with FP16 reducing its file by a further 46.7%.
This run uses the original point rule. It reuses the digit data and does not independently validate the bootstrap rule. The latency comparison covers a single session. The GPU energy and allocation results in Appendix B apply only to the PyTorch photograph task.
### Reproduction and evidence
The repository README gives pinned commands. The file research/windows-cuda.json contains the per-graph predictions, timings, provider, hardware details and model checksums. The container check independently runs the CPU demo with networking disabled after the build.

---
# Appendix D. Energy and latency
The PDF plots the median and range of the three board-energy windows in Appendix B. The following table gives the observed changes from FP32 to FP16. A negative number indicates a reduction.

|Backbone|Board energy per call|Median latency|
|---|---:|---:|
|MobileNetV3-Small|-45.9%|+42.7%|
|ResNet-18|-26.9%|+25.9%|
|ViT-B/16|-38.9%|+12.6%|

The measurements come from separate loops in a single session. Rebuild the PDF from the repository root with Python 3.12 and fpdf2 2.8.5 using `python research/build_paper.py`. The figure uses the individual energy trials in the RTX 3050 A archive.
