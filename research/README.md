# How much accuracy can a smaller model cost?

[Interactive results](https://pratikeyyy.github.io/EdgeForge/vision.html) · [Working paper](EdgeForge-Study.pdf) · [Manuscript source](PAPER.md) · [GPU notebook](GPU.ipynb)

This extension compares a simple loss limit with a more cautious rule. The method resamples paired validation outcomes and applies the loss limit to a high percentile. It can filter on storage, measured tail latency, host RSS, GPU allocation or GPU energy. A missing measurement makes a candidate ineligible for the corresponding budget. The original digit dashboard continues to show the earlier point-estimate rule.

On the five recorded digit splits the 95th-percentile policy traded 13.03 percentage points of storage savings for two fewer observed violations. This is a retrospective pilot. The percentile is a decision score and carries no guarantee on a new dataset.

## Replay without downloading weights

From the repository root in Python 3.12, install NumPy 2.3.5, scikit-learn 1.8.0 and pytest. The commands below use the archived scores. The first command regenerates research/results/selection.json.

~~~sh
python research/study.py
python research/adaptive.py runs/digits --rule p95 --max-bytes 60000
python research/adaptive.py research/results --vision --goal p95_ms --max-bytes 12000000
python -m pytest -q research
~~~

Each decision includes an audit of lost and recovered validation predictions, the three loss statistics and any rejection reasons. Use --export chosen.onnx with a digit run to copy the selected graph into a new file. Vision exports are PyTorch state dictionaries and require a new training run with --keep and a .pt destination.

## Reproduce the vision experiments

The pinned reference stack uses Python 3.12 on Linux x86-64. Use a new virtual environment and allow about 2 GB for the dataset, model weights and outputs in addition to packages. The first run downloads three ImageNet V1 checkpoints and the PyTorch tutorial archive. The dataset hash is checked. Only predictions and measurements are distributed here.

~~~sh
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r research/requirements.txt
python research/vision.py --model mobile --out local-vision --keep
python research/vision.py --model resnet --out local-vision --keep
python research/vision.py --model vit --out local-vision --keep
python research/adaptive.py local-vision --vision --rule p95 --export selected.pt
~~~

The CPU test uses PyTorch FX static quantization on the convolutional models and dynamic quantization of supported linear layers for the transformer and the MobileNet control. These APIs are version-sensitive. The weights belong with the matching architecture and preprocessing. They are separate from the original ONNX pipeline. Raw logs in results contain validation and evaluation predictions in split order and each timed call in milliseconds.

## Paired prediction analysis

[CPU comparison](comparison.md) · [Paper appendix](PAPER.md#appendix-a-which-predictions-changed)

From the repository root run `python research/paired_report.py research/results` to reproduce the comparison. The GPU runner now includes `comparison.md` in each new ZIP. To analyze older results, extract the ZIP and pass its directory to the same script.

## GPU replication and energy

[Open the notebook in Google Colab](https://colab.research.google.com/github/pratikeyyy/EdgeForge/blob/main/research/GPU.ipynb). Select a GPU runtime if available and run all cells. For a local NVIDIA machine use an environment with a working CUDA-enabled torch and compatible torchvision, then run the following commands from the project root.

~~~sh
python -m pip install scikit-learn threadpoolctl nvidia-ml-py
python research/gpu_run.py --out gpu-results
python research/adaptive.py gpu-results --vision --goal energy_mj --max-vram-mib 3500
~~~

The runner compares FP32 and FP16 per architecture, synchronizes timed GPU calls and saves a local ZIP with results. Peak allocated memory includes evaluation batches and inputs held by PyTorch. It is not a minimum deployment requirement. The NVIDIA cumulative counter measures whole-board millijoules. The runner uses three windows of at least three seconds, reports the median mJ per call and does not subtract idle power. Use one isolated GPU. If energy is unavailable the recorded value is null and the energy objective returns no winner. A shared GPU can distort measurements. The [RTX 3050 A archive](rtx3050a/) includes a second pass with one input resident at a time. The [paper](PAPER.md) distinguishes both memory measurements.

### Reproduce the Windows CUDA study

The run used driver 617.71, the Windows Balanced plan, Python 3.12.10, torch 2.11.0+cu128, torchvision 0.26.0+cu128, NumPy 2.5.2, SciPy 1.17.0, scikit-learn 1.8.0, joblib 1.5.3, threadpoolctl 3.6.0, Pillow 12.3.0 and nvidia-ml-py 13.580.82. The runner came from commit 45f5e05. Use the GPU commands above with a fresh output path, then run `python research/single.py gpu-results` to collect the second pass. It refits each head using the same split and streams all 233 images individually through CUDA. The original ZIP covers the first pass only.

Run `python research/audit_gpu.py` with NumPy to validate the committed archive. It checks the predictions, latency percentiles, energy calculations, memory fields, paired report and all four choices. The energy windows and timing loop are separate. Dividing energy by the median latency does not reproduce average power.

## Reproduction checklist

- Record commit, package versions, CPU or GPU model and driver, thread settings and power mode.
- Save raw logs before changing budgets. Separate calibration, validation and final evaluation data.
- Recheck batch-one accuracy on the actual target. Repeat runs with randomized candidate order for performance claims.
- Do not upload private images, credentials, virtual environments or downloaded pretrained weights.

See [the study](PAPER.md) for attribution, limitations and research questions.
