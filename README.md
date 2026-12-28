# EdgeForge

**Which AI model fits on your device?** EdgeForge benchmarks ONNX classifiers on your hardware and selects the smallest, fastest or most accurate model that meets your limits.

**[Explore the vision study](https://pratikeyyy.github.io/EdgeForge/vision.html)** · [Research code and data](research/README.md) · [Working paper](research/EdgeForge-Study.pdf) · [GPU replication notebook](research/GPU.ipynb)

**[Open the live demo](https://pratikeyyy.github.io/EdgeForge/)** · [Download the offline demo](https://github.com/pratikeyyy/EdgeForge/raw/refs/heads/main/runs/digits/index.html) · [60-second walkthrough](docs/media/walkthrough.mp4) · [Beginner’s guide](docs/GUIDE.md) · [Experiment results](docs/STUDY.md)

[![EdgeForge dashboard comparing 11 models under a validation accuracy budget](docs/media/dashboard.png)](https://pratikeyyy.github.io/EdgeForge/)

## Does FP16 help on a 4 GB laptop GPU?

On an RTX 3050 A Laptop GPU, all three PyTorch vision models preserved their FP32 predictions in FP16. Median board energy per call fell by 27–46%, while median latency rose by 13–43% in this session. ResNet-18 FP16 met the validation budget and used 114.91 mJ per call. [Explore the measurements and single-image memory profiles](research/rtx3050a/).

## Windows ONNX verification

The [digit run on Windows](research/windows-cuda.json) evaluated five FP32 graphs and their five FP16 conversions with CPU fallback disabled. All ten used CUDAExecutionProvider. The smallest eligible model was small-fp16 at 9,922 bytes, with 349 correct predictions on 360 test digits. The reference classified 354 correctly. The validation loss was within one point, but the test loss was 1.39 points. All latency samples in this archive are in microseconds.

To reproduce the run in a fresh Windows Python 3.12 environment, execute these commands at the repository root. The CLI trains on CPU and measures inference on CUDA. Use a new output path for each run.

```powershell
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[cuda,demo]" onnxruntime-gpu==1.23.2 onnx==1.19.1 scikit-learn==1.8.0 numpy==2.5.2
python -m edgeforge doctor
python -m edgeforge demo --device cuda --iterations 300 --out runs/windows-cuda
```

## When does compression cost too much accuracy?

A new [vision experiment](research/PAPER.md) compares seven PyTorch configurations on 153 ant and bee photos. ResNet-18 static INT8 retained 147 correct answers and reduced median CPU latency from 15.16 to 4.11 ms on the measurement host. Static INT8 on MobileNetV3-Small dropped from 144 to 73 correct. Applying quantization only to its linear layers recovered the original count.

The companion selector resamples paired validation outcomes. In a retrospective analysis of five digit splits, its 95th-percentile rule reduced observed test-budget violations from two to zero while mean file savings fell from 88.87% to 75.83%. The same splits helped motivate this rule. Independent replication is still needed.

## Can a 199 KiB digit reader fit in 10 KiB?

Yes, with a measurable trade-off. In the first experiment the original model recognized 354 of 360 handwritten digits. A 7.29 KiB model recognized 349. The fastest eligible alternative took more space. The dashboard lets you explore those choices and inspect every changed prediction.

## See the result in 60 seconds

Open the [live dashboard](https://pratikeyyy.github.io/EdgeForge/) or run [the recorded experiment](runs/digits/index.html) in a browser after extraction. All 11 digit models and the error explorer are embedded. No server or Python required. On GitHub, download the HTML file and open it in a browser. The Windows shortcut `Open-Demo.cmd` opens this page.

1. Enter 10 KiB. The 7.29 KiB Compact INT8 model fits the one percentage point validation budget.
2. Enter 5 KiB. No model fits and export switches off.
3. Reset, then choose **Lowest p95**. The 50% pruned FP32 network wins on this machine.
4. Reset and open **Error explorer**. Look at new errors and errors fixed separately.
5. Download ONNX saves the current recommendation. Inside Model inspector, use Download this model for any candidate. The original files on disk stay unchanged.

| Recorded CPU experiment | Result |
|---|---|
| Five seeds, 11 variants each | 55 model evaluations, 110,000 timed predictions |
| Mean file reduction vs each run's teacher | 88.87% |
| Mean test accuracy | 97.83% baseline and 97.28% selected |
| Mean of per-run median latencies | 8.84 µs baseline and 9.17 µs selected |
| Separate tiny classifier | Kept original 311-byte model |

The default policy minimizes file size. It sometimes chooses a slower model. See [the experiment note](docs/STUDY.md), [engineering questions](docs/INTERVIEW.md) and [beginner’s guide](docs/GUIDE.md).

## How it works

```mermaid
flowchart TD
  A[Train the demo network] --> B[Prune or train smaller networks]
  B --> C[Export ONNX models]
  D[Import a classifier and labeled data] --> C
  C --> E[Create precision variants]
  E --> F[Measure accuracy, size and latency]
  F --> G{Any model fits?}
  G -->|Yes| H[Rank and export the winner]
  G -->|No| I[Report the failed constraints]
```

The imported classifier path supports precision conversion. Structured pruning and distillation use the included trainable architecture. The original model always competes. In the [Wine experiment](runs/wine/comparison.csv), both quantized files grew, so EdgeForge kept the original.

## Reproduce locally

Tested on Linux x86-64 with Python 3.12. Windows users with Python 3.12 and the py launcher can double-click `Run-Windows.cmd` to create .venv, install CPU packages and run a new benchmark. First setup downloads PyTorch and supporting packages. This shortcut is separate from the offline report. For manual setup in PowerShell from the extracted project folder, run the following.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -e ".[cpu,demo,test]"
.\.venv\Scripts\python.exe -m edgeforge doctor
.\.venv\Scripts\python.exe -m edgeforge demo --out runs/local-01 --iterations 2000
Start-Process .\runs\local-01\index.html
```

On Linux in a fresh shell use the following.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[cpu,demo,test]"
edgeforge doctor
edgeforge demo --out runs/local-01 --iterations 2000
python -m pytest -q
python examples/predict.py
python examples/study.py
```

The rest of the commands assume that your virtual environment is active. Use a new output folder for each experiment. EdgeForge refuses to overwrite directories.

### Bring a model

Use trusted single-file ONNX classifiers. One float32 input with batch size 1 support, one finite [1, C] score output for C ≥ 2. Supply preprocessed float32 arrays x_val and x_test with sample axis first, plus 1D integer arrays y_val and y_test with zero-based labels, in a NumPy .npz archive. Add x_cal from a separate training split to enable static INT8. Never calibrate on holdout rows. No pickle loading. Keep sensitive datasets and result files private.

```sh
python examples/wine.py
edgeforge inspect wine-input/wine.onnx
edgeforge optimize --model wine-input/wine.onnx --data wine-input/data.npz --out runs/local-wine
edgeforge demo --out runs/local-speed --objective speed --drop 1 --max-kib 100 --max-us 30
```

The independent wine example uses standardized inputs. Retain preprocessing.npz when deploying. For inference on digits flatten the 8 × 8 image row by row, divide the original 0–16 values by 16, and use argmax over logits. See examples/predict.py.

### SDK and API

```python
from edgeforge.engine import run
from edgeforge.policy import select

report = run("runs/local-sdk", objective="size", drop=1.0, max_kib=10)
print(report["winner"])
print(select(report["rows"], objective="speed", max_us=15))
```

Run `edgeforge serve --root runs` to serve completed experiments on 127.0.0.1 port 8765. Open [the API documentation](http://127.0.0.1:8765/docs) for interactive calls. The API is read-only. New training runs are launched through the CLI or Python. Folder names for the API use letters, digits, underscores and hyphens.

| HTTP GET | Purpose |
|---|---|
| /api/runs | List completed reports |
| /lab/digits/ | View the main benchmark |
| /api/runs/digits | Fetch metrics and environment |
| /api/runs/digits/select?objective=size&drop=1&max_kib=10 | Return the selected ID and download route |
| /lab/digits/models/small-int8.onnx | Download one model |

### Project map

| Module | Responsibility |
|---|---|
| training.py | PyTorch training, structured channel removal, distillation and export parity |
| engine.py | ONNX inspection, conversion, benchmarking orchestration and evidence files |
| measure.py | Isolated inference, sampled host RSS, predictions and latency samples |
| policy.py | Budget checks, deterministic selection and Pareto frontier |
| render.py and lab.html | Offline report with a browser implementation of the selection rule |
| server.py | Optional FastAPI service over completed runs |

Each experiment stores report.json, comparison.csv, per-model timing and prediction logs, individual ONNX graphs, and selected.onnx when a feasible candidate exists. The browser is a replay of these measurements. It cannot profile your device until you run the Python benchmark there. Custom HTML reports link to their neighboring models folder. Move the whole folder together.

### Hardware options and limits

- CPU mode tries dynamic per-channel INT8 on MatMul/Gemm and calibration-based static INT8 when x_cal is provided. A graph without supported operators may retain only the original. Unsupported conversions appear in the Method tab.
- For CUDA, use a separate environment with compatible GPU drivers, CUDA and cuDNN. Install PyTorch for training, then `python -m pip install -e ".[cuda,demo]"`. Check `edgeforge doctor` and run `edgeforge demo --device cuda --out runs/local-gpu`. This experimental path compares original and FP16 inference with CPU fallback disabled. The training code runs on CPU. The vision dashboard separately replays PyTorch measurements.
- Disk size, sampled host process RSS and GPU VRAM are different measures. This version has no VRAM budget, TensorRT engine or mobile runtime. It supports structured pruning and distillation on the included trainable architecture only. Imported graphs use precision conversion.
- Demo training uses PyTorch. Some ONNX Runtime releases may also load PyTorch during quantization. Use the full documented environment for conversions.
- Optional container build with `docker build -t edgeforge-lab .` and `docker run --rm -v "$PWD/runs:/outputs" edgeforge-lab demo --out /outputs/local-docker` in a POSIX shell. The image builds the CLI. GitHub Actions runs the CPU test suite and a training smoke test. The [Docker smoke test](https://github.com/pratikeyyy/EdgeForge/actions/workflows/docker-smoke.yml) builds the CPU image, disables networking during inference and checks all 11 candidates, the HTML report and the selected model.

### Data and attribution

Digits are from E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, via sklearn.datasets.load_digits. The error explorer renders color-mapped examples from the scikit-learn subset. The secondary example uses [Wine](https://archive.ics.uci.edu/dataset/109/wine), via sklearn.datasets.load_wine. UCI data is credited under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Model benchmarks are local experimental results.
