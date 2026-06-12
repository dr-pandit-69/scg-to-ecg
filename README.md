# ODE-Regularized Dual-Domain Adversarial SCG-to-ECG Reconstruction Without Subject Calibration


This work has been accepted at **CIBCB 2026, Athens, Greece**, and was conducted
by students of **Mahindra University**.

The repository trains a transformer generator that reconstructs ECG from SCG,
uses time- and frequency-domain discriminators, and evaluates waveform
reconstruction, heart rate, and time-domain HRV metrics.

## Project Status

The repository contains the complete training and evaluation pipeline, a fixed
experiment configuration, automated tests, and a GitHub Actions workflow.
Contributions should follow [CONTRIBUTING.md](CONTRIBUTING.md).

## Important Reproducibility Note

This package preserves the historical paper-era protocol so that the available
run artifacts can be traced to code. The protocol splits the 60 condition
records independently into 42 training, 6 validation, and 12 test records.
Consequently, recordings with the same volunteer number but different condition
prefixes can occur in different splits. This is a record-level split and should
not be interpreted as a strict participant-grouped split.

Only experiments supported by the available implementation and saved run
artifacts are included. Historical ablation and external-baseline tables are not
claimed as reproducible by this package.

## Repository Layout

```text
scg-to-ecg/
|-- configs/paper_protocol.json
|-- src/scg_to_ecg/
|-- tests/
|-- data/                 # local CEBSDB download
|-- checkpoints/          # locally trained checkpoints
|-- outputs/              # timestamped reports and figures
`-- reference_results/    # verified historical result summaries
```

All default paths are resolved relative to this directory. Commands may be run
from another working directory after the editable installation. Paths can be
overridden with `--data-root`, `--checkpoint-dir`, and `--output-dir`.

## System Requirements

- Python 3.11, 3.12, or 3.13
- Approximately 5 GB of free disk space for CEBSDB and generated files
- An NVIDIA GPU is recommended for full training
- CPU and Apple MPS execution are supported, but full 60-epoch training can be
  substantially slower

The published configuration uses a batch size of 16. GPU memory requirements
depend on the PyTorch build and execution profile. If batch size 16 does not fit,
set a smaller value explicitly with `--batch-size`; the program never changes
scientific parameters silently.

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Linux and macOS:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Upgrade packaging tools:

```bash
python -m pip install --upgrade pip setuptools wheel
```

### Install PyTorch With the Appropriate CUDA Runtime

Install exactly one PyTorch option before the remaining dependencies.

**NVIDIA CUDA 12.6**, suitable for many supported NVIDIA systems:

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu126
```

**NVIDIA CUDA 12.8**, intended for newer NVIDIA hardware and drivers:

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
```

**CPU-only Linux or Windows**:

```bash
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

**macOS**, including Apple Silicon:

```bash
python -m pip install torch==2.11.0
```

Official PyTorch wheels include their CUDA runtime libraries. In the normal
installation path, users need a compatible NVIDIA display/compute driver but do
not need to install a separate CUDA Toolkit. A standalone toolkit is generally
needed only when building PyTorch or custom CUDA extensions from source.

Check the current compatibility selector before installation:

- [PyTorch installation guide](https://pytorch.org/get-started/locally/)
- [PyTorch CUDA documentation](https://docs.pytorch.org/docs/stable/notes/cuda.html)

Verify the NVIDIA driver:

```bash
nvidia-smi
```

Verify that the installed PyTorch build can use CUDA:

```bash
python -c "import torch; print('torch:', torch.__version__); print('CUDA runtime:', torch.version.cuda); print('available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"
```

`torch.cuda.is_available()` must print `True` for NVIDIA GPU execution. If it is
`False`, confirm that the driver is functioning and reinstall PyTorch using the
appropriate CUDA wheel from the official selector.

Install the remaining pinned dependencies and this package:

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

Run the environment doctor:

```bash
python -m scg_to_ecg doctor
```

The doctor reports Python and PyTorch versions, CUDA runtime availability,
detected GPU memory, CPU count, a starting batch-size recommendation, and the
output of `nvidia-smi`. It also writes a timestamped Markdown report under
`outputs/`.

## CUDA Execution Profiles

### Reproducible Profile

This is the default:

```bash
python -m scg_to_ecg train --profile reproducible
```

It fixes Python, NumPy, and PyTorch seeds, requests deterministic algorithms,
disables cuDNN benchmarking, and leaves mixed precision disabled. CUDA AMP can
be requested explicitly:

```bash
python -m scg_to_ecg train --profile reproducible --amp
```

AMP can introduce small numerical differences from full FP32 execution.

### Fast Profile

```bash
python -m scg_to_ecg train --profile fast
```

On CUDA, this profile enables:

- Automatic mixed precision with gradient scaling
- TF32 matrix multiplication and convolution on supported GPUs
- cuDNN algorithm benchmarking
- Pinned host memory and non-blocking device transfers
- Persistent workers and prefetching when `--num-workers` is greater than zero
- Fused Adam when supported by the installed PyTorch build

Optional model compilation can be requested:

```bash
python -m scg_to_ecg train --profile fast --compile
```

If compilation or fused Adam is unavailable, execution falls back to the
standard implementation. For in-memory datasets, begin with
`--num-workers 0`; additional workers can increase memory use, particularly on
Windows.

## Dataset

Download CEBSDB directly from PhysioNet:

```bash
python -m scg_to_ecg download
```

The downloader:

1. Stores data under `data/cebsdb/`.
2. Resumes `.part` downloads when the server supports range requests.
3. Verifies every file against the published `SHA256SUMS.txt`.
4. Confirms that all 60 WFDB records are present.

Verify an existing download:

```bash
python -m scg_to_ecg verify-data
```

Dataset source: [Combined measurement of ECG, Breathing and
Seismocardiograms](https://physionet.org/content/cebsdb/1.0.0/).

The loader uses WFDB physical signals. Header-specific gains and offsets are
therefore applied before preprocessing.

## Quick Validation

Run a small real-record workflow before full training:

```bash
python -m scg_to_ecg smoke-test --device auto --record b001 --windows 4
```

For a CPU-only validation:

```bash
python -m scg_to_ecg smoke-test --device cpu --record b001 --windows 2
```

## Full Reproduction

Train using the fixed paper protocol:

```bash
python -m scg_to_ecg train \
  --config configs/paper_protocol.json \
  --device auto \
  --profile reproducible
```

The best checkpoint is written to `checkpoints/best.pt`. This code-only release
does not distribute pretrained weights.

Evaluate the 12 fixed test records:

```bash
python -m scg_to_ecg evaluate-reconstruction \
  --config configs/paper_protocol.json \
  --checkpoint checkpoints/best.pt
```

Evaluate heart rate and HRV on all 60 records:

```bash
python -m scg_to_ecg evaluate-hrv \
  --config configs/paper_protocol.json \
  --checkpoint checkpoints/best.pt
```

Run training and both evaluations:

```bash
python -m scg_to_ecg reproduce \
  --config configs/paper_protocol.json \
  --device auto \
  --profile reproducible
```

For a faster diagnostic HRV run without bootstrap confidence intervals, add
`--no-ci`.

## Historical Split

The exact record manifest is stored in `configs/paper_protocol.json`.

| Split | Records | Expected windows |
|---|---:|---:|
| Training | 42 | 50,020 |
| Validation | 6 | 7,194 |
| Test | 12 | 14,388 |

Training stops with an error if the full dataset produces different window
counts. This prevents accidental preprocessing or protocol drift.

## Verified Historical Results

The artifact-supported condition means are:

| Condition | MAE | RMSE | PRD | PCC |
|---|---:|---:|---:|---:|
| Basal | 0.075 | 0.166 | 15.802 | 0.9847 |
| Music | 0.110 | 0.217 | 20.375 | 0.9738 |
| Post-Music | 0.081 | 0.163 | 15.608 | 0.9865 |

The available 60-record NeuroKit2 0.2.13 evaluation reported a mean absolute
heart-rate error of 0.0445 bpm, a mean heart-rate bias of 0.037 bpm, and a
Bland-Altman 95% limits-of-agreement half-width of 0.207 bpm.

These values describe the archived run. Retraining can produce small numerical
differences across GPU architectures, drivers, CUDA libraries, and PyTorch
kernels. Detailed supported results are under `reference_results/`.

## Outputs

Major commands write summaries using:

```text
outputs/<name>_<parameters>_<YYYYMMDD_HHMMSS>.md
```

Checkpoints are written only under `checkpoints/`. Evaluation figures are
written under `outputs/` and linked from their corresponding Markdown reports.

## Tests

After installing the CPU or CUDA PyTorch build:

```bash
python -m pytest
```

The tests cover configuration and relative paths, the fixed protocol, model
shapes and gradients, metrics, checkpoint loading, runtime profiles, checksum
parsing, and timestamped report naming.

The same test suite runs automatically through GitHub Actions for pushes and
pull requests.
