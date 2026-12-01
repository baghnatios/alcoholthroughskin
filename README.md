# Alcohol Through Skin

**BME 307 · Computer Project 2**

Brandon Aghnatios, Ege Ozemek, and Nathan Tweneboa-Kodua

A wrist alcohol sensor samples ethanol after it crosses skin. We model that transport, then test how much of the earlier blood-alcohol curve can be recovered from wrist measurements. The experiments cover overlapping peaks, ambiguous blood histories, held-out human records, early calibration, extra measurements, and simulated sensor design.

## Recreate the figures

The following commands work in **macOS Terminal**, Linux, or the terminal in VS Code. Install [Git](https://git-scm.com/install/) and [Python 3.12](https://www.python.org/downloads/) first. Python 3.12.15 was used for verification.

```sh
cd ~/Desktop
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/baghnatios/alcoholthroughskin.git
cd alcoholthroughskin
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install --no-deps -e .
python -m pytest -q
python scripts/course_figures.py
```

Open **`output/figures/Figure book.pdf`**. The same directory holds individual `png/`, `pdf/`, and `svg/` exports, an overview, and **`Figure sources.md`**, which identifies the data and generator for every figure. The figure script uses the checked-in inputs and needs no network access after installation. It also regenerates the simulated signals and inverse predictions used in the example plots.

For **PowerShell**, use these commands in place of the first five lines, then run the same four `python` commands above.

```powershell
Set-Location "$HOME\Desktop"
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone https://github.com/baghnatios/alcoholthroughskin.git
Set-Location alcoholthroughskin
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, run each subsequent command with `.\.venv\Scripts\python.exe` in place of `python`. For a different output location, pass `--out PATH` to the figure script.

## Run the C++ solver and benchmark

The figure and experiment workflow uses the threaded C++ solver when available and retains a SciPy reference. Install a C++17 compiler (Xcode Command Line Tools on macOS, GCC or Clang on Linux, or Visual Studio Build Tools on Windows). Then, on macOS or Linux, from the activated environment:

```sh
BME307_BUILD_NATIVE=1 python -m pip install --no-deps -e .
BME307_BACKEND=cpp python -m pytest -q
python scripts/benchmark.py --threads 8 --batches 1 16 64 320 1024
```

The benchmark times the same input batches on SciPy, one C++ worker, and up to eight C++ workers, and checks numerical agreement. On the tested Mac the 320-trial inverse batch ran in about 0.95 ms with eight C++ workers versus 39.7 ms in SciPy in the first benchmark. See the [optimization and code walkthrough](docs/solver.md) for the equations, implementation choices, and measurement protocol.

## What is in the repo

| Location | What it contains |
| --- | --- |
| `cpp/solver.cpp` | C++17 batched nonnegative least squares and exact modal time stepping |
| `src/alcohol_diffusion/` | Layered finite-volume solver, preparation code, and Ege’s starting estimator |
| `src/resolution/` | Controlled recovery, alternative histories, human benchmarks, calibration, and sensor experiments |
| `scripts/` | Figure generation, study runners, and numerical comparisons |
| `data/` | Published raw and external inputs, prepared field episodes, and provenance |
| `results/` | Versioned plot inputs and study summaries. The prepared lab cohort is in `results/research/data/lab/`. |
| `protocols/` and `tests/` | Experiment settings, frozen decisions, and tests |

The checked-in result tables let a reader recreate the figures without rerunning every simulation or optimization. [Figure-to-experiment guide](docs/reproduction.md)

## Rerun the analyses

The full **public Fairbairn S4 CSV** is in GitHub LFS at `data/raw/tac_bac_merged.csv`. The quick-start clone skips downloading it. To rebuild the episodes or rerun the study, install [Git LFS](https://git-lfs.com/) and run the following from the repo root.

```sh
git lfs install --local
git lfs pull --include="data/raw/tac_bac_merged.csv"
python scripts/research.py output/recomputed/base
python scripts/pitch_followup.py output/recomputed/pitch --base output/recomputed/base
```

Use new output paths for repeat runs. The base runner rebuilds the prepared lab and field cohorts from the raw file after verifying its SHA-256 digest. The [data guide](data/README.md) gives the publisher download and checksum if LFS is unavailable. The study reruns use more time and disk space than rendering the figures. The [reproduction guide](docs/reproduction.md) covers the targeted commands for the remaining analyses and how to compare regenerated outputs with the archived inputs.

## How to interpret the results

In generated experiments the blood curve is known. In human experiments the references are **measured breath tests at discrete times**, and estimates between them remain inferred. In the calibration experiments we reverse the comparison: measured breath drives a forward wrist prediction, and later wrist samples score it. These are different checks on the model. [Research methods](docs/research-methods.md) · [Starting model](docs/starting-model.md)
