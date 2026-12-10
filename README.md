# Alcohol Through Skin

**BME 307 · Computer Project 2**

Brandon Aghnatios, Ege Ozemek, and Nathan Tweneboa-Kodua

A wrist alcohol sensor samples ethanol after it crosses skin. We model that transport, then test how much of the earlier blood-alcohol curve can be recovered from wrist measurements. The experiments cover overlapping peaks, ambiguous blood histories, held-out human records, early calibration, extra measurements, and simulated sensor design.

## Setup once

Use an internet connection for the first setup. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if `uv --version` does not work. Reopen the terminal after installing it. uv installs Python 3.12 for this project, so an existing Python or a working `python3.12` command is optional.

Get the project with Git, or download and extract the [repository ZIP](https://github.com/baghnatios/alcoholthroughskin/archive/refs/heads/main.zip) if you do not have Git. Open the folder containing this README in VS Code and open its terminal. If cloning, use the block for your terminal:

**macOS or Linux**

```sh
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/baghnatios/alcoholthroughskin.git
cd alcoholthroughskin
```

**Windows PowerShell**

```powershell
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone https://github.com/baghnatios/alcoholthroughskin.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
Set-Location alcoholthroughskin
```

Run the first two setup commands on either platform. The pinned dependencies are installed as prebuilt wheels inside `.venv`.

```sh
uv venv --managed-python --python 3.12 .venv
uv pip install --python .venv --only-binary :all: -r requirements-lock.txt
```

Install the project using the block for your terminal. This explicitly selects the compiler-free installation.

**macOS or Linux**

```sh
BME307_BUILD_NATIVE=0 uv pip install --python .venv --no-deps -e .
```

**Windows PowerShell**

```powershell
$env:BME307_BUILD_NATIVE = "0"
uv pip install --python .venv --no-deps -e .
Remove-Item Env:BME307_BUILD_NATIVE
```

Check the installation. This command and the reproduction commands below work in macOS and Linux shells and Windows PowerShell. They use the project environment without activating it. Four tests skip in the compiler-free setup because they exercise the optional C++ extension.

```sh
uv run --no-project --python .venv python -m pytest -q
```

## Run the solver and generate the seven report figures

```sh
uv run --no-project --python .venv python scripts/reproduce.py report --out output/report-run
```

**Find the report PDF in the same repository folder where you ran the command.** In the VS Code Explorer, expand **output → report-run → figures**, then open **Figure book.pdf**. This is the folder containing this README and `scripts/`, even if you cloned it inside another folder with a similar name.

You can also open the PDF directly from the same terminal:

| Terminal | Open the report PDF |
| --- | --- |
| macOS | `open "output/report-run/figures/Figure book.pdf"` |
| Linux | `xdg-open "output/report-run/figures/Figure book.pdf"` |
| Windows PowerShell | `Invoke-Item "output/report-run/figures/Figure book.pdf"` |

Its seven pages follow report figure order. The folder also contains PNG, SVG, and PDF files for each figure. The run solves transport over time and depth, checks mesh and time-step convergence, sweeps the physical parameters, runs the guarded inverse-versus-shift experiment, repeats the unequal-peak experiment with both report seeds, and solves the alternative-history bounds. The figure renderer uses those new results and solves the example reconstruction itself. Figure 1 is the model schematic. This run needs only the inputs in the normal Git checkout.

| Figure | File stem |
| --- | --- |
| 1. Model geometry | `01b_transport_model` |
| 2. Ethanol over time and depth | `02_depth_time` |
| 3. Mesh and time-step convergence | `10_solver_convergence` |
| 4. Example reconstruction | `16_matched_reconstruction` |
| 5. Inverse versus time shift | `04_inverse_vs_shift` |
| 6. Unequal peaks | `05_unequal_peaks` |
| 7. Competing blood histories | `13_ambiguity` |

## Run the full analysis and generate all 26 figures

The full run uses the public Fairbairn input CSV. It reuses an existing valid copy, or downloads the 709 MB file from its publisher and checks its SHA-256 before using it. Git LFS is optional. The study then rebuilds the lab and field datasets, runs the base study and follow-up analyses, and renders the figure book from the new outputs.

```sh
uv run --no-project --python .venv python scripts/reproduce.py full --out output/full-run
```

If OSF is blocked on your network, use the [data guide](data/README.md) to fetch the CSV with Git LFS or place a separately downloaded copy in `data/raw/`. Once the packages and inputs are present, the runs can execute offline.

**Find the full PDF in the VS Code Explorer under output → full-run → figures → Figure book.pdf.** For the terminal commands above, replace `report-run` with `full-run`. If you supplied a different `--out` path, open `figures/Figure book.pdf` inside that directory.

The numerical outputs and logs are in sibling folders under `output/full-run/`. Use a new `--out` directory name each time so earlier results are preserved.

For a quick render of the complete figure book using the archived study outputs, run `uv run --no-project --python .venv python scripts/course_figures.py`. This runs the illustrative solver examples and reads the archived tables for the larger experiments. Its output is `output/figures/`.

## Compare the C++ and SciPy solver implementations

This benchmark requires a C++17 compiler. The two reproduction commands above work with the standard SciPy installation.

**macOS**

Use the Command Line Tools SDK when present. If you have full Xcode, the fallback uses the SDK selected by `xcrun`. If a preview SDK and linker are incompatible, set `SDKROOT` to an installed stable SDK before running this block.

```sh
sdk="${SDKROOT:-$(xcode-select -p)/SDKs/MacOSX.sdk}"
if [ ! -d "$sdk" ]; then sdk="$(xcrun --sdk macosx --show-sdk-path)"; fi
SDKROOT="$sdk" MACOSX_DEPLOYMENT_TARGET=11.0 BME307_BUILD_NATIVE=1 uv pip install --python .venv --no-deps --reinstall-package alcohol-diffusion -e .
```

**Linux**

```sh
BME307_BUILD_NATIVE=1 uv pip install --python .venv --no-deps --reinstall-package alcohol-diffusion -e .
```

After building:

```sh
BME307_BACKEND=cpp uv run --no-project --python .venv python -m pytest -q
uv run --no-project --python .venv python scripts/benchmark.py --threads 8 --batches 1 16 64 320 1024
```

The benchmark compares SciPy, one C++ worker, and up to eight C++ workers on the same inputs and checks numerical agreement. To require C++ during figure generation, prefix either reproduction command with `BME307_BACKEND=cpp`. See the [solver walkthrough](docs/solver.md) for the model and benchmark protocol.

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

See the [figure-to-experiment guide](docs/reproduction.md) for individual experiments and their inputs.

## How to interpret the results

In generated experiments the blood curve is known. In human experiments the references are **measured breath tests at discrete times**, and estimates between them remain inferred. In the calibration experiments we reverse the comparison: measured breath drives a forward wrist prediction, and later wrist samples score it. These are different checks on the model. [Research methods](docs/research-methods.md) · [Starting model](docs/starting-model.md)
