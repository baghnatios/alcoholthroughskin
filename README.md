# Alcohol Through Skin

**BME 307 · Computer Project 2**  
Brandon Aghnatios, Ege Ozemek, and Nathan Tweneboa-Kodua

## 1. Clone the repository

Run in the folder where you want the clone. Run all subsequent commands from inside that clone, where this README and `scripts/` are located.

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
cd alcoholthroughskin
```

## 2. Install

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if needed. **Run every line in the block for your terminal.** The block creates the Python 3.12 environment, installs the pinned dependencies, and installs the project with the SciPy solver.

**macOS or Linux**

```sh
uv venv --managed-python --python 3.12 .venv
uv pip install --python .venv --only-binary :all: -r requirements-lock.txt
BME307_BUILD_NATIVE=0 uv pip install --python .venv --no-deps -e .
```

**Windows PowerShell**

```powershell
uv venv --managed-python --python 3.12 .venv
uv pip install --python .venv --only-binary :all: -r requirements-lock.txt
$env:BME307_BUILD_NATIVE = "0"
uv pip install --python .venv --no-deps -e .
Remove-Item Env:BME307_BUILD_NATIVE
```

## 3. Check the installation

```sh
uv run --no-project --python .venv python -m pytest -q
```

Expected with SciPy: 67 passed, 4 native-only tests skipped.

## 4. Run SciPy and generate the 7 report figures

```sh
uv run --no-project --python .venv python scripts/reproduce.py report --out output/report-run
```

When the command finishes and the terminal prompt returns, open the `alcoholthroughskin` folder you entered in Step 1 in Finder, File Explorer, or the VS Code Explorer. Open the `output` folder next to `README.md` and `scripts/`. Inside `output`, open `report-run`, then `figures`, then **Figure book.pdf**.

## 5. Run the full study with SciPy and generate all 26 figures

```sh
uv run --no-project --python .venv python scripts/reproduce.py full --out output/full-run
```

When the command finishes, open the `output` folder next to `README.md` in `alcoholthroughskin`. Inside `output`, open `full-run`, then `figures`, then **Figure book.pdf**. The first full run downloads and verifies the 709 MB public dataset. Use a new `--out` path when repeating either run.

## 6. Run the optimized C++ version (optional)

Requires a C++17 compiler. Build the extension using your platform's command.

**macOS**

```sh
sdk="${SDKROOT:-$(xcode-select -p)/SDKs/MacOSX.sdk}"
if [ ! -d "$sdk" ]; then sdk="$(xcrun --sdk macosx --show-sdk-path)"; fi
SDKROOT="$sdk" MACOSX_DEPLOYMENT_TARGET=11.0 BME307_BUILD_NATIVE=1 uv pip install --python .venv --no-deps --reinstall-package alcohol-diffusion -e .
```

**Linux**

```sh
BME307_BUILD_NATIVE=1 uv pip install --python .venv --no-deps --reinstall-package alcohol-diffusion -e .
```

Run the optimized solver and compare it with SciPy.

```sh
BME307_BACKEND=cpp uv run --no-project --python .venv python scripts/reproduce.py report --out output/report-cpp
uv run --no-project --python .venv python scripts/benchmark.py --threads 8 --batches 1 16 64 320 1024
```

When the commands finish, open the `output` folder next to `README.md` in `alcoholthroughskin`. Inside `output`, open `report-cpp`, then `figures`, then **Figure book.pdf**. For the full C++ run, replace `report --out output/report-cpp` with `full --out output/full-cpp` and open `full-cpp` instead.

[Experiment and figure sources](docs/reproduction.md) · [Solver details](docs/solver.md)
