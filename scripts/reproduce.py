"""Run the solvers and render the report figures or the complete figure book."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from run_resolution import SOURCE_HASH, sha

ROOT = Path(__file__).resolve().parents[1]
S4 = Path("data/raw/tac_bac_merged.csv")
NUMERIC_THREADS = {
    "OPENBLAS_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}


def command(*args):
    print("+", sys.executable, *args, flush=True)
    subprocess.run(
        [sys.executable, *map(str, args)], cwd=ROOT,
        env=os.environ | NUMERIC_THREADS, check=True,
    )


def transport(out):
    for task, folder in [
        ("forward", "forward"), ("verify", "verification"), ("sensitivity", "sensitivity"),
    ]:
        command("-m", "alcohol_diffusion.cli", task, "--out", out / folder)


def unequal_peaks(out, guarded):
    for seed, destination in [
        (3071130, out / "unequal_peaks"),
        (3071201, out / "unequal_peaks/confirmation"),
    ]:
        command("-m", "resolution.unequal_peaks", "--calibration", guarded / "calibration.csv",
                "--seed", seed, "--out", destination)


def render(out, *, report_only):
    args = ["--report-only"] if report_only else []
    command("scripts/course_figures.py", "--results", out, "--out", out / "figures", *args)


def report(out):
    transport(out)
    guarded = out / "pitch_followup/guarded"
    command("-m", "resolution.controlled", "--guarded", "--out", guarded)
    unequal_peaks(out, guarded)
    command("-m", "resolution.ambiguity", "--out", out / "research/ambiguity")
    render(out, report_only=True)


def link_or_copy(source, destination):
    """Stage inputs without requiring symbolic-link permissions on Windows."""
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)
    return destination


def postprocess(out):
    """Run the additional analyses that supply inputs to the complete figure book."""
    from resolution.phase_study import (
        baseline_recovery, calibration_choice, external_skyn, frozen_replication,
        sensitivity, slow_rise,
    )
    from resolution.phase_study.__main__ import run as run_phase_study
    from threadpoolctl import threadpool_limits

    print("Running phase, calibration, and external validation analyses", flush=True)
    with TemporaryDirectory(dir=out) as directory, threadpool_limits(1):
        stage = Path(directory)
        fixed_inputs = ["data", "src/resolution/phase_study", "protocols"]
        generated_inputs = ["research/data/lab", "pitch_followup/human"]
        for name in fixed_inputs:
            shutil.copytree(ROOT / name, stage / name, copy_function=link_or_copy,
                            ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.pyd"))
        for name in generated_inputs:
            shutil.copytree(out / name, stage / "results" / name, copy_function=link_or_copy)
        link_or_copy(ROOT / "requirements-lock.txt", stage / "requirements-lock.txt")

        results = stage / "results"
        run_phase_study(stage, results / "phase_study")
        sensitivity.run(stage, results / "phase_precision", replicates=192)
        baseline_recovery.run(stage)
        calibration_choice.run(stage)
        external_skyn.run(stage)
        frozen_replication.run(stage)
        slow_rise.run(stage)
        for name in ("phase_study", "phase_precision", "baseline_recovery",
                     "calibration_choice", "external_skyn", "frozen_90"):
            (results / name).rename(out / name)


def ensure_raw_data():
    """Use an existing verified CSV or retrieve the published data."""
    from alcohol_diffusion.data import download

    raw = ROOT / S4
    if raw.is_file():
        if raw.stat().st_size >= 1024 or not raw.read_bytes().startswith(
            b"version https://git-lfs.github.com/spec/v1"
        ):
            if sha(raw) != SOURCE_HASH:
                raise ValueError(f"Checksum mismatch for {raw}. Move it aside and retry.")
            return

    print("Downloading the 709 MB public Fairbairn CSV from OSF", flush=True)
    raw.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=raw.parent) as directory:
        downloaded = Path(directory) / raw.name
        download(downloaded)
        if sha(downloaded) != SOURCE_HASH:
            raise ValueError("The downloaded Fairbairn CSV failed its checksum check.")
        downloaded.replace(raw)


def full(out):
    command("scripts/research.py", out / "research")
    command("scripts/pitch_followup.py", out / "pitch_followup", "--base", out / "research")
    finish_full(out)


def finish_full(out):
    transport(out)
    unequal_peaks(out, out / "pitch_followup/guarded")
    postprocess(out)
    render(out, report_only=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", choices=("report", "full"))
    parser.add_argument("--out", type=Path, required=True, help="A new output directory")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        parser.error(f"Output directory already exists: {out}. Choose a new --out path.")
    if args.scope == "full":
        ensure_raw_data()
    out.mkdir(parents=True, exist_ok=False)
    (report if args.scope == "report" else full)(out)


if __name__ == "__main__":
    main()
