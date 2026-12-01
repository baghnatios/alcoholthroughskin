"""Run and verify the complete study from a fresh destination."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from run_resolution import ROOT, sha
from run_resolution import main as run_core


def seal(out):
    expected = {
        "identifiability": "equivalent_layers.csv",
        "baseline": "challenge.csv.gz",
        "learned_schedule": "comparisons.csv",
        "uncertain_bounds": "bounds.csv",
        "audit": "verified.json",
        "field_model": "metrics.csv",
    }
    core = json.loads((out / "complete.json").read_text())
    for key, value in core["outputs"].items():
        if sha(out / key) != value:
            raise ValueError(f"Core artifact changed: {key}")
    for stage, key in expected.items():
        if not (out / stage / key).is_file():
            raise FileNotFoundError(out / stage / key)
    files = [f for stage in expected for f in (out / stage).glob("*") if f.is_file()]
    receipt = {
        "core_manifest_sha256": sha(out / "complete.json"),
        "additional_outputs": {str(f.relative_to(out)): sha(f) for f in sorted(files)},
        "sources": {
            str(p.relative_to(ROOT)): sha(p)
            for p in sorted((ROOT / "src/resolution").glob("*.py"))
        },
        "runner_sha256": sha(Path(__file__)),
    }
    (out / "verified_manifest.json").write_text(json.dumps(receipt, indent=2))


def main(out):
    run_core(out)
    for module in [
        "baseline",
        "identifiability",
        "learned_schedule",
        "uncertain_bounds",
        "field_model",
    ]:
        args = ["--out", str(out / module)]
        if module == "field_model":
            args += [
                "--data",
                str(out / "data/field"),
                "--predictions",
                str(out / "transfer/field_predictions.csv.gz"),
            ]
        if module == "uncertain_bounds":
            args += ["--observations", str(out / "ambiguity")]
        subprocess.run(
            [sys.executable, "-m", "resolution." + module, *args], cwd=ROOT, check=True
        )
    subprocess.run(
        [sys.executable, "-m", "resolution.audit", str(out)], cwd=ROOT, check=True
    )
    seal(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination")
    main(Path(p.parse_args().destination).resolve())
