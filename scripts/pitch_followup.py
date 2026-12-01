"""Rebuild the recorded-pitch experiments from one verified base-study run."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(base, out):
    base, out = base.resolve(), out.resolve()
    manifest = json.loads((base / "complete.json").read_text())
    receipt = json.loads((base / "verified_manifest.json").read_text())
    if digest(base / "complete.json") != receipt["core_manifest_sha256"]:
        raise ValueError("Base manifest checksum mismatch")
    for key, h in manifest["outputs"].items():
        if key.startswith("ambiguity/") and digest(base / key) != h:
            raise ValueError(key)
    data = base / "data"
    if (
        json.loads((data / "lab/audit.json").read_text())["sha256"]
        != manifest["source_sha256"]
    ):
        raise ValueError("Unexpected human cohort")
    out.mkdir(parents=True, exist_ok=False)
    inputs = {
        str(f.relative_to(base)): digest(f)
        for f in sorted(data.rglob("*"))
        if f.is_file()
    }
    stages = [
        ("frequency", "frequency", []),
        (
            "labels",
            "label_check",
            ["--predictions", str(base / "confirmation/episodes.csv.gz")],
        ),
        ("controlled", "controlled", []),
        ("guarded", "controlled", ["--guarded"]),
        ("human", "human_chamber", ["--data", str(data)]),
        ("anchor", "anchor", ["--data", str(data), "--human", str(out / "human")]),
        ("forward", "forward_band", ["--data", str(data)]),
        ("visits", "visit_control", ["--data", str(data)]),
        ("timing", "timing_control", ["--predictions", str(out / "human/heldout.csv")]),
        ("peak_bounds", "peak_bounds", ["--inputs", str(base / "ambiguity")]),
        ("same_attachment", "self_calibration", []),
        ("reattached", "self_calibration", ["--reattached"]),
    ]
    for name, module, args in stages:
        print(name, flush=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "resolution." + module,
                *args,
                "--out",
                str(out / name),
            ],
            cwd=ROOT,
            check=True,
        )
    with (out / "tests.txt").open("w") as log:
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q"], cwd=ROOT, stdout=log, check=True
        )
    files = [
        *sorted((ROOT / "src/resolution").glob("*.py")),
        ROOT / "protocols/pitch_followup.json",
        Path(__file__).resolve(),
        ROOT / "tests/test_pitch_followup.py",
    ]
    (out / "manifest.json").write_text(
        json.dumps(
            dict(
                inputs=inputs,
                base_manifest=receipt["core_manifest_sha256"],
                sources={str(f.relative_to(ROOT)): digest(f) for f in files},
                outputs={
                    str(f.relative_to(out)): digest(f)
                    for name, _, _ in stages
                    for f in sorted((out / name).glob("*"))
                },
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--base", type=Path, default=ROOT / "results/research")
    a = p.parse_args()
    run(a.base, a.out)
