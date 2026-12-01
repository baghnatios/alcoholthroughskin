"""Rebuild every resolution experiment with the current interpreter and versioned inputs."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_HASH = "c4774d764e07f81b0f6f058d0bd924868f62bd4c2ce7e0affed8cdac73c5dd9f"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main(out):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ | {
        key: "1"
        for key in [
            "OPENBLAS_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
        ]
    }

    def execute(args, log):
        with (out / f"{log}.log").open("w") as stream:
            subprocess.run(
                [sys.executable, *args],
                cwd=ROOT,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )

    raw = ROOT / "data/raw/tac_bac_merged.csv"
    cli = ["-m", "alcohol_diffusion.cli"]
    if not raw.is_file():
        execute(cli + ["download", "--destination", str(raw)], "download")
    if sha(raw) != SOURCE_HASH:
        raise ValueError("Source dataset checksum mismatch")
    # Rebuild both episode collections from the verified source so stale caches
    # cannot silently change human results. Keep these under this run directory.
    lab, field = out / "data/lab", out / "data/field"
    execute(
        cli + ["prepare", "--raw", str(raw), "--out", str(lab), "--context-hours", "2"],
        "prepare_lab",
    )
    execute(
        cli + ["prepare-field", "--raw", str(raw), "--out", str(field)], "prepare_field"
    )
    stages = {
        name: []
        for name in [
            "verification",
            "study",
            "stress",
            "confirmation",
            "ambiguity",
            "policies",
            "noise_laws",
        ]
    }
    stages["human"] = ["--data", str(lab)]
    for name in ["transfer", "reference_cadence"]:
        stages[name] = ["--lab", str(lab), "--field", str(field)]
    durations = {}
    for stage, args in stages.items():
        print(stage, flush=True)
        start = time.monotonic()
        execute(["-m", "resolution." + stage, "--out", str(out / stage), *args], stage)
        durations[stage] = round(time.monotonic() - start, 2)
    execute(["-m", "pytest", "-q"], "tests")
    files = [
        *sorted((ROOT / "src").rglob("*.py")),
        *sorted((ROOT / "protocols").glob("*.json")),
        *sorted((ROOT / "tests").glob("*.py")),
        Path(__file__),
        ROOT / "requirements-lock.txt",
        ROOT / "pyproject.toml",
    ]
    manifest = dict(
        source_sha256=SOURCE_HASH,
        python=platform.python_version(),
        elapsed_seconds=durations,
        files={str(f.relative_to(ROOT)): sha(f) for f in files},
        outputs={
            str(f.relative_to(out)): sha(f)
            for name in stages
            for f in sorted((out / name).rglob("*"))
            if f.is_file()
        },
    )
    (out / "complete.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", help="New directory for this complete run")
    main(p.parse_args().destination)
