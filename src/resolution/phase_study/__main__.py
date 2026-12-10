"""Run the visit-phase experiments on the project's saved data."""

import argparse
import hashlib
import json
import platform
from pathlib import Path

from threadpoolctl import threadpool_limits

from alcohol_diffusion.data import load_episodes

from . import constraints, endpoints, mechanisms


def run(root, out):
    lab = root / "results/research/data/lab"
    episodes, audit = load_episodes(lab)
    if (
        audit["sha256"]
        != "c4774d764e07f81b0f6f058d0bd924868f62bd4c2ce7e0affed8cdac73c5dd9f"
    ):
        raise ValueError("Unexpected lab cohort")
    roles = {}
    for e in episodes:
        if roles.setdefault(e["pid"].split("-")[0], e["split"]) != e["split"]:
            raise ValueError("Participant spans folds")
    out.mkdir(parents=True, exist_ok=False)
    endpoints.analyze(episodes, out)
    endpoints.frozen_reconstruction(episodes, root, out)
    mechanisms.analyze(episodes, out)
    mechanisms.context_check(episodes, out)
    mechanisms.challenge_initial_state(episodes, out)
    mechanisms.recovery_control(out)
    constraints.run(root, episodes, out)

    def sha(f):
        with f.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    files = [
        *lab.glob("*"),
        root / "results/pitch_followup/human/heldout.csv",
        root / "data/raw/headspace/supplement.zip",
        root / "data/external/brobbin/peak_times.csv",
        *(root / "src/resolution/phase_study").glob("*.py"),
        root / "requirements-lock.txt",
    ]
    record = dict(
        python=platform.python_version(),
        inputs_and_source={
            str(f.relative_to(root)): sha(f) for f in files if f.is_file()
        },
        outputs={f.name: sha(f) for f in sorted(out.iterdir()) if f.is_file()},
    )
    (out / "manifest.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    with threadpool_limits(1):
        run(Path(__file__).resolve().parents[3], parser.parse_args().out)
