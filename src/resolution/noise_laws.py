"""Matched sensitivity to how electronics noise scales with active patch area."""

import argparse
import json
from pathlib import Path

from .study import run


def evaluate(config, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    protocol = json.loads(Path(config).read_text())
    for name, exponent in [
        ("constant", 0.0),
        ("square_root", 0.5),
        ("proportional", 1.0),
    ]:
        # Identical seeds across laws deliberately pair source, anatomy and noise draws.
        cfg = dict(protocol, seed=6418702, area_noise_exponent=exponent)
        path = out / f"{name}.json"
        path.write_text(json.dumps(cfg, indent=2))
        run(path, out / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="protocols/resolution.json")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    evaluate(args.config, args.out)
