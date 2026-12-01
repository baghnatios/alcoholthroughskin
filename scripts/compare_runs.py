"""Compare scientific outputs across two sealed runs, ignoring compression timestamps."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def inventory(root):
    if (root / "manifest.json").is_file():
        return set(json.loads((root / "manifest.json").read_text())["outputs"])
    core = json.loads((root / "complete.json").read_text())
    additional = json.loads((root / "verified_manifest.json").read_text())
    return set(core["outputs"]) | set(additional["additional_outputs"])


def compare_json(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            # Source hashes identify the exact code snapshot of each run.
            if key != "source_sha256":
                compare_json(a[key], b[key])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for left, right in zip(a, b, strict=True):
            compare_json(left, right)
    elif isinstance(a, (float, int)):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-11)
    else:
        assert a == b


def compare(left, right):
    paths = inventory(left)
    assert paths == inventory(right), "Different output inventories"
    for rel in sorted(paths):
        a, b = left / rel, right / rel
        try:
            if rel.endswith((".csv", ".csv.gz")):
                pd.testing.assert_frame_equal(
                    pd.read_csv(a), pd.read_csv(b), rtol=1e-9, atol=1e-11
                )
            elif rel.endswith(".npz"):
                with np.load(a) as za, np.load(b) as zb:
                    assert set(za.files) == set(zb.files)
                    for key in za.files:
                        np.testing.assert_allclose(
                            za[key], zb[key], rtol=1e-9, atol=1e-11
                        )
            elif rel.endswith(".json"):
                compare_json(json.loads(a.read_text()), json.loads(b.read_text()))
            else:
                assert a.read_bytes() == b.read_bytes()
        except Exception as exc:
            raise ValueError(f"Replication disagrees on {rel}") from exc
    print(f"{len(paths)} scientific output files matched.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    args = p.parse_args()
    compare(args.left, args.right)
