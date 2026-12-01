"""Reevaluate frozen peak decisions using the explicit inter-peak valley criterion."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .confirmation import sample
from .controlled import separated_peaks


def run(predictions, out, protocol):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(Path(protocol).read_text())
    revised, _ = sample(cfg, "confirmation", peak_detector=separated_peaks)
    base = pd.read_csv(predictions)
    d = base.merge(
        revised,
        on=["wearer", "episode", "shape", "spacing"],
        suffixes=("_old", "_new"),
        validate="many_to_one",
    )
    if len(d) != len(base) or len(revised) * 4 != len(base):
        raise ValueError("Frozen challenge mismatch")
    changed = d.two_old != d.two_new
    d["success_new"] = (
        d.two_new
        & d.found_two
        & (np.maximum(abs(d.pred_t1 - d.t1_new), abs(d.pred_t2 - d.t2_new)) <= 20)
    )
    rows = []
    for name, g in d.groupby("design"):
        rows.append(
            dict(
                design=name,
                cases=len(g),
                labels_changed=changed[g.index].sum(),
                original=g[g.two_old].success.mean(),
                rescored=g[g.two_new].success_new.mean(),
            )
        )
    pd.DataFrame(rows).to_csv(out / "metrics.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument("--config", default="protocols/confirmation.json")
    a = p.parse_args()
    with threadpool_limits(1):
        run(a.predictions, a.out, a.config)
