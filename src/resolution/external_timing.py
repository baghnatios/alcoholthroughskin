"""External peak-time endpoints and independent sensor-only timing diagnostics."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd


def check(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected data file {path}")


def human(root, out):
    path = root / "data/external/brobbin/peak_times.csv"
    check(path, "5b57cd3fa5dfac7e06ce4a3b6f5f72b401a4971fa620b5f16e119d2f830764c1")
    df = pd.read_csv(path, na_values="-")
    if df.participant.tolist() != list(range(1, 33)):
        raise ValueError("Unexpected participants")
    old = (
        json.loads((root / "results/empirical/baseline_fit.json").read_text())["lag_s"]
        / 60
    )
    newer = float(
        json.loads((root / "results/pitch_followup/human/selection.json").read_text())[
            "selected"
        ]["shift"].split("_")[1]
    )
    df["skyn_minus_breath"] = df.skyn_min - df.breath_min
    df["bare_minus_breath"] = df.bare_min - df.breath_min
    df.to_csv(out / "paired_endpoints.csv", index=False)
    summary = []
    usable = df.dropna(subset=["skyn_min"])
    for name, lag in [("uncorrected", 0.0), ("archived", old), ("followup", newer)]:
        error = usable.skyn_minus_breath - lag
        paired = (abs(error) - abs(usable.skyn_minus_breath)).to_numpy()
        boot = (
            np.random.default_rng(2701)
            .choice(paired, (10000, len(paired)))
            .mean(axis=1)
        )
        summary.append(
            dict(
                method=name,
                lag_min=lag,
                n=len(paired),
                mae=abs(error).mean(),
                within20=(abs(error) <= 20).sum(),
                mean_signed_error=error.mean(),
                delta_vs_uncorrected=paired.mean(),
                lower=np.quantile(boot, 0.025),
                upper=np.quantile(boot, 0.975),
            )
        )
    pd.DataFrame(summary).to_csv(out / "peak_correction.csv", index=False)


def headspace(root, out):
    path = root / "data/raw/headspace/supplement.zip"
    check(path, "e2a6d1b2ca7e3a2f6d0862279a3478613824a4f577f7222e4463ef6fa41af781")
    with (
        zipfile.ZipFile(path) as z,
        zipfile.ZipFile(io.BytesIO(z.read("Data_S1.zip"))) as inner,
    ):
        df = pd.read_csv(
            inner.open("Data_S1/Data_S1_EtOH2_paired_1min_processed_1uL.csv")
        )
    # Use only the released pre-alignment series; the shifted copy is the same run.
    df = df[df.alignment == "before_lag"].sort_values("time_min")
    if not np.array_equal(df.time_min, np.arange(121)):
        raise ValueError("Unexpected minute grid")
    x = df.MQ3_sig_tm.to_numpy()
    y = df.Skyn_rel_tm.to_numpy()
    if not np.isfinite([x, y]).all():
        raise ValueError("Incomplete paired data")
    x = x - np.median(x[10:15])
    y = y - np.median(y[10:15])
    rows = []
    t = np.arange(15, 46)

    def record(method, delay):
        rows.append(dict(diagnostic=method, skyn_minus_proxy_min=delay))

    record("peak", t[np.argmax(y[t])] - t[np.argmax(x[t])])
    for f in [0.1, 0.25, 0.5, 0.75]:
        tx = t[x[t] >= f * max(x[t])][0]
        ty = t[y[t] >= f * max(y[t])][0]
        record(f"onset_fraction_{f}", ty - tx)
    corrs = []
    for d in range(-8, 9):
        for label, a, b in [
            ("levels", x[t], y[t + d]),
            ("changes", np.diff(x[t]), np.diff(y[t + d])),
        ]:
            corrs.append(dict(kind=label, delay=d, r=np.corrcoef(a, b)[0, 1]))
    scores = pd.DataFrame(corrs)
    for label, g in scores.groupby("kind"):
        record(label + "_max_correlation", g.loc[g.r.idxmax(), "delay"])
    scores.to_csv(out / "lag_search.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "headspace_endpoints.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    human(root, args.out)
    headspace(root, args.out)
