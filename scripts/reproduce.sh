#!/usr/bin/env bash
# Run from the package root after installing requirements-lock.txt and the package.
# Downloads the published 709 MB source; full nested evaluation can take tens of minutes.
set -euo pipefail
export MPLCONFIGDIR="${MPLCONFIGDIR:-work/mpl}"
export LOKY_MAX_CPU_COUNT=2
if [ ! -f data/raw/tac_bac_merged.csv ]; then
    alcohol-diffusion download --destination data/raw/tac_bac_merged.csv
fi
python - <<'PY'
from pathlib import Path
import hashlib
p=Path('data/raw/tac_bac_merged.csv')
assert hashlib.file_digest(p.open('rb'),'sha256').hexdigest() == 'c4774d764e07f81b0f6f058d0bd924868f62bd4c2ce7e0affed8cdac73c5dd9f', 'source differs from the recorded dataset'
PY
alcohol-diffusion verify
alcohol-diffusion forward
alcohol-diffusion sensitivity
alcohol-diffusion synthetic
alcohol-diffusion prepare --raw data/raw/tac_bac_merged.csv --out data/processed --context-hours 2
alcohol-diffusion forward-diagnostic --data data/processed --out results/forward_diagnostic_v4
alcohol-diffusion features --data data/processed --out results/v4_features
alcohol-diffusion nested --features results/v4_features/features.pkl --out results/nested_v4
alcohol-diffusion prepare-field --raw data/raw/tac_bac_merged.csv --out data/field
alcohol-diffusion field-challenge --data data/field --lab-features results/v4_features/features.pkl --nested results/nested_v4 --out results/field_v4
alcohol-diffusion personalization --features results/v4_features/features.pkl --data data/processed --nested results/nested_v4 --out results/personal_v4
alcohol-diffusion uncertainty --features results/v4_features/features.pkl --nested results/nested_v4 --out results/uncertainty_v4
alcohol-diffusion assemble --lab-features results/v4_features/features.pkl --field-data data/field --field-results results/field_v4 --out results/combined_v5_features
alcohol-diffusion combined --features results/combined_v5_features/combined_features.pkl --out results/nested_v5
alcohol-diffusion boosted --features results/combined_v5_features/combined_features.pkl --previous results/nested_v5 --out results/nested_v6
alcohol-diffusion result-figures --results results/nested_v5
alcohol-diffusion result-figures --results results/nested_v6
python -m pytest -q
