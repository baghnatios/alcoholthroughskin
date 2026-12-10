# Data provenance

| Input | Local location | Source |
| --- | --- | --- |
| Fairbairn paired wrist and breath data, raw S4 | `raw/tac_bac_merged.csv` (Git LFS) | [OSF project and published data](https://osf.io/bdthf/?view_only=3554401322674c3ab33cecff2b7c27c9) · [Article](https://doi.org/10.1016/j.drugalcdep.2024.112519) |
| Prepared Fairbairn episodes | `field/` and `../results/research/data/lab/` | Built from S4 by `alcohol_diffusion.cli prepare-field` and `prepare`, keeping the original person splits |
| Brobbin peak-time records | `external/brobbin/peak_times.csv` | Transcribed from Table 2 of [Brobbin et al.](https://doi.org/10.1093/alcalc/agad068), checked against the published article |
| BACtrack monitored traces | `external/skyn_validation/` | [Published manufacturer charts](https://skyn.bactrack.com/pages/validation-data), with digitization in `resolution.phase_study.external_skyn` |
| Wang external traces | `external/wang2021/figure2.png` | Published Figure 2 in [Wang et al.](https://doi.org/10.1016/j.alcohol.2021.01.007), with digitization in `resolution.phase_study.frozen_replication` |
| EtOH2 bench trace | `raw/headspace/supplement.zip` | [Mirzakhaninafchi et al.](https://doi.org/10.3390/s26216949), published supplement, read by `resolution.external_timing` and the phase study |

See `source_manifest.json` for original Fairbairn filenames and source URLs and `external/README.md` for details on the timing inputs. Data retain their source attribution.

## Raw S4 download

The full reproduction command downloads the published CSV when it is missing or when the checkout only has the Git LFS pointer. If the publisher is unreachable, a Git checkout can also fetch the file with [Git LFS](https://git-lfs.com/). Run these commands from the repository root:

```sh
git lfs install --local
git lfs pull --include="data/raw/tac_bac_merged.csv"
```

For a manual download, use the [original S4 download](https://osf.io/download/ev2f7/?view_only=3554401322674c3ab33cecff2b7c27c9) and save it as `data/raw/tac_bac_merged.csv`, replacing the small Git LFS pointer. The original file is 709,373,216 bytes and its SHA-256 digest is:

```text
c4774d764e07f81b0f6f058d0bd924868f62bd4c2ce7e0affed8cdac73c5dd9f
```

On macOS, verify with `shasum -a 256 data/raw/tac_bac_merged.csv`. On Linux use `sha256sum`, and on PowerShell use `Get-FileHash -Algorithm SHA256 data/raw/tac_bac_merged.csv`. The full runner verifies this digest before reading the raw file.
