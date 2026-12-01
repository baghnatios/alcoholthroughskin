# Alcohol diffusion research model

A runnable research package combining a conservative skin-transport solver,
nonnegative source reconstruction, and learned estimators trained on actual
wearable and breathalyzer observations. No assignment report or presentation is included.

The current estimator is in `results/nested_v6/development_estimator.joblib`.
Its evaluation contains 6,135 measured breath references from 95 conservatively
grouped participant IDs. Every outer prediction holds out that person's entire
group across laboratory and field data. This is **adaptive internal development
on one public cohort**, not independent external validation.

| Evaluation subset | References | Estimator MAE (g/dL) | Shift/scale MAE (g/dL) |
|---|---:|---:|---:|
| All observations | 6,135 | 0.00897 | 0.01344 |
| Laboratory | 2,751 | 0.01157 | 0.01636 |
| Positive field references | 885 | 0.01527 | 0.01525 |
| Measured-zero field references | 2,499 | 0.00432 | 0.00976 |
| Measured level above 0.06 g/dL | 559 | 0.02822 | 0.03976 |

MAE above is computed within each participant group and then averaged equally
across groups. The overall 95% participant-bootstrap interval is
[0.00802, 0.00992] g/dL. This interval describes aggregate performance,
not an individual reading's uncertainty; it also does not include uncertainty
from the repeated development choices or a new cohort. Overall 85.7% of held-out readings
are within 0.02 g/dL of the measured reference. Performance at higher levels is
substantially worse than the overall average; only 31 eligible references exceed
0.10 g/dL. See the concentration breakdown before interpreting the headline MAE.

The overall shift-baseline comparison criterion passes: **True**.
The positive-field comparison criterion passes: **False**.
Passing a baseline comparison does not establish a universal accuracy threshold.
The output estimates **breathalyzer-reported blood-equivalent g/dL**, not directly
measured blood alcohol. The method is retrospective and uses future sensor data.

## Run the model

Use Python 3.11+; the recorded environment was Python 3.12 on Apple Silicon.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pip install -e . --no-deps
python -m pytest -q
alcohol-diffusion estimate --input examples/wearable_record.csv --model results/nested_v6/development_estimator.joblib --out work/estimates.csv
```

The example is a public-study sensor excerpt used during development, supplied
only to demonstrate the interface. It is not an independent accuracy test.
The final model uses all development participants; use saved out-of-fold
predictions, not this final training fit, to assess accuracy.

Input columns: `time_s,sensor_output,temperature_C,motion_g[,valid]`.
Use a uniform **60-second** grid and preserve missing samples as NaN rows.
`sensor_output` is the source device's reported TAC in µg/L; it must not be
replaced with blood or gas concentrations from another instrument. Temperature
is °C and motion is the study device's g-valued channel. Apply device artifact
and nonwear checks first; mark valid observations with Boolean/0/1 `valid`.
The estimator additionally requires temperature ≥30°C. Outputs with insufficient
record-edge or clean-sensor context are NaN. Acceptance requires at least
30 minutes of past and 60 minutes of future recording context; features may use
up to two hours on either side and the inverse uses the available whole record.
The CLI does not assert equivalent behavior on a different device or protocol.

For physics-only experiments, no human-data download is necessary:

```bash
alcohol-diffusion verify
alcohol-diffusion forward
alcohol-diffusion sensitivity
alcohol-diffusion synthetic
```

To reproduce the complete real-data evaluation, run `bash scripts/reproduce.sh`
from the package root after installation. It downloads about 709 MB and can take
tens of minutes. It runs laboratory calibration, a frozen lab-to-field challenge,
combined-context nested evaluation, the boosted extension, and the additional
personalization/uncertainty checks. Use a fresh output folder/environment when
changing a protocol; existing protocol files reject incompatible reuse.

Raw and processed human recordings, fold estimators, and large feature caches
are omitted from the portable ZIP; the script regenerates them. Final estimators,
source code, numerical evidence, protocols, evaluation predictions, and metrics
are included. Joblib artifacts should be loaded only from trusted sources.

## Learned estimator and evaluation

Fixed sensor features summarize TAC, temperature, and motion in windows around
an estimate time. Six regularized inversions using different diffusion and
boundary settings provide optional physics features. Feature generation does
not read breath labels, participant identity, dose, or session-relative timing.
No train/validation split is performed by individual sensor row.

Version 4 compares sensor-only, hybrid, ridge, and physics-feature regressors
using five outer participant folds and three inner folds. Its laboratory model
improved over the baseline but failed transfer to field data, particularly
measured sober periods. Version 5 adds genuine field breath references and
selects models using an equal mean of laboratory, positive-field, and zero-field
participant-macro errors. This prevents the frequent zero readings from dominating
selection. Version 6 tests histogram gradient boosting, higher-level training
weights, and 50:50 averages with ExtraTrees using the same grouped protocol.
All imputers, regressors, weighting choices, and blends are fit/selected without
outer test labels. Boosting uses no random-row early stopping.

The hybrid uses mechanistic features, but its final statistical prediction is
**not a hard PDE-constrained trajectory**. The standalone transport and inverse
models remain available for equation-based experiments. The v5 hybrid-versus-
sensor bootstrap interval crosses zero; the available evidence does not show a
clear extra accuracy benefit from adding physics features to that estimator.

`results/nested_v6/protocol.json`, `folds.json`, and `fold_*_inner.json` record
the procedure. `out_of_fold_predictions.csv` contains every scored reference.
`metrics.json` retains all model comparisons and concentration/context strata.
`accuracy_diagnostics.png` shows calibration, and `held_out_examples.png` uses
episodes selected objectively at median, 90th-percentile, and worst error.

Earlier outcomes are preserved. V3 physics inversion failed its human comparison.
V4 laboratory MAE was 0.01114 g/dL versus 0.01622 for shift/scale, but its frozen
field MAE was 0.02562 versus 0.02359. V5 combined MAE was 0.00927 versus 0.01344;
its positive-field comparison remained inconclusive. V4 one-session affine
personalization did not improve later sessions. Separate group-conformal v4
laboratory intervals achieved conservative coverage but had median width about
0.10 g/dL. Those intervals do **not** apply to the v5/v6 estimators.

Repeated development on this cohort can make results optimistic even with nested
splits. A new cohort, device-transfer assessment, and denser high-level references
remain necessary to establish broader accuracy. More solver resolution alone
cannot identify an unknown individual's sensor gain or recover unobserved history.

## Physics and numerical implementation

`src/alcohol_diffusion/transport.py` implements epidermis and stratum corneum
with reference potential `u=c/K`, where `c` is phase-specific mol/m³ and `K` is a
dimensionless partition ratio. Each layer obeys
`K du/dt = d/dx(D K du/dx)` with outward flux `J=-D K du/dx`.
Potential and flux are continuous at the interface; actual concentration can
jump. Face conductances add the two half-cell resistances in series.

The chamber balance is `Vg Kg dug/dt = area*J - Qg Kg ug` at zero ambient ethanol.
An alternative absorbing/finite-resistance flux boundary has its own observation
operator. Optional capillary storage adds perfusion and permits back-diffusion.
The one-cell-per-layer version with capillary and chamber is the published
four-compartment balance. The spatial capillary extension is an effective basal
conductance, not resolved capillary geometry. These balances follow
[Anderson 2024](https://doi.org/10.14814/phy2.70070), while retaining spatial
transport motivated by [Anderson & Hlastala 2006](https://doi.org/10.1152/japplphysiol.00927.2005).

The matrix system is `M qdot = S q + f b`. Each shared edge transfers equal and
opposite moles, enabling a stringent global conservation check. Backward Euler
uses right-end forcing. The modal solver integrates a piecewise-constant input
exactly in time (left-end hold) and is used for efficient convolution. This does
not remove spatial discretization error. Mesh and time refinement are saved
separately. Source and output units remain explicit; gain normalization used
for inverse fitting does not claim that BAC equals TAC.

`config/parameter_provenance.json` provides original units, SI conversions,
sources, fixed/fitted status and equation provenance. Published inputs describe
a generic model. In particular its chamber volume/ventilation are not measured
BACtrack Skyn hardware parameters. The empirically selected chamber or flux
response is an effective model family; selecting it does not identify the actual
manufacturer's sensing geometry. The distinction is motivated by
[Lansdorp 2023](https://doi.org/10.3390/bios13090845).

## Inverse model

The input uses nonnegative piecewise-linear basis functions with 600 s knot
spacing. Each response column is an actual forward model evaluation, including
time integration. Bounded least squares minimizes mean squared sensor residual
plus a declared second-difference penalty. The revised empirical model adds a
ridge penalty on input amplitude to stabilize directions left unconstrained by
curvature smoothing. A nonnegative initial equilibrium-profile amplitude
accounts for unknown ethanol at record start. It does not represent every
possible spatial initial condition.

This implements the calibration/deconvolution concept of
[Dumett et al. 2008](https://doi.org/10.1016/j.amc.2007.07.026) with our own finite
volumes, basis, penalties and evaluation pipeline. The method is retrospective:
future sensor readings can inform earlier estimates. No real-time performance
claim is made. Scenario envelopes are labeled sensitivity ranges, not confidence
or Bayesian credible intervals.

## Data provenance and eligibility

Data: [Fairbairn et al. 2025](https://doi.org/10.1016/j.drugalcdep.2024.112519),
[OSF study repository](https://osf.io/bdthf/?view_only=3554401322674c3ab33cecff2b7c27c9),
Dataset S4. The source contains 5,390,531 rows and 100 exported IDs. Five `-sac`
IDs share numeric prefixes with other IDs; these are grouped conservatively,
resulting in 95 groups. A unique hardware serial is unavailable. The legacy
60/20/20 split labels in the ingestion audit apply to earlier physics diagnostics;
v4–v6 instead use the participant folds saved with each evaluation.

Only real breath surveys with actual breath timestamps and a missing
`interpolated` flag are references; `abma=Yes` is excluded. Generated non-drinking
zero labels and interpolated breath values are never scored as truth. Wearable
input uses original TAC rows, not TAC interpolated onto breath survey rows.
Unix millisecond timestamps are converted explicitly.

Laboratory eligibility: at least eight measured breaths across at least two
hours, no breath gap over 30 minutes, and at least 60% clean sensor coverage.
This yields 137 sessions and 2,751 locally supported references in 84 groups.
Field preparation excludes all laboratory reference spans plus two hours on
each side. Of 6,367 actual field references, 5,927 remain after lab exclusion and
3,384 meet clean-sensor support criteria in 971 records. They include 885 positive
and 2,499 measured-zero references. Cleaning uses the source anomaly flags and
temperature ≥30°C. These results are conditional on usable sensor data; they do
not estimate performance during all wear time or abstention coverage in deployment.

Actual sensor context is read around each record. Missing data remain missing;
no zero prehistory or zero tail is fabricated. Many laboratory records start at
positive alcohol, so inverse models account for an unknown initial state.
`results/research/data/lab/audit.json`, `data/field/audit.json`, and `data/source_manifest.json` record
the source checksum and inclusion/exclusion decisions.

## Verification and code map

Tests cover analytical slab behavior, interface flux, global mass conservation,
nonnegativity, closed-chamber washout, independent Radau integration, published
four-compartment balances, source recovery, initial states, and unit conversion.
They also check generated-label exclusion, possible-alias separation,
label/identity-independent features, grouped splits, train-only imputation,
personalization chronology, conformal rank, and inference rejection/abstention.

Numerical refinement and 480 synthetic stress cases are retained. Synthetic
accuracy validates behavior under the assumed equations and parameter families;
it does not establish accuracy in humans. Forward known-input diagnostics are
explicitly labeled optimistic oracle fits, not prediction validation.

| Module | Purpose |
|---|---|
| `transport.py`, `inverse.py` | Conservative transport and regularized inversion |
| `data.py`, `field_challenge.py` | Provenance, extraction, actual references, transfer challenge |
| `features.py` | Label-blind sensor and mechanistic features |
| `nested_evaluation.py` | V4 nested participant evaluation |
| `cross_context.py`, `boosted_evaluation.py` | V5/V6 mixed-context selection and evaluation |
| `personalization.py`, `uncertainty.py` | Additional calibration and uncertainty experiments |
| `experiments.py`, `diagnostics.py`, `forward_diagnostic.py` | Numerical and inverse diagnostics |
| `inference.py`, `cli.py` | New-record inference and reproducibility commands |
| `result_figures.py` | Plots from held-out predictions only |

The executable notebook `notebooks/model_walkthrough.ipynb` introduces the solver
and loads the saved evaluation. Failed experiments remain available as development
history, with their limitations intact.
