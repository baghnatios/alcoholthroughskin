# Numerical solver and code walkthrough

## From skin transport to the sensor

- [TransportModel](../src/alcohol_diffusion/transport.py) is the finite-volume implementation used for the course depth–time, sensitivity and concentration plots. The state in a material is the partition-adjusted potential `u = C/K`. It matches across ideal interfaces even when the concentrations on the two sides differ. Fick flux between adjacent cells comes from their potential difference divided by the sum of their half-cell resistances. The same interface flow leaves one cell and enters the next, so internal exchanges cancel in the global mass balance. Backward Euler solves `(M − Δt S) u_next = M u_previous + Δt f b_next` and reuses the LU factors at a fixed time step.
- [Slab](../src/resolution/physics.py) is the per-area formulation used in the reconstruction studies. The chamber stores `V_g K_g/A` times its potential and loses ethanol by airflow. Scaling by the square root of the cell storage makes the spatial matrix symmetric and tridiagonal. We diagonalize it once. Each mode follows an independent first-order equation, so a piecewise-constant blood or ambient input has an exact exponential update over each time interval.
- [C++ modal stepping](../cpp/solver.cpp) updates all those modes in compiled code using precomputed decay and forcing factors. The result is transformed back to tissue cells in one matrix multiplication. Time steps within a trace depend on prior steps, so threading those steps would break the recurrence. Independent reconstruction trials are the parallel unit below.

## From wrist readings back to a curve

- [Inverter](../src/resolution/study.py) forms a piecewise-linear basis for blood concentration. It passes each basis curve through the model once and samples the resulting wrist response. A linear combination of these sampled responses gives the prediction for a candidate curve. The fit accounts for correlated measurement noise, keeps concentrations nonnegative, and penalizes changes in slope to reduce noise-driven spikes.
- For a fixed skin model, sample grid and penalty, all candidates share the same triangular factor `R`. [BatchNNLS](../src/resolution/backend.py) builds the Gram matrix once and projects all right-hand sides with one matrix multiply. The unconstrained solution provides a starting free set for each right-hand side. The C++ solver alternates between solving the free subproblem and clamping or releasing coefficients based on the optimality conditions. Python checks those conditions in the original residual coordinates and retries a rejected column with SciPy. This guards against numerical difficulty from forming normal equations.
- Independent fits run in contiguous chunks. Workers release the Python GIL, share the read-only matrix and own their scratch arrays. Batches under 48 examples run on one C++ worker. Around 24 examples per worker are required to add workers, with a default cap of eight. The benchmark shows results for small batches and for the 320-trial size used in the controlled study.
- [Controlled recovery](../src/resolution/controlled.py) uses a fine source grid to identify true peaks. The shift baseline is tuned on a separate development draw, and the false-split threshold comes from controls with one peak. The challenge shares noise draws across methods to keep comparisons paired. [Ambiguity](../src/resolution/ambiguity.py) separately finds minimum- and maximum-exposure curves satisfying the same noise, concentration and slope constraints.

## Forward calibration on real visits

The published frozen scripts are kept byte-for-byte because the replication checks their hashes. Here is how to read them:

- [calibration_choice.py](../src/resolution/phase_study/calibration_choice.py) uses measured breath as the input and predicts wrist. `responses` generates shared and time-rescaled curves. `calibrate` fits alternatives on early samples only. `decide_at_90` applies the locked margin before later wrist values are scored.
- [mechanisms.py](../src/resolution/phase_study/mechanisms.py) compares baseline offset, gain and physical air exchange in the chamber. Changing airflow alters both the lag and the amplitude produced by a given input. Held-out comparisons use identical later breath forcing and identical scored wrist samples.
- [external_skyn.py](../src/resolution/phase_study/external_skyn.py) digitizes the published BACtrack figures. It preserves the measured breath dots and estimates wrist values from the colored trace. [frozen_replication.py](../src/resolution/phase_study/frozen_replication.py) rechecks the frozen code, digitizes the independent charts, and applies the early rule without refitting it.

## Build options and benchmark

- `BME307_BUILD_NATIVE=1` requires a successful C++ build. With the default `auto`, a machine without a working C++ compiler can still install the package and use the SciPy reference. `BME307_BUILD_NATIVE=0` explicitly skips the extension.
- `BME307_BACKEND=cpp` requires the installed C++ backend. `BME307_BACKEND=scipy` reproduces the reference numerical path. `BME307_THREADS=4` sets a worker cap for the batched inverse.
- On macOS, if an Xcode preview SDK is selected and the build fails, choose a compatible stable SDK with `SDKROOT` for that install. The project was tested on Apple M5 Pro with Apple Clang and the macOS 15.4 SDK.
- `scripts/benchmark.py` fixes the input seed, warms up each backend, bounds BLAS to one thread, benchmarks identical inputs and verifies the returned curves within numerical tolerance. Results are kernel timings, including the inverse's whitening and reconstruction steps. They do not measure the time to install dependencies, rebuild the cohort, or render the book.

### Measured on the project machine

On an Apple M5 Pro, median of five runs with one BLAS thread:

| Inverse trials per batch | SciPy | C++, one worker | C++, up to eight workers |
| ---: | ---: | ---: | ---: |
| 16 | 2.09 ms | 0.26 ms | 0.25 ms |
| 64 | 8.08 ms | 0.83 ms | 0.51 ms |
| 320 | 39.72 ms | 4.07 ms | 0.95 ms |
| 1,024 | 129.81 ms | 12.97 ms | 2.67 ms |

For one 1,201-step chamber state history, the modal update and reconstruction ran in 0.18 ms versus 4.88 ms. A complete nominal high-noise, four-minute controlled scenario, including simulated data, peak scoring, and output writing, took 0.93 s in C++ mode versus 1.85 s in SciPy mode. All 51 recovery rows and six limit rows matched within numerical tolerance. Separately, plotting with each backend gave pixel-identical PNG files for all 26 figures. Timings vary with machine, inputs and thread count.
