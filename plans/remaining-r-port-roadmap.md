# Remaining R Port — Roadmap

Status: **done** — R1 done, R2 done (merged in PR #14; two golden exceptions documented as reference-optimizer artifacts in `tests/golden/TOLERANCE.md` §9), R3 done (§5.4), R4 done (§6), R5 done (§7.4), R6 done (§8.1).

| Phase | State |
|---|---|
| R1 — WAIC / log scores | **done** |
| R2 — 26 missing families | **done** (2 documented golden exceptions) |
| R3 — optional outputs | **done** (§5.4) |
| R4 — model selection | **done** (§6) |
| R5 — reliability testing | **done** (§7.4) |
| R6 — extras | **done** (§8.1) |
 This document is the single source of truth for the
work that remains to reach feature parity with the reference R package
(`fitdistcp` v0.2.3, vendored read-only at `tools/fitdistcp-ref/`).

## 0. Binding scope

**R is the primary binding; Python is a second-class binding.** The reference
package is R, so R is the parity target: every function in the reference gets an
R counterpart. Python gets the per-family `pdf`/`cdf`/`ppf`/`rvs` surface and the
diagnostics, but **not** the R-only orchestration layers — model selection
(`ms_*`), reliability testing (`reltest`/`reltest2`), and the plotting routines.
Those are implemented in `crates/fitdistcp-r/R/` and have no Python equivalent.
This is a deliberate scope decision, not an oversight; if Python parity for
`ms_*` is ever wanted, it is a new phase, not a gap in this plan.

## 1. Where we are

The 11 original families are complete, including posterior sampling (the 26
R2 families of §4 are implemented on top of them):

| Family | Core model | Path | R binding |
|---|---|---|---|
| `norm` | `models/norm.rs` | analytic CP | `q/d/p/r/t` |
| `norm_p1` | `models/norm_p1.rs` | analytic CP | `q/d/p/r/t` |
| `genextreme` (GEV) | `models/genextreme.rs` | DMGS | `q/d/p/r/t` |
| `genextreme_p1` | `models/genextreme_p1.rs` | DMGS | `q/d/p/r/t` |
| `genextreme_p12` | `models/genextreme_p12.rs` | DMGS | `q/d/p/r/t` |
| `genpareto` (GPD) | `models/genpareto.rs` | DMGS | `q/d/p/r/t` |
| `gumbel` | `models/gumbel.rs` | DMGS | `q/d/p/r/t` |
| `lnorm` | `models/lnorm.rs` | analytic CP | `q/d/p/r/t` |
| `weibull` | `models/weibull.rs` | DMGS | `q/d/p/r/t` |
| `gamma` | `models/gamma.rs` | DMGS (shape, scale) | `q/d/p/r/t` |
| `expon` | `models/expon.rs` | analytic CP | `q/d/p/r/t` |

What is **not** ported:

1. ~~**Diagnostics on the existing 11.**~~ Implemented in R1: WAIC and
   leave-one-out log scores are wired through core plus the R and Python
   bindings. The reference does not expose log scores for the GEV/GPD/GEV
   predictor families; the port computes finite generic DMGS scores there
   (except the documented GPD CP score, which remains `NaN`) and the golden
   fixture records those reference gaps as null.
2. ~~**26 model families** (listed in §4).~~ Implemented through core, posterior sampling, diagnostics, R/Python bindings, and the combined R2 golden fixture; two numerical-golden exceptions remain documented as reference-optimizer artifacts in `tests/golden/TOLERANCE.md` §9.
3. **Optional outputs**: `boot`/`nboot`, `pwm`, `customprior`/`extramodels` —
   R3 done; see §5.4.
4. **Model selection**: `ms_flat_1tail`, `ms_flat_2tail`, `ms_predictors_1tail`,
   `ms_predictors_2tail`.
5. **Reliability testing**: `reltest`, `reltest2` and both plot routines —
   R5 done; see §7.4.
6. **Extras**: plotting, manual helpers (`man`, `manf`, `manr`), example data
   (`data/*.rda`), and the experimental `ppm` code.

## 2. Guiding rules

These apply to every phase below and are not repeated per phase.

- **One rule, one place.** Each behavioural rule is stated once in this plan and
  referenced elsewhere. When a rule is dropped, delete it from the criteria, the
  sketch, and the test in the same edit.
- **Golden fixtures are the acceptance test.** Every new family gets a
  `tools/generate_<family>_golden.R` generator that `source()`s the reference
  package and writes `tests/golden/<family>_golden.json`, plus a Rust harness in
  `crates/fitdistcp-core/tests/`. Tolerances go in `tests/golden/TOLERANCE.md`.
- **Placeholders stay byte-identical until a phase lands.** A binding that has
  not been wired must keep returning the reference placeholder string, so the
  drop-in tests keep passing.
- **All tooling runs in the `dev` container** (`docker compose run --rm dev ...`).
- **Keep the AGENTS.md code map current.** Any change that moves a line in a
  file listed in the map updates the map in the same commit.

## 3. Phase R1 — Wire WAIC and log scores through the bindings (existing 11)

This is the first phase because it is the smallest change with the largest
visible payoff: it turns four placeholder fields into real numbers for all 11
families and unblocks model selection (§6).

### 3.1 Core

Add a diagnostics entry point that computes WAIC and log scores for a fitted
model, so the bindings do not have to re-derive `lddi`/`lddd`/`lambdad`:

```rust
// crates/fitdistcp-core/src/api.rs
pub struct DiagnosticsRequest {
    pub waic: bool,
    pub logscores: bool,
}

impl FitResult {
    /// Populate `waic1`, `waic2`, `ml_oos_logscore`, `cp_oos_logscore`.
    pub fn with_diagnostics<M>(mut self, model: &M, req: &PredictionRequest,
                               cfg: &DiagnosticsRequest) -> Self
    where M: DmgsModel + DiagnosticsLogScores + DiagnosticsWaic + Clone + Sync;
}
```

Rules:

- `waic1`/`waic2` come from `make_waic(model, params, y, lddi, lddd, lambdad)`
  with `lddi = normalized_ldd(params, y)⁻¹`, `lddd = normalized_lddd(params, y)`,
  `lambdad = log_prior_slope(params)` — the same three quantities
  `DmgsIntegrator::cp_pdf` already builds.
- Log scores use the `DiagnosticsLogScores` hook. Homogeneous models default
  to `logscores(model, y, init)`; `norm`, `lnorm`, `exp`, and `norm_p1`
  override it with their reference analytic leave-one-out forms, and GEV
  predictor models override it to subset/re-center predictors per fold.
- WAIC uses the parallel `DiagnosticsWaic` hook so predictor models evaluate
  observation-wise densities at `t_i`/`t1_i`/`t2_i` rather than always at the
  prediction point.
- The **GPD has no calibrating-prior log score** in the reference
  (`qgpd_k1_cp` never calls a `gpd_k1_logscores`); its generic maximum-
  likelihood leave-one-out score remains finite, `cp_oos_logscore` stays `NaN`,
  and the `ms_flat_1tail` weight vector treats that CP score as `NA`.
- When `cfg.waic == false` the fields stay `None` and the binding emits the
  reference placeholder string, so `waicscores = FALSE` output is unchanged.

### 3.2 Bindings

- **R** (`crates/fitdistcp-r/src/rust/src/lib.rs`): add `waicscores` and
  `logscores` logical arguments to every `q***_cp` wrapper. They are appended after
  `rust`/`nrust` in the R wrapper signatures to preserve the existing positional
  calling convention, while named arguments retain reference semantics. Replace the
  `WAICSCORES_NOT_SELECTED` / `LOGSCORES_NOT_SELECTED` values in
  [`q_cp_list`](crates/fitdistcp-r/src/rust/src/lib.rs:508) and
  [`q_cp_list_norm_p1`](crates/fitdistcp-r/src/rust/src/lib.rs:369) with the
  computed values, falling back to the placeholder when not requested.
- **Python** (`crates/fitdistcp-py/src/lib.rs`): the `waicscores`/`logscores`
  arguments are already accepted and currently discarded (`let _ = (...)`).
  Thread them into `DiagnosticsRequest` and let
  [`put_waic`](crates/fitdistcp-py/src/lib.rs:595) /
  [`put_logscores`](crates/fitdistcp-py/src/lib.rs:608) emit real values.

### 3.3 Tests

- Golden: `tools/generate_diagnostics_golden.R` runs `q***_cp(..., waicscores=TRUE,
  logscores=TRUE)` for all 11 families on fixed data and records `waic1`,
  `waic2`, `ml_oos_logscore`, `cp_oos_logscore`.
- Rust: `crates/fitdistcp-core/tests/diagnostics_golden.rs`.
- R testthat: assert the fields are numeric (not the placeholder string) when
  requested, and the placeholder string when not.
- Python pytest: same, via `test_dropin_compat.py`.

### 3.4 Acceptance

- All 11 families return finite `waic1`/`waic2`; the eight families whose
  reference implements log scores match them within the documented tolerance,
  the remaining generic-DMGS log scores are finite, and the GPD CP score is
  `NaN` exactly as specified in §3.1.
- `waicscores = FALSE` / `logscores = FALSE` output is byte-identical to today.

## 4. Phase R2 — The 26 missing families, in groups

Each family needs, in the core:

1. `models/<family>.rs` — `Derivatives` (`loglik`, `n_params`, `setics`,
   `valid_params`, `needs_multistart`) and, where the reference has them,
   analytic `score`/`hessian`/`third_derivatives`/`mixed_derivatives`.
2. `dmgs/models.rs` — `DmgsModel` (`pdf`, `cdf`, `quantile`, `log_prior_slope`,
   `mean_derivs`, and analytic `density_*_derivs`/`cdf_*_derivs` where the
   reference has `*_f1fa`/`*_f2fa`/`*_mu1fa`/`*_mu2fa`).
3. `dmgs/sampling.rs` — `PosteriorDensity` (`posterior_log_prior`,
   `positive_parameter_indexes`, `posterior_is_proper`).
4. An `api.rs` entry point if the family needs a non-generic path (a
   `revert2ml` guard, a quantile-derived density, or a non-standard
   parameterization like the gamma's `(shape, scale)`).
5. Binding wrappers `q/d/p/r/t` in both bindings, plus the Python submodule.
6. A golden generator and harness.

### Group A — location/scale DMGS (lowest risk)

`cauchy`, `logis`, `frechet_k1`, `halfnorm`, `unif`, `pareto_k2`.

These are the closest analogues of `gumbel`/`weibull`: a location and/or scale
with a right-Haar prior on the scale, and a `*_mu1f`/`*_mu2f` pair in the
reference. They are **not** all two-parameter: `cauchy`, `logis` and
`frechet_k1` have two free parameters, while `halfnorm` has one (scale only,
location fixed at 0), `pareto_k2` has one free parameter plus a known scale
(`kscale`), and `unif` has two bounded parameters with no scale prior at all.
Each of the one-parameter and bounded cases needs its own `log_prior_slope`
(the reference uses `lambdad_rhp` with zero components) and its own
`n_params`/`setics` handling.

### Group B — three-parameter shape families

`gnorm_k3`, `lst_k3`, `gev_k3`.

`gev_k3` is the GEV with a **fixed** shape (`kshape`), so it reuses the GEV
machinery with a 2-parameter fit; `lst_k3` and `gnorm_k3` add a known `kdf` /
`kbeta`. All three need the `k*` known-parameter plumbing in the binding
signature.

### Group C — predictor families

`exp_p1`, `pareto_p1k2`, `lnorm_p1`, `logis_p1`, `cauchy_p1`, `gumbel_p1`,
`frechet_p2k1`, `weibull_p2`, `gev_p1k3`, `norm_p12`, `lst_p1k3`.

`pareto_p1k2` is required by `ms_predictors_1tail` (§6) and is the Pareto
counterpart of `exp_p1`: a predictor on the scale with a known shape.

These follow the `genextreme_p1` / `genextreme_p12` pattern: centered predictor,
`maket0` resolution, `predictedparameter`/`adjustedx` in the return list.
`norm_p12` and `lst_p1k3` have **two** predictors (location and log scale) and
must follow the AGENTS.md trap: check each predictor separately, never the joint
design test `s11*s22 - s12^2 > 0`.

### Group D — positive-support families

`invgamma`, `invgauss`.

Both are two-parameter with a positive support and a non-trivial mean; the
reference uses numerical derivatives for parts of `invgauss`, so the numerical
fallback is acceptable where the reference itself is numerical.

### Group E — GEV predictor extensions

`gev_p1n`, `gev_p123`.

`gev_p1n` is the GEV with one to three predictors on the **location**; `gev_p123` has three
predictors (location, log scale, shape) and six parameters. These are the
highest-risk families and come last in R2.

### Group F — alternate versions (lowest priority)

`norm_dmgs`, `lnorm_dmgs`.

These are DMGS versions of models we already have analytically. They are
implemented as experimental reference-parity/testing families because the
reference `reltest` harness includes them (`002b_reltest_libs.R`); they are not
the recommended first-class normal/lognormal APIs.

### R2 acceptance

- R2 groups are integrated and merged to `main` (PR #14) with the combined
  `tools/generate_r2_golden.R` / `tests/golden/r2_golden.json` /
  `crates/fitdistcp-core/tests/r2_golden.rs` fixture path.
- `cargo clippy --workspace --all-targets -- -D warnings` and `cargo fmt --check`
  stay clean.
- The R and Python drop-in tests keep passing.
- The two numerical-golden exceptions are enumerated only in
  `tests/golden/TOLERANCE.md` §9. They are documented reference-optimizer
  artifacts rather than ordinary initialization gaps; closing them requires a
  deliberate decision to change constraints or deviate from the reference.

## 5. Phase R3 — Optional outputs

R3 is **not** gated on R2. Bootstrap and PWM are generic over any model that
implements the existing traits, so they can be built and tested against the 11
families we already have, in parallel with R2. Only R3.3 (custom prior and
extramodels) needs the GEV/GPD families, which already exist.

### 5.1 Bootstrap (`boot`, `nboot`) — parallel with R2

The reference `*_boot` helpers resample `x` with replacement, refit, and return
`sim_vals`. Add a core `bootstrap(model, y, nboot, seed) -> Vec<Vec<f64>>` using
the existing seeded PRNG, then wire `bs_pdf`/`bs_cdf`/`bs_quantiles` in the
bindings. Deterministic via an explicit seed, like `reltest_seeded`. Works on
all 11 existing families immediately; new R2 families inherit it for free
because it is generic over `Derivatives`.

### 5.2 PWM (`pwm`) — parallel with R2

The reference uses `fExtremes::gevFit(type="pwm")` for the GEV. Port the
probability-weighted-moment estimator directly (it is a closed-form
order-statistic computation) rather than depending on `fExtremes`. Wire
`pw_params`/`pw_quantiles`. The GEV already exists, so this needs nothing from
R2.

### 5.3 Custom prior and extramodels — needs only the existing GEV/GPD

`customprior` adds a user-supplied shape slope to `lambdad`; `extramodels`
returns the Laplace (`lp_*`), Laplace-with-1/σ (`lp2_*`), and user-gradient
(`dpi_*`) variants. Both are `dmgs` calls with a different `pidopi`/`lddd`, so
they are cheap. Wire `custom_quantiles`, `custom_mean`, `lp_quantiles`,
`lp2_quantiles`, `dpi_quantiles`. The reference only exposes these on the GEV
and GPD, both of which are already ported.

### 5.4 R3 status

Landed (core `crates/fitdistcp-core/src/optional.rs`; fixture
`tests/golden/r3_golden.json`, tolerances in `tests/golden/TOLERANCE.md` §10):

- [x] Core `bootstrap` / `bootstrap_predict`, generic over `Derivatives` /
      `DmgsModel`, on an explicit-seed `XorShift64Star` stream.
- [x] Core `gev_pwm_params` (direct port of the `fExtremes` PWM estimator;
      golden-checked against `fExtremes::gevFit`).
- [x] Core `dmgs_quantiles_with_prior`, `gev_custom_quantiles`,
      `gpd_extra_models` (golden-checked against the reference at `1e-6`).
- [x] R GEV: `qgev_cp(pwm, extramodels, customprior, boot, nboot)`,
      `dgev_cp`/`pgev_cp(boot, nboot)`, `rgev_cp(boot)`, `tgev_cp("boot", ...)`.
- [x] R GPD: `qgpd_k1_cp(extramodels, customprior)`.
- [x] Python: `genextreme.ppf(pwm, extramodels, customprior)`,
      `genpareto.ppf(extramodels, customprior)`.

- [x] R normal: `dnorm_cp`/`pnorm_cp(boot, nboot)`, `tnorm_cp("boot", ...)`.
- [x] R `norm_p12`: `dnorm_p12_cp`/`pnorm_p12_cp(boot, nboot)` and
      `tnorm_p12_cp(method = "boot")` with paired `(x, t1, t2)` resampling
      (core `norm_p12_bootstrap`), plus `qnorm_p12_cp(extramodels)` →
      `lp_quantiles` (golden-checked at `1e-6`).

Nothing further to port in R3. The reference items below have no numerical
content of their own:

- `extramodels` on `gev_p1`, `gev_p1n`, `gev_p12`, `gev_p123` and on the GPD
  `d/p/r/t` accessors is accepted by the reference but changes no returned
  field (`gev_p123` computes a `crhp_mle_quantiles` it never returns), so the
  port does not add the argument.
- `custom_mean` (GEV) is `Inf` in the reference whenever it is computed. It
  stays `NaN` in the port together with `ml_mean`/`cp_mean`, because the R
  wrappers do not expose `means` at all (existing documented deviation); it
  moves with that work, not R3. For the same reason `means = TRUE` does not
  switch the extramodel quantiles on, as it does in the reference.
- Python has no bootstrap outputs: its API carries no `boot` argument.

Deliberate deviations from the reference:

- Bootstrap draws come from the port's seeded stream, not R's global RNG, so
  only distributional agreement is expected (same policy as posterior sampling).
- The GEV `boot` paths use `nboot` resamples. The reference draws `nrust`
  resamples in `qgev_cp`/`dgev_cp`/`pgev_cp` and then divides `bs_pdf`/`bs_cdf`
  by `nboot`, which is only a mean when the two are equal.
- `rgev_cp` takes `boot = TRUE`; the reference selects it with
  `method = "boot"`.
- `tnorm_p12_cp(n, x, t1, t2, method = "rust")` takes `method` last; the
  reference takes it first. The existing positional signature is kept.
- Bootstrap refit starts differ from the reference. `gev_boot` and
  `norm_p12_boot` call `setics` inside the loop with the previous `ics`, so
  only the first resample gets a data-driven start and every later refit
  reuses that first start. The port starts each `norm_p12` refit from its own
  resample's regression (`lm(x ~ t1)`, as `norm_p12_setics`), and each GEV
  and normal refit from the fixed vector the binding passes.
- The PWM shape root is solved to machine precision; the reference stops at
  `uniroot`'s default tolerance, so `pw_params` agree to about `1e-4`.

## 6. Phase R4 — Model selection (R only)

`ms_flat_1tail`, `ms_flat_2tail`, `ms_predictors_1tail`, `ms_predictors_2tail`
are R-level functions that call the `q***_cp` routines with
`waicscores=TRUE, logscores=TRUE, means=TRUE`, build AIC/WAIC/log-score weights,
and plot QQ panels. They depend on R1 (WAIC/log scores) and on the families in
each list. **They are R-only** (see §0): there is no Python `ms_*` surface.

| Function | Families |
|---|---|
| `ms_flat_1tail` | `exp`, `pareto_k2`, `halfnorm`, `lnorm`, `frechet_k1`, `weibull`, `gamma`, `invgamma`, `invgauss`, `gpd_k1` |
| `ms_flat_2tail` | `norm`, `gnorm_k3`, `gumbel`, `logis`, `lst_k3`, `cauchy`, `gev` |
| `ms_predictors_1tail` | `exp_p1`, `pareto_p1k2`, `lnorm_p1`, `frechet_p2k1`, `weibull_p2` |
| `ms_predictors_2tail` | `norm_p1`, `gumbel_p1`, `logis_p1`, `lst_p1k3`, `cauchy_p1`, `gev_p1` |

Implement these as R functions in `crates/fitdistcp-r/R/` (not in the Rust
core): they are orchestration plus plotting, and keeping them in R preserves the
reference's return data frames. The weight computation
(`exp(0.5*(max(score)+score))` normalised to 100) is a small helper.

**Status: done.** The four drivers are in
`crates/fitdistcp-r/R/model-selection.R`, tested against the reference data
frames in `tests/golden/r4_golden.json` (`TOLERANCE.md` §12).

- The 17 flat `q***_cp` wrappers the drivers call now take `means = FALSE`;
  when set, `ml_mean`/`cp_mean` carry the predictive means with the reference
  conventions (`Inf` CP mean for `pareto_k2`/`frechet_k1`, fitted location
  for `logis`/`gnorm_k3`/`lst_k3`). Predictor wrappers and `custom_mean` are
  unchanged (§5.4).
- Predictor QQ panels detrend the data in the driver, because only `norm_p1`
  and `gev_p1` return `adjustedx`.
- CP return periods invert the CP quantile function, because `p***_cp`
  reports `cp_cdf` at the ML parameters.
- Deviations from the reference: the exponential ML return period is filled
  in, the `weibull` and `gamma` QQ panels plot their own CP quantiles (the
  reference plots a neighbour's), and `ms_flat_2tail` names its third
  parameter column.

## 7. Phase R5 — Reliability testing (R only)

R5 is gated on **all of R2**, because the full `reltest` covers all 37 models in
the reference list. It also needs R1 (the log scores feed the reliability
comparison) and R3.3 (the `extramodels` variants that `reltest2` compares
against). It is R-only (see §0).

### 7.1 Full `reltest`

Extend `RelModel` from 8 to the full reference list (the 37 names in
`002a_reltest.R`), add `nrepeats`, `dmgs`, `aderivs`, `unbiasedv`, `pwm`,
`minxi`, `maxxi`, and the `maxfreqexceeded` output for the EVT models. Every
model in the list must exist in the core first, which is why this waits for R2.

### 7.2 `reltest2`

`reltest2` compares five prediction methods (`ml`, `flat`, `crhp_ml`, `jp`,
`cp`) for `gev`, `gpd_k1`, `gev_p1`. It needs the `extramodels` variants from
R3.3, so it comes after R3.

### 7.3 Plots

`testppm_plot` (9 panels) and the `reltest2` plot. These are R graphics code;
port them as R functions in `crates/fitdistcp-r/R/` rather than reimplementing
base graphics in Rust.

### 7.4 R5 status

Landed as R functions in `crates/fitdistcp-r/R/` (`reltest.R`, `reltest2.R`,
`reltest_plots.R`); fixture `tests/golden/r5_golden.json` (generator
`tools/generate_r5_golden.R`), tolerances in `tests/golden/TOLERANCE.md` §11,
tests in `crates/fitdistcp-r/tests/testthat/test-r5-reltest.R`.

- [x] `reltest` for 36 of the 37 reference names, with `nrepeats`, `dmgs`,
      `unbiasedv`, `pwm`, `minxi`, `maxxi` and `maxfreqexceeded` (`gev`,
      `gpd_k1`, `gev_p1`, `gev_p12`). `debug` and `aderivs` are accepted and
      ignored (the core has no debug output and no numerical-derivative path).
- [x] `reltest2` for `gev`, `gpd_k1`, `gev_p1` (five method rows).
- [x] `testppm_plot` and `reltest2_plot`.

Deviations from §7.1–§7.2, all recorded in `TOLERANCE.md` §11:

- **R-level orchestration, not `RelModel`.** The per-family `q***_cp` logic
  lives in the R binding, and R5 is R-only, so `reltest` drives the bindings
  from R (as §6 does for `ms_*`). The core `RelModel` (8 models) is unchanged
  and still serves the Python `reltest`.
- **`lst_p12k3` raises an error.** The reference lists it but its simulate /
  predict / exceedance branches are commented out, and no `qlst_p12k3_cp`
  exists there or here.
- **Models the reference cannot run** (`unif`, `pareto_k2`, `pareto_p1k2`,
  `frechet_k1`, `frechet_p2k1`, `gpd_k1`, `gev_p1k3`, `norm_p12`, `gev_p123`:
  missing or too-short default parameters, or a broken dispatch branch) work
  here, with defaults chosen to match the reference parameter order.
- **`reltest2` fills only the `ml` and `cp` rows**, exactly as the reference
  does; its `flat`, `jp` and `rh_ml` rows are zero predictions there too.
- **Random streams differ.** Simulation uses base R generators, so results
  match the reference statistically, not draw for draw; the golden test
  compares predictions and exceedances on reference-simulated samples.

## 8. Phase R6 — Extras (R only)

- **Plotting**: the QQ panels used by model selection and reliability testing
  (R-level, see R4/R5). No Python equivalent.
- **Manual helpers**: `man`, `manf`, `manr` are roxygen parameter blocks. Port
  them as a shared `@inheritParams` documentation file so the generated `.Rd`
  pages match the reference.
- **Example data**: copy the `data/*.rda` files from the reference into
  `crates/fitdistcp-r/data/` and add `200_example_data.R`-style documentation.
  These are needed by the reference examples and by `ms_*`.
- **`ppm`**: the reference `300_ppm_temporary.R` is a set of empty stubs
  (`qgamma_ppm`, `qgev_ppm`, ...). Port them as documented stubs that raise
  "not implemented", matching the reference's behaviour, and mark the phase
  experimental.

### 8.1 R6 status

Landed in `crates/fitdistcp-r/` (`R/man.R`, `R/manf.R`, `R/manr.R`,
`R/example_data.R`, `R/ppm.R`, `data/*.rda`); fixture
`tests/golden/r6_golden.json` (generator `tools/generate_r6_golden.R`), tests
in `crates/fitdistcp-r/tests/testthat/test-r6-extras.R`, and a reference
comparison in `tools/check_r6_against_reference.R`.

- [x] **Plotting**: the QQ panels of the four `ms_*` functions (R4) and
      `testppm_plot` / `reltest2_plot` (R5) emit the same graphics as the
      reference for the same inputs (compared as uncompressed PDF streams).
- [x] **Manual helpers**: `man`, `manf` and the 16 `man*` helpers of
      `008_manr.R`, with the reference signatures; the generated `.Rd` pages
      equal the reference pages.
- [x] **Example data**: all 61 `data/*.rda` files, byte-identical to the
      reference, documented as in `200_example_data.R`; `LazyData: true`.
- [x] **`ppm`**: the nine functions of `300_ppm_temporary.R`, exported and
      documented as experimental.

Deviations:

- **`ppm` raises an error.** The reference bodies are empty and return `NULL`;
  the port raises "not implemented" (as this section asks) so a call cannot be
  mistaken for a result.
- **`man.Rd` documents `weighttype`.** The reference source `006_man.R`
  documents it but the committed reference `man.Rd` is stale and omits it.

## 9. Dependency graph

R3 runs in parallel with R2: bootstrap and PWM are generic over the existing
traits and need nothing from the new families. R5 waits for **all** of R2
because the full `reltest` covers all 37 models.

```mermaid
graph LR
    R1[R1 WAIC and log scores] --> R4[R4 Model selection]
    R1 --> R5[R5 Reliability testing]
    R2A[R2A location-scale] --> R2B[R2B shape families]
    R2B --> R2C[R2C predictor families]
    R2C --> R2E[R2E GEV predictor extensions]
    R2A --> R2D[R2D positive support]
    R2A --> R2F[R2F alternate versions]
    R2B --> R2F
    R2C --> R2F
    R2D --> R2F
    R2E --> R2F
    R3[R3 Optional outputs] --> R5
    R2A --> R5
    R2B --> R5
    R2C --> R5
    R2D --> R5
    R2E --> R5
    R2F --> R5
    R2C --> R4
    R2D --> R4
    R4 --> R6[R6 Extras]
    R5 --> R6
```

R3 has no incoming edge from R2: it can start as soon as R1 lands (or even
before, since bootstrap and PWM do not touch the diagnostics).

## 10. Coverage checklist

Update this table as each phase lands.

| Area | Reference | Ported | Phase | Binding |
|---|---|---|---|---|
| Families | 26 + 11 | 37 (2 golden exceptions) | R2 done | R + Python |
| WAIC / log scores | all | wired for all families | R1 done | R + Python |
| Bootstrap | norm, norm_p12, GEV | done | R3 done | R |
| PWM | GEV | done | R3 done | R + Python |
| Custom prior / extramodels | GEV, GPD, norm_p12 | done (quantiles; means follow the `means` deviation) | R3 done | R + Python (GEV, GPD) |
| Model selection | 4 functions | done | R4 done | R only |
| `reltest` | 37 models | 36 (`lst_p12k3` is disabled in the reference) | R5 done | R only |
| `reltest2` | 3 models | done | R5 done | R only |
| Plots | 3 routines | done (`ms_*` QQ panels, `testppm_plot`, `reltest2_plot`) | R6 done | R only |
| Manual helpers | 3 blocks | done | R6 done | R only |
| Example data | 60+ datasets | done (61) | R6 done | R only |
| `ppm` | stubs | done (raise "not implemented") | R6 done | R only |
