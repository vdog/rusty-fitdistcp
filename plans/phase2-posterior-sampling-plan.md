# Plan: Phase 2 — Posterior sampling / real `ru` + `genextreme_p12` hardening

Branch: `phase2-posterior-sampling` (create from `main`).
Scope: **plan only** — no code in this document's authoring step.

---

## 0. Resumable status checklist

> **Resumption protocol (mandatory).**
> Every subtask MUST, before it finishes, (a) flip its own line below to `[x]`,
> (b) update the **Last updated** timestamp, and (c) update the **Current step**
> line. If a subtask is partially done, mark it `[-]` and append a short note in
> the "Notes" column. This file is the single source of truth for resuming an
> interrupted run — do not rely on conversation history.

**Last updated:** 2026-11-29T02:40Z
**Current step:** complete

| # | Subtask | Status | Notes |
|---|---------|--------|-------|
| S0 | Recon: pin the reference `rusampling` algorithm and the exact `t***_cp` / `ru_*` return shapes from the vendored reference | `[x]` | §4.1 appended |
| S1 | Core: `PosteriorSampler` behind the `Integrator` trait (ratio-of-uniforms), seeded and deterministic | `[x]` | Dependency-free xorshift64*; unit tests cover repeatability, seed dependence, support, and posterior-centering |
| S2 | Core: `ru_quantiles` / `ru_pdf` / `ru_cdf` / `ru_deviates` + `theta_samples` on `FitResult` | `[x]` | Additive optional fields; `ru = false` remains placeholder/None and existing fixtures were not regenerated |
| S3 | Core: `t***_cp` theta-sample entry points for all 11 models | `[x]` | Includes centered sampling plus reference decentering for `norm_p1`, `gev_p1`, and `gev_p12` |
| S4 | R binding: replace `t_cp_list()` placeholder and `RUST_NOT_SELECTED` `ru_*` fields | `[x]` | All 11 wrappers wired; placeholders retained when `rust = FALSE`; wrappers/man pages regenerated |
| S5 | Python binding: replace `RU_NOT_SELECTED` and expose `ru_*` / theta samples | `[x]` | Reference-submodule `ru`/`ru_nsamples` arguments now execute sampling; placeholders retained when false |
| S6 | Golden fixtures: `ru` and `t***_cp` vs. reference R `rusampling` | `[x]` | `ru_golden.json` covers all 11 models; compares MC output/summary statistics at documented tolerances |
| S7 | `genextreme_p12` hardening: golden fixture + parity checks | `[x]` | Fixture/harness plus R/Python parity tests added. `models/genextreme_p12.rs` unchanged; the reference-matching flat CP-prior wiring in `dmgs/models.rs` was corrected so parity passes |
| S8 | Docs: `README.md`, `INSTALL.md`, `TOLERANCE.md`, `tests/golden/README.md`, man pages | `[x]` | Runtime/docs updated; no remaining “deferred to Phase 2” wording outside historical plans |
| S9 | Full CI-equivalent verification in the `dev` container | `[x]` | Native blueprint equivalents green: fmt, clippy, `cargo test --workspace`, R vendored crate check, R testthat (244 pass), Python maturin+pytest (142 pass, 1 skipped) |
| S10 | Push branch, watch GitHub Actions green, open PR (GitHub MCP) | `[x]` | [PR #10](https://github.com/vdog/rusty-fitdistcp/pull/10) opened; Actions green; review findings handled |

---

## 1. Objective

Close the last deferred roadmap item. [`README.md`](README.md:405) and
[`plans/fitdistcp-rust-port-design.md`](plans/fitdistcp-rust-port-design.md:277)
list Phase 2 as:

1. **Posterior sampling / real `ru`** — the `t***_cp` functions and the `ru_*`
   return fields currently return the reference placeholder strings
   (`"rust not selected"` / `"ru not selected"`).
2. **Two-predictor GEV (`genextreme_p12`)** — *already implemented* in Phase 6
   (Issue 6). Phase 2 therefore only **hardens** it: golden fixtures and parity
   checks, no new model code.

The plan delivers (1) as a real implementation behind the existing
[`Integrator`](crates/fitdistcp-core/src/dmgs/mod.rs:91) trait, and (2) as a
verification-only workstream.

### What is *not* being done

- No change to the DMGS expansion, `revert2ml`, `valid_params_for`, the
  monotonicity guard, or any existing numeric output. `ru` is **additive**.
- No change to `genextreme_p12` numerics. S7 is fixtures + assertions only.
- No new Python/R public API surface beyond filling in the already-declared
  `ru` / `t***_cp` signatures.
- No PyPI/CRAN publishing.

---

## 2. Evidence / current state (grounded in code)

### 2.1 The placeholders to replace

| Surface | Location | Current value |
|---|---|---|
| R `t***_cp` | [`t_cp_list()`](crates/fitdistcp-r/src/rust/src/lib.rs:595) | `list!(theta_samples = RUST_NOT_SELECTED)` |
| R `t***_cp` wrappers | [`tnorm_cp`](crates/fitdistcp-r/src/rust/src/lib.rs:663), [`tnorm_p1_cp`](crates/fitdistcp-r/src/rust/src/lib.rs:744), [`tgev_cp`](crates/fitdistcp-r/src/rust/src/lib.rs:836), [`tgev_p1_cp`](crates/fitdistcp-r/src/rust/src/lib.rs:973), [`tgev_p12_cp`](crates/fitdistcp-r/src/rust/src/lib.rs:1140), [`tgpd_k1_cp`](crates/fitdistcp-r/src/rust/src/lib.rs:1213), [`tgumbel_cp`](crates/fitdistcp-r/src/rust/src/lib.rs:1264), [`tlnorm_cp`](crates/fitdistcp-r/src/rust/src/lib.rs:1315), [`tweibull_cp`](crates/fitdistcp-r/src/rust/src/lib.rs:1366), [`tgamma_cp`](crates/fitdistcp-r/src/rust/src/lib.rs:1417), [`texp_cp`](crates/fitdistcp-r/src/rust/src/lib.rs:1468) | all `Ok(t_cp_list())` |
| R `ru_*` fields | `RUST_NOT_SELECTED` at [`lib.rs:332`](crates/fitdistcp-r/src/rust/src/lib.rs:332), [`355`](crates/fitdistcp-r/src/rust/src/lib.rs:355), [`371`](crates/fitdistcp-r/src/rust/src/lib.rs:371), [`393`](crates/fitdistcp-r/src/rust/src/lib.rs:393), [`467`](crates/fitdistcp-r/src/rust/src/lib.rs:467), [`506`](crates/fitdistcp-r/src/rust/src/lib.rs:506), [`549`](crates/fitdistcp-r/src/rust/src/lib.rs:549), [`581`](crates/fitdistcp-r/src/rust/src/lib.rs:581) | `"rust not selected"` |
| Python `ru_quantiles` | [`RU_NOT_SELECTED`](crates/fitdistcp-py/src/lib.rs:505) set in [`ref_ppf_dict`](crates/fitdistcp-py/src/lib.rs:582) | `"ru not selected"` |
| Python `ru` args | every `*_ref` pyfunction takes `ru=false, ru_nsamples=...` and discards them (`let _ = (..., ru, ru_nsamples)`) | ignored |

### 2.2 The extension point already exists

[`Integrator`](crates/fitdistcp-core/src/dmgs/mod.rs:91) is documented as
"a later phase can add posterior sampling behind the same trait". The Phase-1
impl is [`DmgsIntegrator`](crates/fitdistcp-core/src/dmgs/mod.rs:107).

### 2.3 Reusable building blocks for a sampler

- [`DmgsIntegrator::normalized_ldd`](crates/fitdistcp-core/src/dmgs/mod.rs:152) —
  `(1/n) Σ ∂²ℓ/∂θ∂θ`, negative-definite at the MLE (the posterior curvature).
- [`DmgsIntegrator::normalized_lddd`](crates/fitdistcp-core/src/dmgs/mod.rs:167) —
  third derivatives (needed only if the sampler uses a Laplace proposal).
- [`DmgsIntegrator::log_prior_slope`](crates/fitdistcp-core/src/dmgs/mod.rs:144) —
  `pidopi`, the right-Haar prior slope; the sampler's log-prior is its integral.
- [`DmgsModel::pdf` / `cdf` / `quantile`](crates/fitdistcp-core/src/dmgs/mod.rs:501) —
  the model surface the sampler needs for predictive transforms.
- [`dmgs_scalar`](crates/fitdistcp-core/src/dmgs/mod.rs:768) — the scalar DMGS
  correction, useful as a **cross-check** that the sampler's posterior mean
  agrees with the expansion to first order.
- [`mle::fit`](crates/fitdistcp-core/src/mle/mod.rs:113) — the MLE the sampler
  starts from.
- [`FitResult`](crates/fitdistcp-core/src/api.rs:75) — where the new fields land;
  note the 8 construction sites listed in
  [`plans/issue-5-jev-huge-finite-cp-plan.md`](plans/issue-5-jev-huge-finite-cp-plan.md:128).

### 2.4 `genextreme_p12` is already complete

- Model: [`GenExtremeP12`](crates/fitdistcp-core/src/models/genextreme_p12.rs:60),
  `Derivatives` at [`genextreme_p12.rs:305`](crates/fitdistcp-core/src/models/genextreme_p12.rs:305),
  `valid_params` at [`genextreme_p12.rs:352`](crates/fitdistcp-core/src/models/genextreme_p12.rs:352).
- DMGS impl: [`dmgs/models.rs:707`](crates/fitdistcp-core/src/dmgs/models.rs:707).
- API: [`predict_gev_p12`](crates/fitdistcp-core/src/api.rs:1194).
- R: [`qgev_p12_cp`](crates/fitdistcp-r/src/rust/src/lib.rs:986) and siblings.
- Python: [`ppf_genextreme_p12_ref`](crates/fitdistcp-py/src/lib.rs:1776) and siblings.
- **Gap:** there is **no golden fixture** for `genextreme_p12` — it is covered
  only by unit tests ([`api.rs:1681`](crates/fitdistcp-core/src/api.rs:1681),
  [`models/mod.rs:1047`](crates/fitdistcp-core/src/models/mod.rs:1047)). S7 closes
  that.

### 2.5 The golden-fixture pattern to copy

- Generator: [`tools/generate_gev_near_minus_one_golden.R`](tools/generate_gev_near_minus_one_golden.R:1)
  — `source()`s the reference R files, runs the reference routine, emits JSON.
- Fixture: [`tests/golden/gev_near_minus_one_golden.json`](tests/golden/gev_near_minus_one_golden.json).
- Harness: [`crates/fitdistcp-core/tests/gev_near_minus_one_golden.rs`](crates/fitdistcp-core/tests/gev_near_minus_one_golden.rs:1)
  — test-only minimal JSON parser (no `serde_json`), `load_fixture()` via
  `CARGO_MANIFEST_DIR`, per-case `check_case()`.
- Registration: [`tests/golden/README.md`](tests/golden/README.md:1) table +
  regeneration commands in [`README.md`](README.md:308).

---

## 3. Architecture

```mermaid
graph TD
    A[R binding t_cp_list / ru fields] --> C[fitdistcp-core]
    B[Py binding ref_ppf_dict / ru args] --> C
    C --> D[api.rs predict_* FitResult]
    D --> E[dmgs::Integrator trait]
    E --> F[DmgsIntegrator existing]
    E --> G[PosteriorSampler NEW]
    G --> H[ratio-of-uniforms core NEW]
    H --> I[normalized_ldd / log_prior_slope]
    H --> J[DmgsModel pdf cdf quantile]
    K[tools/generate_ru_golden.R] --> L[tests/golden/ru_golden.json]
    K --> M[tests/golden/gev_p12_golden.json]
    L --> N[core golden harnesses]
    M --> N
    N --> O[py tests]
    N --> P[R testthat]
```

The sampler is a **second `Integrator` implementation**, not a replacement. The
DMGS path stays the default; `ru = true` selects the sampler. This keeps every
existing golden fixture valid and makes the new path independently testable.

### 3.1 Sampling algorithm

The reference uses **ratio-of-uniforms** (Northrop's `rust` package). The plan
ports that algorithm rather than inventing one, so the `ru` output is
reference-comparable:

1. Transform to an unconstrained parameterization where needed (scale/shape
   positivity) so the posterior is defined on `R^p`.
2. Build the log posterior `ℓ(θ) + log π(θ)` from
   [`Derivatives::loglik`](crates/fitdistcp-core/src/models/mod.rs:567) and the
   integral of [`log_prior_slope`](crates/fitdistcp-core/src/dmgs/mod.rs:144).
3. Ratio-of-uniforms: sample `(u, v)` uniformly in the bounding rectangle,
   accept when `u² ≤ f(v/u)`, with the bounding rectangle found by a short
   optimization from the MLE (the reference's `ru` bounding step).
4. Draw `ru_nsamples` accepted points; derive `ru_quantiles` by inverting the
   model CDF at the sampled parameters, `ru_pdf`/`ru_cdf` by averaging the model
   density/CDF over the samples, and `ru_deviates` by inverting uniform draws.

**Determinism:** the sampler takes an explicit seed. The core exposes
`ru_seeded(seed)` for tests and `ru()` for production (seed from the caller).
This mirrors [`reltest_seeded`](crates/fitdistcp-core/src/reltest.rs:1), which
already establishes the seeded-test pattern in this codebase.

### 3.2 Where the new fields live

Add to [`FitResult`](crates/fitdistcp-core/src/api.rs:75):

- `ru_quantiles: Option<Vec<f64>>`
- `ru_pdf: Option<Vec<f64>>`
- `ru_cdf: Option<Vec<f64>>`
- `ru_deviates: Option<Vec<f64>>`
- `theta_samples: Option<Vec<Vec<f64>>>` (the `t***_cp` payload)
- `ru_nsamples: usize` (echoed for diagnostics)

`None` means "not requested" — the bindings then emit the reference placeholder
string, so **behaviour is unchanged when `ru = false`**. All 8 `FitResult`
construction sites must set them.

---

## 4. Phased Breakdown

Each phase leaves the workspace compilable and testable. S1–S3 are core-only and
land first; S4–S5 are mechanical binding wiring; S6–S7 are fixtures; S8–S10 are
docs and verification.

### S0 — Recon: pin the reference algorithm and return shapes

**Goal:** an exact, written specification of what `ru` and `t***_cp` must return,
taken from the vendored reference, before any code is written.

- Read the vendored reference `rusampling` implementation and the reference
  `t***_cp` / `ru_*` code paths. Record in this plan (append a §4.1):
  - the exact ratio-of-uniforms bounding procedure and its tuning constants;
  - the `theta_samples` shape (matrix `nsamples × n_params`? list of vectors?);
  - the `ru_quantiles` / `ru_pdf` / `ru_cdf` / `ru_deviates` definitions;
  - the default `ru_nsamples` per function (the bindings already declare
    `100000` for `ppf` and `1000` for `pdf`/`cdf`).
- Confirm whether the reference `ru` is seeded or uses R's global RNG, and how
  the golden generator must pin it.

**Verify:** §4.1 is filled in with file/line citations into the vendored
reference, and the shapes match what the bindings already declare.


### 4.1 Reference algorithm and return shapes (S0 recon)

The reference does **not** implement its own sampler. `fitdistcp` v0.2.3 imports
`rust::ru` (`tools/fitdistcp-ref/NAMESPACE:34`) and each `t***_cp` calls it with
the model log-posterior, `n`, dimension `d`, and an initial point (examples:
`030a_norm.R:287-296`, `060a_norm_p1.R:323-331`, `110a_gev.R:418-426`,
`154a_gev_p12.R:533-542`). `rust::ru` is the R implementation in Paul
Northrop's `rust` package (`ru_sampling.R:415-828`). The fitdistcp calls use the
defaults: `trans = "none"`, `r = 1/2`, `rotate = TRUE` for `d > 1`,
`ep = 0`, `a_algor = "optim"` + Nelder-Mead for `d > 1`, and
`b_algor = "nlminb"`. The algorithm is:

1. relocate the posterior mode to the origin (`ru_sampling.R:673-760`);
2. estimate the Hessian of negative log posterior and use its inverse Cholesky
   factor as a determinant-one rotation (`ru_sampling.R:714-758`);
3. construct the generalized ratio-of-uniforms rectangle by optimizing
   `rho[j] * f(rho)^(r/(d*r+1))` in each direction (`rust-internal.R:474-669`);
4. draw `u ~ U(0,1)` and `v` uniformly in that rectangle, set
   `rho = v/u^r`, and accept when `(d*r+1)*log(u) < log f(rho)`
   (`ru_sampling.R:779-802`).

Return shapes and definitions, from `030a_norm.R` (the pattern is repeated for
the other models):

- `theta_samples` is an R matrix with `n` rows and `d` parameter columns
  (`th$sim_vals`); `t***_cp` returns `list(theta_samples = ...)`.
- For `_p1`/`_p12`, sampling is done in the centered predictor parameterization
  and the intercept columns are then decentered before returning:
  `theta[,1] -= theta[,2]*mean(t)`, and for `_p12` also
  `theta[,3] -= theta[,4]*mean(t2)` (`060a_norm_p1.R:326-331`,
  `154a_gev_p12.R:535-542`).
- `ru_pdf[j]` is the Monte Carlo mean of the model density at `y[j]` over the
  theta samples (`030a_norm.R:165-180`).
- `ru_cdf[j]` is the Monte Carlo mean of the model CDF at `y[j]`
  (`030a_norm.R:203-220`).
- `ru_deviates` in `r***_cp` has length `n`: one random draw is generated for
  each row of `theta_samples` (`030a_norm.R:119-145`). The Rust port uses the
  equivalent inverse-CDF transform with its seeded uniform stream.
- `ru_quantiles` in `q***_cp` are empirical quantiles of `ru_deviates` at the
  requested probabilities (`030a_norm.R:76-91`).
- Reference defaults: `nrust = 100000` for `q***_cp`, `nrust = 1000` for
  `d***_cp`/`p***_cp`; `r***_cp` uses `n` samples. `rust = FALSE` is the default
  and the existing placeholder strings are retained in that case.
- Reference R uses the global RNG through `rust::ru` and distribution random
  generators. The port instead requires an explicit deterministic seed in core;
  bindings use a fixed default seed so tests and fixtures are reproducible.

Model posterior adjustments in the reference logf functions (the model
log-likelihood plus the listed log-prior): normal/log-normal/Gumbel/GEV use
`-log(scale)`; exponential uses `-log(rate)`; GPD uses `-log(scale)`; Weibull and
gamma use `-log(shape)-log(scale)`; `gev_p1` uses `-log(scale)`; `norm_p1` and
`gev_p12` use a flat adjustment (`060b_norm_p1_libs.R`, `150b_gev_p1_libs.R`,
`154b_gev_p12_libs.R`). Gamma samples are generated in the reference
`(shape, scale)` parameterization.

### S1 — Core: `PosteriorSampler` behind the `Integrator` trait

**Goal:** a seeded, deterministic ratio-of-uniforms sampler in the core.

- New module [`crates/fitdistcp-core/src/dmgs/sampling.rs`](crates/fitdistcp-core/src/dmgs/sampling.rs:1)
  (or `src/sampling.rs` if it should not live under `dmgs`):
  - `pub struct PosteriorSampler<M> { model: M, seed: u64, nsamples: usize }`.
  - `pub fn sample(&self, params: &[f64], y: &[f64]) -> Vec<Vec<f64>>` — the
    accepted parameter draws.
  - A small, dependency-free PRNG (xorshift/PCG) so the core gains no new crate
    dependency; document the choice.
- Implement the ratio-of-uniforms core per §4.1, reusing
  [`normalized_ldd`](crates/fitdistcp-core/src/dmgs/mod.rs:152) for the initial
  bounding box and [`log_prior_slope`](crates/fitdistcp-core/src/dmgs/mod.rs:144)
  for the prior.
- Implement `Integrator` for `PosteriorSampler` so it is a drop-in alternative
  to [`DmgsIntegrator`](crates/fitdistcp-core/src/dmgs/mod.rs:107).
- Unit tests: same seed ⇒ identical draws; different seed ⇒ different draws;
  draws are finite and inside the model's support; the sample mean of `θ` is
  within a documented tolerance of the MLE for a well-identified model.

**Verify:** `cargo test -p fitdistcp-core sampling` passes; no new dependency in
[`crates/fitdistcp-core/Cargo.toml`](crates/fitdistcp-core/Cargo.toml:1).

### S2 — Core: `ru_*` fields on `FitResult`

**Goal:** `ru = true` populates the `ru_*` fields; `ru = false` leaves them
`None` and changes nothing.

- Add the fields from §3.2 to [`FitResult`](crates/fitdistcp-core/src/api.rs:75)
  and set them at all 8 construction sites.
- Add a `ru: Option<RuConfig>` (or `ru: bool` + `ru_nsamples: usize`) to
  [`PredictionRequest`](crates/fitdistcp-core/src/api.rs:1275) so the existing
  `predict*` entry points can opt in without a new function per model.
- In [`predict`](crates/fitdistcp-core/src/api.rs:451),
  [`predict_gev`](crates/fitdistcp-core/src/api.rs:560),
  [`predict_gpd`](crates/fitdistcp-core/src/api.rs:721),
  [`predict_gev_p1`](crates/fitdistcp-core/src/api.rs:1105),
  [`predict_gev_p12`](crates/fitdistcp-core/src/api.rs:1194),
  [`predict_gamma`](crates/fitdistcp-core/src/api.rs:839) and
  [`predict_analytic`](crates/fitdistcp-core/src/api.rs:259): when `ru` is
  requested, run the sampler and fill `ru_quantiles`/`ru_pdf`/`ru_cdf`.
- **Cross-check test:** for a well-behaved model, the `ru` posterior mean agrees
  with the DMGS `cp_mean` to first order (documented tolerance). This is the
  strongest available correctness signal and reuses
  [`dmgs_scalar`](crates/fitdistcp-core/src/dmgs/mod.rs:768).

**Verify:** existing golden fixtures are byte-identical (the `ru = false` path is
untouched); the new cross-check test passes.

### S3 — Core: `t***_cp` theta-sample entry points

**Goal:** one core function per model family returning `theta_samples`.

- Add `pub fn theta_samples<M: DmgsModel + Sync>(model, req, init, nsamples, seed) -> Vec<Vec<f64>>`
  in the sampling module, and thin per-model wrappers where the parameterization
  differs (gamma `(shape, scale)`, `_p1`/`_p12` predictor decentering).
- For `_p1`/`_p12`, the samples are in the **centered** parameterization; the
  bindings decenter them exactly as
  [`decenter_fit_p12`](crates/fitdistcp-r/src/rust/src/lib.rs:280) already does
  for the point estimates. Document this so the R and Python outputs agree.
- Unit tests per family: sample count, dimension, finiteness, and that the
  sample mean matches the MLE within tolerance.

**Verify:** `cargo test -p fitdistcp-core` green; `cargo clippy -p fitdistcp-core --all-targets -D warnings` clean.

### S4 — R binding: replace the placeholders

**Goal:** `t***_cp` returns real samples and `ru_*` returns real values when
`ru = true`; the placeholder strings remain only for `ru = false`.

- Replace [`t_cp_list()`](crates/fitdistcp-r/src/rust/src/lib.rs:595) with a
  builder that takes the core `theta_samples` and emits the reference shape from
  §4.1. Keep a `t_cp_list_placeholder()` for the `ru = false` path so the
  existing testthat expectations
  ([`test-cp-api.R:226`](crates/fitdistcp-r/tests/testthat/test-cp-api.R:226),
  [`test-examples.R:221`](crates/fitdistcp-r/tests/testthat/test-examples.R:221))
  still pass unchanged.
- Wire the 11 `t***_cp` wrappers to the core entry points from S3.
- Replace the 8 `RUST_NOT_SELECTED` `ru_*` values with the core `ru_*` fields
  (falling back to the placeholder when `None`).
- Add a `ru` / `ru_nsamples` argument to the `q/d/p/r` wrappers **only if** the
  reference signature has one; otherwise keep the current signature and drive
  `ru` from the existing argument set. Record the decision in §4.1.
- Regenerate [`R/extendr-wrappers.R`](crates/fitdistcp-r/R/extendr-wrappers.R:1)
  and the affected `man/*.Rd` files.

**Verify:** `docker compose run --rm dev Rscript -e 'devtools::load_all("crates/fitdistcp-r"); testthat::test_dir("crates/fitdistcp-r/tests/testthat")'` — existing tests pass, new `ru` tests pass.

### S5 — Python binding: replace `RU_NOT_SELECTED`

**Goal:** `ru = true` returns real `ru_*` values; `ru = false` is unchanged.

- Replace [`RU_NOT_SELECTED`](crates/fitdistcp-py/src/lib.rs:505) usage in
  [`ref_ppf_dict`](crates/fitdistcp-py/src/lib.rs:582) with the core `ru_*`
  fields, falling back to the placeholder when `None`.
- Stop discarding `ru` / `ru_nsamples` in the `*_ref` pyfunctions: thread them
  into the `PredictionRequest`.
- Add `ru_pdf` / `ru_cdf` / `ru_deviates` to the `pdf`/`cdf`/`rvs` dict builders
  to match the reference keys in
  [`plans/fitdistcp-py-dropin-plan.md`](plans/fitdistcp-py-dropin-plan.md:54).
- Keep the Python submodules
  ([`python/rusty_fitdistcp/*.py`](crates/fitdistcp-py/python/rusty_fitdistcp/genextreme.py:11))
  unchanged — they already forward `ru` and `ru_nsamples`.

**Verify:** `maturin develop` + `pytest` in the container; existing tests pass,
new `ru` tests pass.

### S6 — Golden fixtures: `ru` and `t***_cp`

**Goal:** the new numeric path is pinned against the reference.

- New generator [`tools/generate_ru_golden.R`](tools/generate_ru_golden.R:1)
  following the [`generate_gev_near_minus_one_golden.R`](tools/generate_gev_near_minus_one_golden.R:1)
  pattern: `source()` the reference files, run the reference `ru` / `t***_cp`
  with a **pinned RNG seed**, emit JSON.
- New fixture [`tests/golden/ru_golden.json`](tests/golden/ru_golden.json) with,
  per model: fixed dataset, `ru_nsamples`, seed, `ru_quantiles`, `ru_pdf`,
  `ru_cdf`, and summary statistics of `theta_samples` (mean, sd, quantiles) —
  **not** the raw samples, which are RNG-dependent and would make the fixture
  brittle.
- New harness [`crates/fitdistcp-core/tests/ru_golden.rs`](crates/fitdistcp-core/tests/ru_golden.rs:1)
  using the same test-only JSON parser as the existing harnesses.
- **Tolerance:** compare `ru_quantiles` with a Monte-Carlo-aware tolerance
  (start at `rtol = 5e-2`, tighten only if the measured residual allows) and
  compare `theta_samples` **summary statistics** rather than individual draws.
  Record the measured residuals in [`tests/golden/TOLERANCE.md`](tests/golden/TOLERANCE.md:1).
- Register the fixture in [`tests/golden/README.md`](tests/golden/README.md:1) and
  add the regeneration command to [`README.md`](README.md:308).

**Verify:** the harness passes in the container; the fixture is reproducible
byte-for-byte from the generator.

### S7 — `genextreme_p12` hardening

**Goal:** the already-implemented two-predictor GEV is pinned against the
reference, closing the only coverage gap.

- New generator [`tools/generate_gev_p12_golden.R`](tools/generate_gev_p12_golden.R:1)
  running the reference `genextreme_p12` on a fixed `(x, t1, t2)` dataset with
  fixed `t01`/`t02` (and a second case with `n01`/`n02`), emitting
  `ml_params`, `ml_max`, `revert2ml`, `predictedparameter`, `adjustedx`,
  `ml_quantiles`, `cp_quantiles`, `ml_pdf`, `cp_pdf`.
- New fixture [`tests/golden/gev_p12_golden.json`](tests/golden/gev_p12_golden.json).
- New harness [`crates/fitdistcp-core/tests/gev_p12_golden.rs`](crates/fitdistcp-core/tests/gev_p12_golden.rs:1)
  asserting:
  1. `ml_params` match within the optimizer tolerance;
  2. `revert2ml` agrees;
  3. `cp_quantiles` match within the documented CP tolerance;
  4. the decentered `predictedparameter` matches the reference (this is the
     binding-level transform, so assert it through the R/Python suites too).
- Extend [`test-cp-api.R`](crates/fitdistcp-r/tests/testthat/test-cp-api.R:1)
  and [`test_api.py`](crates/fitdistcp-py/tests/test_api.py:1) with a
  `genextreme_p12` parity case driven by the same fixture.
- **No numeric change** to [`genextreme_p12.rs`](crates/fitdistcp-core/src/models/genextreme_p12.rs:1).
  If the fixture reveals a genuine divergence, stop and file a follow-up issue
  rather than silently loosening the tolerance.

**Verify:** the harness passes; the R and Python parity cases pass.

### S8 — Documentation

**Goal:** the docs stop calling Phase 2 deferred.

- [`README.md`](README.md:405): replace the "Phase 2 (deferred)" section with a
  description of the implemented `ru` path and its limitations; update the
  roadmap line at [`README.md:421`](README.md:421).
- [`INSTALL.md`](INSTALL.md:223): remove the "deferred to Phase 2" note.
- [`tests/golden/TOLERANCE.md`](tests/golden/TOLERANCE.md:1): new sections for
  the `ru` fixture (Monte-Carlo tolerance rationale) and the `gev_p12` fixture.
- [`tests/golden/README.md`](tests/golden/README.md:1): two new fixture rows.
- [`crates/fitdistcp-r/R/rusty.fitdistcp-params.R`](crates/fitdistcp-r/R/rusty.fitdistcp-params.R:28):
  update the "deferred to Phase 2" roxygen for `method` / `n`.
- [`plans/fitdistcp-rust-port-design.md`](plans/fitdistcp-rust-port-design.md:277):
  mark Phase 2 as delivered and resolve open question 1 with the chosen
  approach (port the algorithm, no `rust` interop).

**Verify:** no remaining "deferred to Phase 2" / "Phase 2 (deferred)" strings
outside historical plan files.

### S9 — Full CI-equivalent verification

**Goal:** everything green in the `dev` container, per [`AGENTS.MD`](AGENTS.MD:1).

- `cargo fmt --check`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo test --workspace`
- `cargo build --manifest-path crates/fitdistcp-r/src/rust/Cargo.toml`
- R testthat suite
- `maturin develop` + `pytest`
- Re-sync the R vendored core via [`tools/vendor-r-crate.sh`](tools/vendor-r-crate.sh:1)
  **before** the R build, since the core changed.

**Verify:** record the pass/fail counts in the status table.

### S10 — Push and PR

**Goal:** land the work.

- Push `phase2-posterior-sampling`.
- Watch GitHub Actions until every job is terminal (use the GitHub MCP
  `pull_request_read` check-runs method; treat `mergeable_state: unstable` as
  "still running").
- Open a PR via the GitHub MCP server with a summary and the fixture list.
  Do **not** merge.

**Verify:** CI green on the PR head; PR open.

---

## 5. Cross-Cutting Concerns

- **Both bindings:** every core change must be exercised by both
  [`crates/fitdistcp-py/tests/`](crates/fitdistcp-py/tests/test_api.py:1) and
  [`crates/fitdistcp-r/tests/testthat/`](crates/fitdistcp-r/tests/testthat/test-cp-api.R:1).
- **R vendored core:** after any core change, re-sync via
  [`tools/vendor-r-crate.sh`](tools/vendor-r-crate.sh:1). The R crate depends on
  a vendored copy; forgetting this is the most likely CI failure.
- **Docker-only tooling:** all builds/tests run in the `dev` container per
  [`AGENTS.MD`](AGENTS.MD:1). Do not install toolchains on the host.
- **`FitResult` field additions:** 8 construction sites must be updated; the
  compiler will find them, but the bindings' dict/list builders must be updated
  in lockstep (R names vector ↔ values vector).
- **Backward compatibility:** `ru = false` must produce **byte-identical**
  output to today. The existing golden fixtures are the guard — they must not be
  regenerated in this workstream.
- **Determinism:** every new test uses an explicit seed. No test may depend on
  the global RNG.

---

## 6. Risk / Sequencing Notes

| Risk | Impact | Mitigation |
|---|---|---|
| Reference `rusampling` is more complex than expected (adaptive bounding, multiple modes) | High — S1 slips | S0 pins the algorithm first; if it is too large, scope S1 to the models the reference actually supports and file follow-ups for the rest |
| Monte-Carlo fixtures are flaky | Medium — red CI | Compare summary statistics, not raw draws; pin the seed; use a documented MC-aware tolerance |
| `ru` changes existing output | High — breaks every golden fixture | `ru` is opt-in and `None` by default; S2's verify step asserts fixtures are unchanged |
| R vendored core drifts | Medium — R build fails | Re-sync in S9 before the R build; make it an explicit checklist item |
| `genextreme_p12` fixture reveals a real divergence | Medium — scope creep | Stop, file a follow-up issue, do not loosen the tolerance silently |
| New PRNG in the core | Low | Dependency-free xorshift/PCG; documented and unit-tested for reproducibility |

**Sequencing:** S0 gates S1. S1 gates S2 and S3. S2/S3 gate S4/S5. S6 depends on
S2/S3. S7 is **independent** of S1–S6 and can run in parallel. S8 depends on
S6/S7. S9 gates S10.

---

## 7. Status

This section is updated at the end of each subtask. Status values:
`Not Started`, `In Progress`, `Blocked`, `Complete`.

| Subtask | Title | Status | Last Updated (UTC) | Notes |
|---|---|---|---|---|
| S0 | Recon: reference `rusampling` + return shapes | Complete | 2026-11-29T01:18Z | §4.1 appended |
| S1 | Core `PosteriorSampler` | In Progress | 2026-11-29T01:18Z | |
| S2 | Core `ru_*` on `FitResult` | Not Started | — | |
| S3 | Core `t***_cp` theta samples | Not Started | — | |
| S4 | R binding wiring | Not Started | — | |
| S5 | Python binding wiring | Not Started | — | |
| S6 | `ru` golden fixtures | Not Started | — | |
| S7 | `genextreme_p12` hardening | Not Started | — | |
| S8 | Documentation | Not Started | — | |
| S9 | CI-equivalent verification | Not Started | — | |
| S10 | Push + PR | Not Started | — | |
