# rusty-fitdistcp — Rust Port

[![CI](https://github.com/vdog/rusty-fitdistcp/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/vdog/rusty-fitdistcp/actions/workflows/ci.yml)
[![Release](https://github.com/vdog/rusty-fitdistcp/actions/workflows/release.yml/badge.svg?branch=main)](https://github.com/vdog/rusty-fitdistcp/actions/workflows/release.yml)

A Rust reimplementation of the R/Python package `fitdistcp` (calibrating prior
prediction), with thin R (extendr) and Python (PyO3) bindings over one shared,
binding-agnostic numerics core.

`fitdistcp` calibrates a prior prediction by correcting an MLE-based predictive
density with a DMGS asymptotic-expansion bias term, producing a **calibrated
prior (CP)** predictive density and quantiles. This port provides the same
`d/p/q/r` + `t***_cp` (R) and `pdf/cdf/ppf/rvs` (Python) surface, backed by a
single Rust core so both bindings return identical numerics.

See [`plans/fitdistcp-rust-port-design.md`](plans/fitdistcp-rust-port-design.md)
for the full design and phased plan.

## Status: Phases 1 and 2 complete; R-package parity in progress

Phase 1 (the standard DMGS asymptotic-expansion integration path) is
**implemented, tested, benchmarked, and packaged**. All quality gates are green:

- **Core numerics** — special functions, MLE fitting, analytic-first
  derivatives, DMGS expansion, and 11 models are implemented in
  `fitdistcp-core`.
- **Bindings** — R (58 exported functions) and Python (submodule API, a drop-in
  replacement for the reference `fitdistcp` v0.0.4 Python package) are complete,
  with predictor handling for `norm_p1`, `genextreme_p1`, and `genextreme_p12`.
- **Tests** — 144 core unit tests + 17 golden/integration tests + 141 R testthat
  assertions + 109 Python pytest tests (1 skipped), all passing.
- **Quality gates** — `cargo clippy --workspace --all-targets -- -D warnings`
  and `cargo fmt --check` are clean.
- **Packaging** — `R CMD build`/`INSTALL`/`check` succeeds (1 WARNING + 1 NOTE,
  both inherent to Rust-backed R packages); `maturin build` produces a working
  wheel. Release artifacts are distributed via GitHub releases only.

**Phase 2 (posterior sampling) is implemented** — deterministic, seeded ratio-of-uniforms sampling populates the `ru_*` predictive fields and the R `t***_cp` posterior-sample matrices while preserving byte-identical output when `ru` / `rust` is false.

**The 11 implemented families are complete, but the rest of the reference R
package is not yet ported.** WAIC and the leave-one-out log scores exist in the
core ([`waic.rs`](crates/fitdistcp-core/src/waic.rs:1),
[`logscores.rs`](crates/fitdistcp-core/src/logscores.rs:1)) but the bindings
still return the reference placeholder strings; 26 model families, the optional
outputs (bootstrap, PWM, custom prior, extramodels), model selection,
the remaining plotting, and the example data are still outstanding. See the
[Roadmap](#roadmap) and
[`plans/remaining-r-port-roadmap.md`](plans/remaining-r-port-roadmap.md).

## Repository layout

```
fitdistcp/
├── Cargo.toml                       # workspace manifest
├── rust-toolchain.toml              # pinned Rust 1.85.0
├── Dockerfile                       # Ubuntu + Rust + R + Python toolchains
├── docker-compose.yml               # dev wrapper + cache volumes
├── .devcontainer/                   # VS Code devcontainer
├── crates/
│   ├── fitdistcp-core/              # binding-agnostic numerics (no extendr/pyo3)
│   │   ├── src/
│   │   │   ├── special/             # ln_gamma, gamma, digamma, trigamma, tetragamma,
│   │   │   │                        #   ln_beta, erf, erfc, Student-t helpers
│   │   │   ├── models/              # 11 models + Derivatives trait + numerical fallback
│   │   │   ├── mle/                 # BFGS primary + Newton fallback, SEs, AIC, small-n flag
│   │   │   ├── dmgs/                # DMGS expansion + Haar-prior terms + bias correction
│   │   │   │                        #   + posterior sampling (sampling.rs)
│   │   │   ├── waic.rs              # WAIC (make_waic); not yet wired to the bindings
│   │   │   ├── logscores.rs         # leave-one-out log scores; not yet wired
│   │   │   ├── reltest.rs           # 8-model reliability test (Python); the full R `reltest` is in crates/fitdistcp-r/R/
│   │   │   └── api.rs               # shared binding-agnostic structs + entry points
│   │   ├── benches/                 # Criterion benchmarks + baselines + HOT_LOOPS.md
│   │   └── tests/                   # golden/integration harnesses
│   ├── fitdistcp-r/                 # extendr binding (R package)
│   │   ├── R/extendr-wrappers.R     # auto-generated wrappers
│   │   ├── man/                     # 58 generated .Rd pages
│   │   ├── NAMESPACE, DESCRIPTION   # R package metadata
│   │   └── configure, configure.win # vendored-crate build hooks
│   └── fitdistcp-py/                # PyO3 binding (maturin)
│       ├── src/lib.rs               # private extension module (rusty_fitdistcp._fitdistcp)
│       ├── python/rusty_fitdistcp/  # public submodule API (norm, genextreme, ...)
│       ├── tests/                   # pytest suite (drop-in compat, golden, examples)
│       └── pyproject.toml           # maturin + cibuildwheel config
├── tests/golden/                    # committed golden fixtures + tolerance policy
│   ├── mle_golden.json
│   ├── cp_golden.json
│   ├── analytic_cp_golden.json
│   ├── gev_negshape_golden.json
│   ├── gev_smalln_golden.json
│   ├── gev_tail_golden.json
│   ├── gev_degenerate_golden.json
│   ├── gev_huge_finite_golden.json
│   ├── gev_monotone_golden.json
│   ├── gev_near_minus_one_golden.json
│   ├── gev_p12_golden.json
│   ├── gpd_dollar_golden.json
│   ├── gpd_smalln_golden.json
│   ├── gpd_smalln_negshape_golden.json
│   ├── ru_golden.json
│   ├── short_record_golden.json
│   ├── w11_cp_golden.json
│   ├── TOLERANCE.md
│   └── README.md
├── tools/                           # fixture generators + vendoring helpers
│   ├── generate_*.R                 # one generator per fixture (see below)
│   ├── diag_*.R                     # diagnostic scripts
│   ├── bench/                       # cross-language benchmark harnesses
│   ├── fitdistcp-ref/               # vendored reference R package (read-only)
│   ├── fitdistcp-py-ref/            # vendored reference Python package (read-only)
│   └── vendor-r-crate.sh
└── .github/workflows/               # ci.yml + release.yml
```

## Implemented API surface

### Models (11)

`norm`, `norm_p1`, `genextreme` (GEV), `genextreme_p1`, `genextreme_p12`,
`genpareto` (GPD), `gumbel`, `lnorm`, `weibull`, `gamma`, `expon`.

`norm_p1`, `genextreme_p1`, and `genextreme_p12` are the predictor variants
(handling `t`, `t0`, `n0`, and for `_p12` the `t1`/`t2` pair).

### R binding (`crates/fitdistcp-r`) — 58 exported functions

For each of the 11 models, the `d/p/q/r` family plus the `t***_cp` calibrated
prior entry point:

- `dnorm_cp`, `pnorm_cp`, `qnorm_cp`, `rnorm_cp`, `tnorm_cp`
- `dnorm_p1_cp`, `pnorm_p1_cp`, `qnorm_p1_cp`, `rnorm_p1_cp`, `tnorm_p1_cp`
- `dgev_cp`, `pgev_cp`, `qgev_cp`, `rgev_cp`, `tgev_cp`
- `dgev_p1_cp`, `pgev_p1_cp`, `qgev_p1_cp`, `rgev_p1_cp`, `tgev_p1_cp`
- `dgev_p12_cp`, `pgev_p12_cp`, `qgev_p12_cp`, `rgev_p12_cp`, `tgev_p12_cp`
- `dgpd_k1_cp`, `pgpd_k1_cp`, `qgpd_k1_cp`, `rgpd_k1_cp`, `tgpd_k1_cp`
- `dgumbel_cp`, `pgumbel_cp`, `qgumbel_cp`, `rgumbel_cp`, `tgumbel_cp`
- `dlnorm_cp`, `plnorm_cp`, `qlnorm_cp`, `rlnorm_cp`, `tlnorm_cp`
- `dweibull_cp`, `pweibull_cp`, `qweibull_cp`, `rweibull_cp`, `tweibull_cp`
- `dgamma_cp`, `pgamma_cp`, `qgamma_cp`, `rgamma_cp`, `tgamma_cp`
- `dexp_cp`, `pexp_cp`, `qexp_cp`, `rexp_cp`, `texp_cp`

Plus the shared helpers `core_version`, `add_vectors`, `sum_values`,
`fitdistcp_params`. The package uses the `rextendr` layout; `NAMESPACE` and 58
man pages are generated, and `DESCRIPTION` is finalized for CRAN.

### Python binding (`crates/fitdistcp-py`) — drop-in submodule API

The Python binding is a **drop-in replacement** for the reference `fitdistcp`
v0.0.4 Python package (vendored read-only at
[`tools/fitdistcp-py-ref/`](tools/fitdistcp-py-ref/fitdistcp/__init__.py:1)). The
compiled extension module is private (`rusty_fitdistcp._fitdistcp`); the public surface
is the **submodule API**, mirroring the reference:

```python
import rusty_fitdistcp

rusty_fitdistcp.norm.ppf([1.0, 2.0, 3.0], p=[0.1, 0.5, 0.9])
rusty_fitdistcp.genextreme.ppf(x, p=0.5)
rusty_fitdistcp.genpareto.pdf(x, y)
rusty_fitdistcp.reltest(x)
```

Each submodule (`norm`, `genextreme`, `genextreme_p1`, `genextreme_p12`,
`genpareto`, `expon`, `gamma`, `gumbel`, `lnorm`, `weibull`, `reltest`) exposes
`ppf` / `pdf` / `cdf` / `rvs` (and `reltest` where applicable) with the
reference signatures, defaults, and return-dict keys.

The previous **flat API** (`rusty_fitdistcp.ppf_norm`, `rusty_fitdistcp.pdf_gev`, ...) is
retained as **deprecated aliases**: accessing a flat name emits a
`DeprecationWarning` (module-level `__getattr__`) and forwards to the
corresponding submodule function.

Built with PyO3 + maturin; `cibuildwheel` configuration lives in
[`pyproject.toml`](crates/fitdistcp-py/pyproject.toml).

### Shared core API (`crates/fitdistcp-core/src/api.rs`)

Binding-agnostic structs and entry points used by both bindings:
`FitResult`, `MleFit`, `PredictionRequest`, `Convergence`, plus `predict`,
`predict_analytic`, `predict_gev`, `predict_gpd`, `predict_gamma`,
`predict_norm_p1`, `predict_gev_p1`, and `predict_gev_p12`.

## Prerequisites

Only **Docker** (or Podman). No Rust, R, or Python installs are required on the
host — the container is the single source of truth for all toolchains.

The image is based on **Ubuntu** and pins **Rust 1.85.0** (via
`rust-toolchain.toml`), **R** (CRAN apt repo), and the system **Python** (with
PyO3 / numpy versions that support it), plus `maturin`, `pytest`, and
`cibuildwheel`.

## Quick start

```sh
# Build the image once.
docker compose build

# Interactive shell with the workspace bind-mounted.
docker compose run --rm dev bash
```

### Rust core: build, test, lint

```sh
docker compose run --rm dev cargo build --workspace
docker compose run --rm dev cargo test --workspace
docker compose run --rm dev cargo clippy --workspace --all-targets -- -D warnings
docker compose run --rm dev cargo fmt --check
```

### R binding: testthat

The R package's `Cargo.toml` is a member of the top-level Cargo workspace, so
`devtools::load_all()` is the supported path (rather than `R CMD INSTALL`):

```sh
docker compose run --rm dev bash -lc \
  "cd crates/fitdistcp-r && R -e \"devtools::load_all(quiet=TRUE); testthat::test_dir('tests/testthat')\""
```

### Python binding: maturin develop + pytest

```sh
docker compose run --rm dev bash -lc \
  "cd crates/fitdistcp-py && python3 -m venv .venv && . .venv/bin/activate \
   && pip install --quiet numpy pytest && maturin develop --quiet && pytest"
```

## Installation

Full instructions — including end-user installs from GitHub release artifacts and
the dev-container workflow — live in [`INSTALL.md`](INSTALL.md:1). The short
version:

### Python (drop-in for the reference `fitdistcp` v0.0.4)

```sh
# End user: install a wheel (or sdist) from a GitHub release.
pip install ./rusty_fitdistcp-0.0.4-cp312-cp312-manylinux_2_17_x86_64.whl

# Dev container: build the extension from source and run the suite.
docker compose run --rm dev bash -lc \
  "cd crates/fitdistcp-py && python3 -m venv .venv && . .venv/bin/activate \
   && pip install --quiet numpy pytest && maturin develop --quiet && pytest"
```

```python
import rusty_fitdistcp
rusty_fitdistcp.norm.ppf([1.0, 2.0, 3.0], p=[0.1, 0.5, 0.9])
```

### R (drop-in for the reference R `fitdistcp` API)

```sh
# End user: install the source tarball from a GitHub release.
# Requires R >= 4.0 and a Rust toolchain (cargo + rustc >= 1.85) on PATH.
R CMD INSTALL rusty.fitdistcp_0.1.0.tar.gz

# Dev container: load the package and run the testthat suite.
docker compose run --rm dev bash -lc \
  "cd crates/fitdistcp-r && R -e \"devtools::load_all(quiet=TRUE); testthat::test_dir('tests/testthat')\""
```

```r
library(rusty.fitdistcp)
qnorm_cp(c(0.1, 0.5, 0.9), x = c(-1, 0, 1))
```

Artifacts are distributed via **GitHub releases only** — there is no PyPI or
CRAN publishing step.

## Benchmarks

Criterion benchmarks live under
[`crates/fitdistcp-core/benches/`](crates/fitdistcp-core/benches/) —
`derivatives`, `dmgs_expansion`, and `mle_fitting` — with committed baselines
(`*_baseline.txt`) and a hand-off note in
[`HOT_LOOPS.md`](crates/fitdistcp-core/benches/HOT_LOOPS.md).

```sh
docker compose run --rm dev cargo bench -p fitdistcp-core --bench derivatives
docker compose run --rm dev cargo bench -p fitdistcp-core --bench dmgs_expansion
docker compose run --rm dev cargo bench -p fitdistcp-core --bench mle_fitting
```

Performance optimizations have been applied (up to **16×** on mixed
derivatives, **2.1×** on gamma/GEV quantiles) with no tolerance regression; the
before/after numbers are recorded in `HOT_LOOPS.md`.

A cross-language execution-time comparison of the Rust port vs the reference R
package vs the Python module is committed in
[`crates/fitdistcp-core/benches/perf_comparison_results.md`](crates/fitdistcp-core/benches/perf_comparison_results.md)
(with a machine-readable
[`perf_comparison_results.csv`](crates/fitdistcp-core/benches/perf_comparison_results.csv));
the workload and methodology are defined in
[`PERF_COMPARISON.md`](crates/fitdistcp-core/benches/PERF_COMPARISON.md).
Regenerate it with [`tools/run-perf-comparison.sh`](tools/run-perf-comparison.sh).

The Python bench harness [`tools/bench/bench_ref_py.py`](tools/bench/bench_ref_py.py:1)
supports `--impl {ref,rust}` (or the `BENCH_IMPL` environment variable): `ref`
benchmarks the vendored reference package (`implementation = "py_module"`) and
`rust` benchmarks the drop-in binding (`implementation = "rust_binding"`).

## Golden fixtures & tolerance policy

The committed fixtures in [`tests/golden/`](tests/golden/) are generated from
the reference **`fitdistcp` v0.2.3** R package and loaded by the test harnesses
from disk (no network or reference package needed at test time). The tolerance
policy is the single source of truth in
[`tests/golden/TOLERANCE.md`](tests/golden/TOLERANCE.md); see
[`tests/golden/README.md`](tests/golden/README.md) for the fixture inventory.

### Regenerating the fixtures

All generation runs inside the Docker dev container (no host R toolchain
required):

```sh
# 1. Build the dev image (once).
docker compose build

# 2. Clone the reference package at the pinned version (once).
docker compose run --rm dev bash -lc \
  'git clone --depth 1 --branch v0.2.3 \
     https://github.com/stephenjewson/fitdistcp.git tools/fitdistcp-ref'

# 3. Regenerate each fixture (order is independent).
docker compose run --rm dev Rscript tools/generate_golden.R
docker compose run --rm dev Rscript tools/generate_cp_golden.R
docker compose run --rm dev Rscript tools/generate_analytic_cp_golden.R
docker compose run --rm dev Rscript tools/generate_gev_negshape_golden.R
docker compose run --rm dev Rscript tools/generate_w11_cp_golden.R
docker compose run --rm dev Rscript tools/generate_gpd_dollar_golden.R
docker compose run --rm dev Rscript tools/generate_gev_smalln_golden.R
docker compose run --rm dev Rscript tools/generate_gev_tail_golden.R
docker compose run --rm dev Rscript tools/generate_gev_degenerate_golden.R
docker compose run --rm dev Rscript tools/generate_gev_huge_finite_golden.R
docker compose run --rm dev Rscript tools/generate_gev_monotone_golden.R
docker compose run --rm dev Rscript tools/generate_gev_near_minus_one_golden.R
docker compose run --rm dev Rscript tools/generate_gpd_smalln_golden.R
docker compose run --rm dev Rscript tools/generate_gpd_smalln_negshape_golden.R
docker compose run --rm dev Rscript tools/generate_ru_golden.R
docker compose run --rm dev Rscript tools/generate_short_record_golden.R
docker compose run --rm dev Rscript tools/generate_gev_p12_golden.R

# 4. Confirm the suite still passes at the documented tolerances.
docker compose run --rm dev cargo test --workspace
```

The generators `source()` the reference package's own routines and embed fixed
datasets, so the fixtures are reproducible byte-for-byte. Do **not** silently
loosen a tolerance; any intentional relaxation must be recorded in
`TOLERANCE.md` with its rationale.

## Continuous integration & packaging

CI lives in [`.github/workflows/ci.yml`](.github/workflows/ci.yml) and **reuses
the same Docker image as local development** — the runner only needs Docker, and
every job runs the exact commands verified locally via
`docker compose run --rm dev ...`. This keeps CI and local runs identical.

Jobs:

- **`build-image`** — builds the dev image from `Dockerfile` (Buildx + GHA layer
  cache) and uploads it as an artifact so the test jobs reuse it instead of
  rebuilding.
- **`rust`** (matrix: `pinned` = 1.85.0 from `rust-toolchain.toml`, `stable`) —
  `cargo build --workspace`, `cargo test --workspace`,
  `cargo clippy --workspace --all-targets -- -D warnings`, `cargo fmt --check`,
  and `cargo bench --workspace --no-run` (bench compile check).
- **`r`** — the testthat suite via the documented `devtools::load_all()` +
  `testthat::test_dir()` workflow.
- **`python`** — `maturin develop` + `pytest` in a venv.

Triggered on every `push` and `pull_request`.

[`.github/workflows/release.yml`](.github/workflows/release.yml) handles
packaging: the R source tarball, `cibuildwheel` wheels, and the Python sdist are
attached to the GitHub release (tag pushes only). There is no PyPI or CRAN
publishing step.

### Packaging status

- **R:** `R CMD build` / `INSTALL` / `check` succeeds with **1 WARNING + 1
  NOTE**, both inherent to Rust-backed R packages. Rust crates are vendored for
  standalone builds via [`tools/vendor-r-crate.sh`](tools/vendor-r-crate.sh),
  with `configure` / `configure.win` build hooks.
- **Python:** `maturin build` produces a working wheel.

## Known differences / limitations

These are deliberate, documented differences from the reference package, not
bugs:

- **Gamma DMGS is parameterization-dependent.** The reference uses
  `(shape, scale)`; the Rust port fits in `(shape, rate)` and converts to
  `(shape, scale)` at the boundary before running the DMGS expansion, because
  the first-order truncation is not invariant under nonlinear
  reparameterization. Results agree after the parameterization is accounted for.
- **GEV third derivatives remain numerical.** The reference's `gev_logfddd` is a
  ~180-line machine-generated expression, impractical to transcribe; the port
  uses the numerical fallback behind the `Derivatives` trait.
- **Small-n handling.** DMGS degrades below `n ≈ 10`; the port flags small-n
  results rather than silently degrading, and the golden tolerance is relaxed
  for `n < 10` (see `TOLERANCE.md`).
- **GEV CP quantiles are not clamped (Issue 2 re-check, item A).** The reference
  `qgev_cp` never caps its CP quantiles at the ML upper endpoint `ml_max`; the
  port now matches it. (An earlier Phase 4 clamp biased the 1-in-1000 return
  level low.) The monotonicity guard is retained — see below.
- **Degenerate GEV fits return `NaN` + a `degenerate_fit` flag (item B).** On
  ~10-point records the GEV likelihood has a spurious `scale -> 0` maximum. The
  reference returns huge finite CP quantiles there (up to `~2e11`); the port
  rejects the degenerate candidate and, if no valid candidate exists, returns
  `NaN` CP output with `degenerate_fit = true` (surfaced in both bindings). This
  is a deliberate, documented Rust-only divergence — strictly safer than the
  reference.
- **GPD near-−1 shapes revert to the ML curve (item C).** When the fitted GPD
  shape is `<= -0.98`, the DMGS `1/fhat` term blows up, so the port reverts the
  CP output to the ML output (the reference's `revert2ml` only fires at
  `|shape| >= 1`). This only affects the Rust multi-start, which can land just
  above −1 where the reference `optim` does not.
- **`_p1` / `_p12` models require exactly one of `t0` / `n0` (item E).** Both
  bindings now raise the reference error (`"Either t0 or n0 must be specified"` /
  `"Only one of t0 or n0 must be specified"`) instead of silently defaulting
  `t0 = 0`.
- **Monotonicity guard (Rust-only).** CP quantiles from `predict_gev` /
  `predict_gpd` are forced non-decreasing in `p` (given in any order); the
  `cp_monotone_clamped` flag reports whether the guard fired (see `TOLERANCE.md`
  §7).
- **`unsupported_record` levels have no meaning.** The flag is set for a GEV ML
  shape `>= 1`, for fewer than 8 non-zero points, and when the monotonicity
  guard flattened the whole CP curve to one value. The numbers returned with it
  (often astronomically large on records of 9 or fewer points) must not be used.
- **NaN predictor-GEV output is flagged.** A constant predictor makes the
  posterior improper; the reference errors, the port returns `NaN` CP output
  with `degenerate_fit = true`.
- **WAIC and log scores are not yet wired (Phase R1).** The core computes both
  ([`waic.rs`](crates/fitdistcp-core/src/waic.rs:1),
  [`logscores.rs`](crates/fitdistcp-core/src/logscores.rs:1)) but the bindings
  still return the reference placeholder strings. This is a scope boundary, not
  a numerics difference.
- **Python `reltest` covers 8 of the reference's 37 models.** The full
  `reltest` / `reltest2` (Phase R5) are R only.

The Python binding is a **drop-in replacement** for the reference `fitdistcp`
v0.0.4 Python package (submodule API), with the flat API retained as deprecated
aliases. It is a **second-class binding**: it gets the per-family
`pdf`/`cdf`/`ppf`/`rvs` surface and the diagnostics, but not the R-only
orchestration layers (`ms_*`, `reltest`/`reltest2`, plotting). See the
[Roadmap](#roadmap).

### Phase 2 posterior sampling

Phase 2 implements ratio-of-uniforms posterior sampling directly in the Rust core. No R `rust` package interop is used at runtime: the algorithm was ported from the reference behavior and uses a seeded, dependency-free PRNG. `ru` / `rust = TRUE` populates `ru_quantiles`, `ru_pdf`, `ru_cdf`, `ru_deviates`, and (where exposed by the binding) `theta_samples`; `FALSE` retains the existing placeholder behavior byte-identically.

## Roadmap

The full plan for the remaining work lives in
[`plans/remaining-r-port-roadmap.md`](plans/remaining-r-port-roadmap.md). It is
the single source of truth for scope, ordering, and acceptance criteria.

### Completed

- **Phase 0** — Docker dev environment + scaffolding ✅
- **Phase 1a** — core numerics foundation (special functions, MLE, derivatives) ✅
- **Phase 1b** — DMGS expansion ✅
- **Phase 1c** — DMGS models + edge cases ✅
- **Phase 1d** — bindings (R `d/p/q/r` + `t***_cp`, Python `pdf/cdf/ppf/rvs`) ✅
- **Phase 1e** — performance (benchmarks, hot-loop optimizations) ✅
- **Phase 1f** — validation, golden fixtures, CI, packaging ✅
- **Phase 2** — posterior sampling / real `ru` ✅

### Remaining — porting the rest of the R package

The 11 implemented families are complete, posterior sampling included. The rest
of the reference R package is not yet ported. The phases below are ordered so
that each one unblocks the next; the dependency graph is in the plan document.

**R is the primary binding; Python is a second-class binding.** The reference
package is R, so R is the parity target. Python gets the per-family
`pdf`/`cdf`/`ppf`/`rvs` surface and the diagnostics, but not the R-only
orchestration layers — model selection (`ms_*`), reliability testing
(`reltest`/`reltest2`), and the plotting routines.

- **Phase R1 — diagnostics on the existing 11.** `make_waic` and the
  leave-one-out log scores already exist in the core
  ([`waic.rs`](crates/fitdistcp-core/src/waic.rs:1),
  [`logscores.rs`](crates/fitdistcp-core/src/logscores.rs:1)) but the bindings
  still return the reference placeholder strings. Add a core
  `FitResult::with_diagnostics` entry point and thread the `waicscores` /
  `logscores` arguments through both bindings so `waic1`, `waic2`,
  `ml_oos_logscore`, and `cp_oos_logscore` carry real values. This is the
  smallest change with the largest payoff and it unblocks model selection.
- **Phase R2 — the 26 missing families, in groups.** Each family needs a
  `Derivatives` impl, a `DmgsModel` impl, a `PosteriorDensity` impl, binding
  wrappers, and golden fixtures. Groups, in increasing risk:
  - **R2A** location/scale DMGS: `cauchy`, `logis`, `frechet_k1`, `halfnorm`,
    `unif`, `pareto_k2`
  - **R2B** three-parameter shape families: `gnorm_k3`, `lst_k3`, `gev_k3`
  - **R2C** predictor families: `exp_p1`, `pareto_p1k2`, `lnorm_p1`, `logis_p1`,
    `cauchy_p1`, `gumbel_p1`, `frechet_p2k1`, `weibull_p2`, `gev_p1k3`,
    `norm_p12`, `lst_p1k3`
  - **R2D** positive-support families: `invgamma`, `invgauss`
  - **R2E** GEV predictor extensions: `gev_p1n`, `gev_p123`
  - **R2F** alternate versions (lowest priority): `norm_dmgs`, `lnorm_dmgs`
- **Phase R3 — optional outputs.** Bootstrap (`boot`/`nboot`), PWM (`pwm`),
  and the custom-prior / `extramodels` comparison (`customprior`,
  `lp_*`/`lp2_*`/`dpi_*`), all currently placeholders. **Runs in parallel with
  R2**: bootstrap and PWM are generic over the existing traits and work on the
  11 families we already have.
- **Phase R4 — model selection (R only).** `ms_flat_1tail`, `ms_flat_2tail`,
  `ms_predictors_1tail`, `ms_predictors_2tail`. These are R-level orchestration
  over the `q***_cp` routines and depend on R1 and on the families in each list.
- **Phase R5 — reliability testing (R only). Done.** `reltest` over the
  reference model list, `reltest2`, and the `testppm_plot` / `reltest2_plot`
  plots, as R functions in `crates/fitdistcp-r/R/`.
- **Phase R6 — extras (R only).** Plotting, the manual helpers (`man`, `manf`,
  `manr`), the example data (`data/*.rda`), and the experimental `ppm` stubs.

### Coverage

| Area | Reference | Ported | Phase | Binding |
|---|---|---|---|---|
| Model families | 26 + 11 | 11 | R2 | R + Python |
| WAIC / log scores | all families | none wired | R1 | R + Python |
| Bootstrap | all families | placeholder | R3 | R + Python |
| PWM | GEV | placeholder | R3 | R + Python |
| Custom prior / extramodels | GEV, GPD | placeholder | R3 | R + Python |
| Model selection | 4 functions | none | R4 | R only |
| `reltest` | 37 models | 36 (`lst_p12k3` is disabled in the reference) | R5 done | R only |
| `reltest2` | 3 models | done | R5 done | R only |
| Plots | 3 routines | `testppm_plot`, `reltest2_plot` | R5 done / R6 | R only |
| Manual helpers | 3 blocks | none | R6 | R only |
| Example data | 60+ datasets | none | R6 | R only |
| `ppm` | stubs | none | R6 | R only |
