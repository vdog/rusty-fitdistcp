# Golden fixtures (W19)

This directory holds the **committed** golden fixtures used by the Rust port's
golden tests, plus the consolidated tolerance policy.

- [`TOLERANCE.md`](TOLERANCE.md) — the single source of truth for the
  golden-test tolerance policy (consolidated from design §7.2 and the per-harness
  notes).
- `*.json` — the fixtures themselves (see the inventory below).

The fixtures are **committed to the repository** and loaded by the test harnesses
via `std::fs::read_to_string` relative to `CARGO_MANIFEST_DIR`. **No network
access and no reference package are required at test time** — the reference R
package is only needed to *regenerate* the fixtures.

---

## Fixture inventory

| Fixture | Generator | Harness | Coverage |
|---|---|---|---|
| [`mle_golden.json`](mle_golden.json) | [`tools/generate_golden.R`](../../tools/generate_golden.R) | [`crates/fitdistcp-core/tests/mle_golden.rs`](../../crates/fitdistcp-core/tests/mle_golden.rs) | MLE params/SE/AIC/loglik for all 10 Phase-1 models (`norm`, `expon`, `lnorm`, `weibull`, `gamma`, `gumbel`, `genextreme`, `genpareto`, `norm_p1`, `genextreme_p1`). |
| [`cp_golden.json`](cp_golden.json) | [`tools/generate_cp_golden.R`](../../tools/generate_cp_golden.R) | [`crates/fitdistcp-core/tests/cp_golden.rs`](../../crates/fitdistcp-core/tests/cp_golden.rs) | DMGS CP pdf/quantiles for the analytic models (`norm`, `expon`, `lnorm`, `gumbel`, `weibull`, `gamma`), plus the exact analytic CP for the cross-check. Also includes the `weibull_n10` case (item D1: the `n = 10` Weibull CP with the reference prior `c(-1/shape, -1/scale)`). |
| [`gev_negshape_golden.json`](gev_negshape_golden.json) | [`tools/generate_gev_negshape_golden.R`](../../tools/generate_gev_negshape_golden.R) | [`crates/fitdistcp-core/tests/gev_negshape_golden.rs`](../../crates/fitdistcp-core/tests/gev_negshape_golden.rs) | Negative-shape GEV quantile-derived CP density, CP quantiles, `revert2ml`, `ml_max`, and the small-n (`n = 8`) case. |
| [`w11_cp_golden.json`](w11_cp_golden.json) | [`tools/generate_w11_cp_golden.R`](../../tools/generate_w11_cp_golden.R) | [`crates/fitdistcp-core/tests/w11_cp_golden.rs`](../../crates/fitdistcp-core/tests/w11_cp_golden.rs) | CP pdf/quantiles for the four models not covered by `cp_golden.rs`: `genextreme` (neg + pos shape), `genextreme_p1`, `genpareto`, `norm_p1`. |
| [`gpd_dollar_golden.json`](gpd_dollar_golden.json) | [`tools/generate_gpd_dollar_golden.R`](../../tools/generate_gpd_dollar_golden.R) | [`crates/fitdistcp-core/tests/gpd_dollar_golden.rs`](../../crates/fitdistcp-core/tests/gpd_dollar_golden.rs) | Phase 2 (Issue 2): GPD on raw dollar-scale data (~10^3-10^5) — `setics`-derived init, `ml_params`, and `cp_quantiles` vs. the reference `qgpd_k1_cp`. |
| [`gev_smalln_golden.json`](gev_smalln_golden.json) | [`tools/generate_gev_smalln_golden.R`](../../tools/generate_gev_smalln_golden.R) | [`crates/fitdistcp-core/tests/gev_smalln_golden.rs`](../../crates/fitdistcp-core/tests/gev_smalln_golden.rs) | Phase 4 (Issue 4) small-n (`n = 20`) GEV CP quantiles. **Regenerated unclamped for item A1**: the fixture now pins the reference's *unclamped* CP quantiles (the reference never clamps to `ml_max`), and the harness asserts the tail is **not** capped at `ml_max`. |
| [`gev_tail_golden.json`](gev_tail_golden.json) | [`tools/generate_gev_tail_golden.R`](../../tools/generate_gev_tail_golden.R) | [`crates/fitdistcp-core/tests/gev_cp_tail_golden.rs`](../../crates/fitdistcp-core/tests/gev_cp_tail_golden.rs) | **Item A1/A2** (Issue 2 re-check): negative-shape GEV where the raw DMGS CP quantile at `p = 0.99`/`0.999` exceeds `ml_max`. Pins the reference **unclamped** CP quantiles so the 1-in-1000 return level cannot be re-capped at the ML upper endpoint. |
| [`gev_degenerate_golden.json`](gev_degenerate_golden.json) | [`tools/generate_gev_degenerate_golden.R`](../../tools/generate_gev_degenerate_golden.R) | [`crates/fitdistcp-core/tests/gev_degenerate_golden.rs`](../../crates/fitdistcp-core/tests/gev_degenerate_golden.rs) | **Item B1/B2** (Issue 2 re-check): canonical degenerate `scale -> 0` GEV records (~10 points) where the reference returns huge finite CP quantiles (`~2e11`). Pins the reference output and asserts the Rust fit is **not** degenerate (`degenerate_fit == false`) and its 1-in-100 CP quantile is finite and bounded (`< 1e3`), plus a legitimate control that must still match the reference. |
| [`gpd_smalln_negshape_golden.json`](gpd_smalln_negshape_golden.json) | [`tools/generate_gpd_smalln_negshape_golden.R`](../../tools/generate_gpd_smalln_negshape_golden.R) | [`crates/fitdistcp-core/tests/gpd_smalln_negshape_golden.rs`](../../crates/fitdistcp-core/tests/gpd_smalln_negshape_golden.rs) | **Item C1** (Issue 2 re-check): GPD at `n = 20` with the ML shape near −1. Pins the reference CP quantiles; the harness asserts the Rust fit **reverts to the ML curve** (`cp_quantiles == ml_quantiles`), is not flat far above the data (`<= 1.1 × max(y)`), is monotone, and matches the reference tail. |
| [`gev_near_minus_one_golden.json`](gev_near_minus_one_golden.json) | [`tools/generate_gev_near_minus_one_golden.R`](../../tools/generate_gev_near_minus_one_golden.R) | [`crates/fitdistcp-core/tests/gev_near_minus_one_golden.rs`](../../crates/fitdistcp-core/tests/gev_near_minus_one_golden.rs) | **Issue #4**: GEV short records (`n = 8`, `n = 5`) whose Rust ML shape lands in the near-−1 band (`-0.9669`, `-0.9767`). Pins the reference CP quantiles; the harness asserts the Rust fit **reverts to the ML curve** (`cp_quantiles == ml_quantiles`), the CP quantiles are **finite** (pre-fix `NaN`), the curve is not flat far above the data (`<= 1.1 × max(y)`), is monotone, and matches the reference tail. A separate test pins the raw-DMGS blow-up symptom. |
| [`gev_p12_golden.json`](gev_p12_golden.json) | [`tools/generate_gev_p12_golden.R`](../../tools/generate_gev_p12_golden.R) | [`crates/fitdistcp-core/tests/gev_p12_golden.rs`](../../crates/fitdistcp-core/tests/gev_p12_golden.rs) | `genextreme_p12` hardening: MLE/CP quantile-density output plus reference predictor-data transforms for explicit `t01/t02` and positional `n01/n02`. |
| [`ru_golden.json`](ru_golden.json) | [`tools/generate_ru_golden.R`](../../tools/generate_ru_golden.R) | [`crates/fitdistcp-core/tests/ru_golden.rs`](../../crates/fitdistcp-core/tests/ru_golden.rs) | Phase 2 posterior sampling for all 11 models: reference `ru_quantiles`/`ru_pdf`/`ru_cdf` plus theta-sample summary statistics. Compares distributional output only because RNG streams intentionally differ. |
| [`gev_huge_finite_golden.json`](gev_huge_finite_golden.json) | [`tools/generate_gev_huge_finite_golden.R`](../../tools/generate_gev_huge_finite_golden.R) | [`crates/fitdistcp-core/tests/gev_huge_finite_golden.rs`](../../crates/fitdistcp-core/tests/gev_huge_finite_golden.rs) | **Issue #5**: GEV records whose CP 1-in-100 return level is a **huge finite** value (`1e6 .. 1e18`) because the ML shape is large and positive (`xi >= 3`). Pins the reference `qgev_cp` output on four records (n = 9, 11, 6 revert+huge; n = 10 optimizer-dependent). The harness asserts the Rust CP output is **reference-matching** — both sides revert, both CP 1-in-100 values are finite and `> 1e6`, the curve is finite and monotone — rather than merely `cp_quantiles == ml_quantiles`. A value-level comparison is not meaningful (different `xi > 1` maxima); a loose ratio band is asserted only on the stable records. |
| [`r3_golden.json`](r3_golden.json) | [`tools/generate_r3_golden.R`](../../tools/generate_r3_golden.R) | [`crates/fitdistcp-core/tests/r3_golden.rs`](../../crates/fitdistcp-core/tests/r3_golden.rs) | **Phase R3** optional outputs: GEV PWM parameters/quantiles (`fExtremes::gevFit`), GEV `custom_quantiles`, and GPD `lp`/`lp2`/`dpi` quantiles, each at three `customprior` slopes. Also `norm_p12` Laplace `lp_quantiles`. Regenerating needs `fExtremes` and `extraDistr` in `tools/Rlib`. |
| [`r5_golden.json`](r5_golden.json) | [`tools/generate_r5_golden.R`](../../tools/generate_r5_golden.R) | [`crates/fitdistcp-r/tests/testthat/test-r5-reltest.R`](../../crates/fitdistcp-r/tests/testthat/test-r5-reltest.R) (reads its copy in `tests/testthat/fixtures/`) | **Phase R5** `reltest` / `reltest2`: reference-simulated samples for 36 models with the reference ML/CP quantiles, true exceedance probabilities, and EVT `ml_max` exceedances; `unbiasedv` / `pwm` variants; `reltest2` method rows. |
| [`r6_golden.json`](r6_golden.json) | [`tools/generate_r6_golden.R`](../../tools/generate_r6_golden.R) | [`crates/fitdistcp-r/tests/testthat/test-r6-extras.R`](../../crates/fitdistcp-r/tests/testthat/test-r6-extras.R) (reads its copy in `tests/testthat/fixtures/`) | **Phase R6** extras: the 61 reference example datasets and the reference signatures of the manual helpers and the `ppm` placeholders. |
| [`r4_golden.json`](r4_golden.json) | [`tools/generate_r4_golden.R`](../../tools/generate_r4_golden.R) | [`crates/fitdistcp-r/tests/testthat/test-r4-model-selection.R`](../../crates/fitdistcp-r/tests/testthat/test-r4-model-selection.R) | **Phase R4** model selection: the data frames returned by the reference `ms_flat_1tail`, `ms_flat_2tail`, `ms_predictors_1tail` and `ms_predictors_2tail`. R-only, so the harness is the R test suite. Regenerating needs the reference's dependencies in `tools/Rlib`. |

Additional non-fixture tests (no JSON): [`w14_predictor.rs`](../../crates/fitdistcp-core/tests/w14_predictor.rs)
(predictor semantics, reference values inlined) and
[`reltest.rs`](../../crates/fitdistcp-core/tests/reltest.rs) (fixed-seed
reliability simulation).

Each fixture's JSON header records its `source`, `generator`, and the baseline
`tolerance`:

```json
{
  "source": "stephenjewson/fitdistcp (R package, v0.2.3)",
  "generator": "tools/generate_golden.R",
  "tolerance": {"rtol": 1e-8, "atol": 1e-10},
  ...
}
```

---

## Reference package version

All fixtures were generated from the reference R package:

- **Package:** `fitdistcp` by Stephen Jewson
- **Version:** **0.2.3** (recorded in [`tools/fitdistcp-ref/DESCRIPTION`](../../tools/fitdistcp-ref/DESCRIPTION))
- **Source:** <https://github.com/stephenjewson/fitdistcp>

The reference package is cloned into `tools/fitdistcp-ref/` (gitignored; see
[`.gitignore`](../../.gitignore)). The generators `source()` the reference's own
R files directly, so the fixtures come from the reference code, not a
re-implementation.

---

## How to regenerate the fixtures

All generation runs **inside the Docker dev container** (no host R toolchain is
required). From the workspace root:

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
docker compose run --rm dev Rscript tools/generate_gev_negshape_golden.R
docker compose run --rm dev Rscript tools/generate_w11_cp_golden.R
docker compose run --rm dev Rscript tools/generate_gpd_dollar_golden.R
docker compose run --rm dev Rscript tools/generate_gev_smalln_golden.R
docker compose run --rm dev Rscript tools/generate_gev_tail_golden.R
docker compose run --rm dev Rscript tools/generate_gev_degenerate_golden.R
docker compose run --rm dev Rscript tools/generate_gpd_smalln_negshape_golden.R
docker compose run --rm dev Rscript tools/generate_gev_near_minus_one_golden.R
docker compose run --rm dev Rscript tools/generate_gev_huge_finite_golden.R
docker compose run --rm dev Rscript tools/generate_ru_golden.R
docker compose run --rm dev Rscript tools/generate_gev_p12_golden.R
```

Each generator writes its JSON into `tests/golden/` and prints the models it
emitted. The generators install `extraDistr` into a workspace-local library
(`tools/Rlib`, gitignored) so it survives across ephemeral container runs.

### Reproducibility guarantees

- **Fixed datasets.** Every generator embeds its datasets as **fixed literals**
  (no RNG dependence), so the fixtures are byte-for-byte reproducible on any
  machine.
- **Reference code, not a re-implementation.** The generators `source()` the
  reference package's own `*_libs.R` / `*_derivs.R` / `*_cp` routines.
- **Tightly-converged optimizer.** The MLE fixtures use `optim` with
  `reltol = 1e-14` so they represent the true MLE rather than the default
  Nelder–Mead stopping point (see [`TOLERANCE.md`](TOLERANCE.md) §3.2).
- **Pinned reference version.** Clone the `v0.2.3` tag (or the commit recorded in
  `tools/fitdistcp-ref/DESCRIPTION`) so a regeneration matches the committed
  fixtures.

### After regenerating

Run the full suite to confirm the fixtures still pass at the documented
tolerances:

```sh
docker compose run --rm dev cargo test --workspace
```

If a regeneration changes a fixture value beyond tolerance, that is a signal to
investigate (a reference-version change or a genuine numerics regression) — do
**not** silently loosen a tolerance. Any intentional relaxation must be recorded
in [`TOLERANCE.md`](TOLERANCE.md) with its rationale.

---

## CI-readiness (W19)

- Fixtures are committed; tests read them from disk with no network access.
- The harnesses use a tiny in-tree JSON parser (no `serde_json` dependency).
- The reference package and R are **not** needed to run the tests — only to
  regenerate fixtures.
- The reliability simulation is deterministic (fixed seed).
- CI wiring itself is W20; this directory is the CI-ready input.
