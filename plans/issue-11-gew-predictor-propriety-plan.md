# Issue #11 — Posterior propriety guards for the GEV predictor models

Tracking issue: <https://github.com/vdog/rusty-fitdistcp/issues/11>
Follow-up to: PR #10 (Phase 2 posterior sampling)

## Status checklist

Update this list as each subtask lands. Do not delete completed items.

- [x] **Phase 0.1** Reproduce current behaviour on short / rank-deficient / exactly-linear GEV-p1 and GEV-p12 records with `ru = true`
- [x] **Phase 0.2** Record the reference `rust` package behaviour on the same records (hang / error / plausible-but-meaningless draws)
- [x] **Phase 1.1** Add shared predictor-design helpers in `models/mod.rs`
- [x] **Phase 1.2** Implement `posterior_is_proper` for `GenExtremeP1`
- [x] **Phase 1.3** Implement `posterior_is_proper` for `GenExtremeP12`
- [x] **Phase 2.1** Unit tests in `dmgs/sampling.rs`
- [x] **Phase 2.2** API-level tests in `api.rs`
- [x] **Phase 2.3** R and Python parity tests; confirm `ru = false` output unchanged
- [x] **Phase 3.1** Confirm no golden fixture regresses
- [x] **Phase 3.2** Document the exact rule set + literature/reference rationale in the trait doc comment and design docs
- [x] **Phase 4.1** fmt / clippy / workspace tests / R testthat / Python pytest in the `dev` container
- [x] **Phase 4.2** Open a focused PR with `Closes #11`; file follow-up issues for anything deferred

---

## 1. Problem statement

PR #10 added [`PosteriorDensity::posterior_is_proper()`](crates/fitdistcp-core/src/dmgs/sampling.rs:73) and
implemented it for [`NormalP1`](crates/fitdistcp-core/src/dmgs/sampling.rs:155). The trait default
returns `true` for every other model, so `GenExtremeP1` and `GenExtremeP12` currently
always take the sampling path.

Both GEV predictor models are regression models whose reference posterior targets use a
**flat adjustment**:

| Model | `posterior_log_prior` | Positive params | Reference target |
|---|---|---|---|
| `NormalP1` | `0.0` (flat) | `[2]` (sigma) | `norm_p1_logf` |
| `GenExtremeP1` | `-ln(scale)` (right-Haar on scale) | `[2]` (scale) | `gev_p1_logf` |
| `GenExtremeP12` | `0.0` (flat) | none (log-scale parameterization) | `gev_p12_logf` |

See [`sampling.rs:129`](crates/fitdistcp-core/src/dmgs/sampling.rs:129) and
[`sampling.rs:138`](crates/fitdistcp-core/src/dmgs/sampling.rs:138).

The issue asks whether the conservative normal-regression guard should also apply to the
nonlinear GEV predictor models, and if so what the correct criteria are.

### 1.1 What the literature does and does not give us

- **Northrop & Attalides** show that even the *no-predictor* GEV with a uniform shape
  prior requires `n >= 4` for a proper posterior. That is the only established
  threshold we can lean on.
- **No theorem** gives exact propriety criteria for the GEV *regression* models. The
  predictor enters the location (and, for `_p12`, the log-scale), so the design matrix
  rank matters in a way the homogeneous result does not cover.
- **Jewson et al. (2025)** uses these same priors but only exercises the predictor models
  at `n = 25 / 50 / 100`, so it provides no small-`n` guidance.

Consequence: we must not claim necessary-and-sufficient criteria. The guards are
**conservative structural identifiability/propriety guards**, not a proof that every
accepted posterior is proper.

### 1.2 The reference `rust` sampler is not a safe spec

Probing the reference package on small or rank-deficient predictor inputs showed:

- it often **hung or errored** rather than returning a clean failure, and
- an **exactly linear** `genextreme_p1` dataset returned **plausible-looking but
  meaningless samples**.

So "match the reference" is not an option here. The reference's behaviour is itself a
motivation for the guard, and any divergence must be documented as deliberate.

Recorded Phase 0 evidence:

- Pre-guard port behaviour, reproduced by calling the sampler directly on the
  degenerate records: `genextreme_p1` with `n = 4`, `genextreme_p1` with an
  exactly linear record, and `genextreme_p12` with `n = 5` all produced zero
  finite rows (the numerical fallback emitted `NaN` rows) rather than a clean
  propriety signal.
- Reference `rust` probes on the same classes of input generally hung or
  errored after Hessian warnings; the exactly linear `genextreme_p1` case
  completed with finite but meaningless parameter draws.

### 1.3 Why the normal-regression test does not transfer

For normal linear regression with a flat prior on `(beta0, beta1, sigma)` the marginal
posterior of `sigma` is an inverse-chi-square with `n - 2` degrees of freedom, so the
target is integrable iff `n > 2` and the design is full rank. That is exactly what
[`NormalP1::posterior_is_proper`](crates/fitdistcp-core/src/dmgs/sampling.rs:155) encodes
(`n > 3`, `s_tt > 0`, residual SS > 0).

The GEV likelihood is nonlinear in scale and shape, so there is no closed-form
degrees-of-freedom count, and the `mlparams_ols(y)[2] > 0` residual test has no GEV
analogue — the GEV scale is not a residual standard deviation. The calibrated degeneracy
test already exists as `GEV_SCALE_FLOOR_REL = 1e-3`
([`models/mod.rs:165`](crates/fitdistcp-core/src/models/mod.rs:165)) and runs inside the
MLE selection path via `valid_params_for`.

However, the **failure modes are the same three**:

1. **Too few observations.** A `p`-parameter model needs `n > p` for the observed
   information to be non-singular. `GenExtremeP1` has `p = 4`, `GenExtremeP12` has `p = 5`.
2. **Rank-deficient design.** A constant location or scale predictor makes its
   corresponding slope unidentified. Collinearity between `t1` and `t2` is not
   a defect in `GenExtremeP12`: `t1` enters the location equation while `t2`
   enters the separate log-scale equation.
3. **Degenerate likelihood.** A record with zero residual variation (all `y` equal, or
   `y` exactly on a line in `t`) has no finite MLE, so the sampler's mode search has
   nothing to relocate to.

### 1.4 What actually happens today

The sampler already degrades gracefully rather than fabricating draws:

- [`ratio_of_uniforms`](crates/fitdistcp-core/src/dmgs/sampling.rs:554) falls back to the
  initial point when the mode search fails, and
- [`sampling.rs:709`](crates/fitdistcp-core/src/dmgs/sampling.rs:709) emits `NaN` rows
  when the rejection loop cannot fill the requested sample count.

So the current behaviour is "silently returns `NaN` rows" rather than "returns garbage".
The gap is that the caller cannot distinguish *improper posterior* from *numerical
failure*, and the `NormalP1` path already sets the precedent of returning an explicit
all-`NaN` block for an improper target.

---

## 2. Decision

**Implement model-specific `posterior_is_proper()` for both GEV predictor models**, using
conservative structural criteria. Keep the existing numerical failure handling as a
**second layer** — the two are complementary, not redundant.

Rationale:

- The three failure modes above are real and cheap to detect.
- Returning an explicit all-`NaN` RU block is already the established contract for
  `NormalP1` (see [`api.rs:2039`](crates/fitdistcp-core/src/api.rs:2039)
  `improper_norm_p1_posterior_returns_nan_ru_output`), so the bindings need no change.
- The guard is **conservative**: it only rejects records that are structurally incapable
  of identifying the model. It does not attempt to judge whether a particular short but
  full-rank record yields a *useful* posterior — that stays the caller's judgement, and
  the existing `small_n` flag (`n < 10`) already surfaces it.
- Accepting the conservatism is preferable to keeping the current unconditional `true`,
  which lets the reference's hang / meaningless-sample failure modes through.

### 2.1 Criteria

`GenExtremeP1` (`params = [beta0, beta1, scale, shape]`, `p = 4`):

```
proper  iff  y and t are both finite and have matching lengths
        and  t is non-empty (a missing predictor is invalid for posterior sampling)
        and  rank([1, t]) == 2                       (nonconstant predictor)
        and  n >= 5                                  (iid GEV n >= 4, plus one for the slope)
        and  (t, y) is not exactly on a line         (scale unidentified)
```

`GenExtremeP12` (`params = [a1, b1, a2, b2, xi]`, `p = 5`):

```
proper  iff  y, t1, t2 are all finite and have matching lengths
        and  t1 and t2 are both non-empty
        and  rank([1, t1]) == 2  and  rank([1, t2]) == 2
        and  n >= 6                                  (five parameters)
        and  the location fit is not exactly noiseless
```

Notes:

- `n >= 5` / `n >= 6` are the information-matrix rank requirements (`n > p`), anchored
  on the Northrop & Attalides `n >= 4` result for the homogeneous GEV plus one degree of
  freedom per predictor. They are **not** a statistical adequacy claim.
- The rank tests use the centered sum-of-squares identity `s_tt > 0` for each
  predictor separately rather than a correlation coefficient, so they are
  scale-free and avoid a division by zero when that predictor is constant.
- The "exactly on a line" / "exactly noiseless" tests catch the case the reference
  silently mishandles: a perfect linear fit leaves the GEV scale unidentified, so the
  posterior is improper even though the design is full rank.
- A missing/empty predictor is treated as **invalid for posterior sampling** rather than
  silently degenerating to a constant-location model. The homogeneous `GenExtreme` is the
  supported way to sample without a predictor.

### 2.2 Second layer: numerical failure handling (unchanged)

The existing sampler behaviour stays as-is and remains the safety net for records that
pass the structural guard but still defeat the numerics:

- non-finite posterior mode → fall back to the initial point;
- non-positive-definite Hessian → identity rotation;
- rectangle construction or rejection failure → `NaN` rows, never fabricated samples.

---

## 3. Implementation sketch

### 3.1 Shared helpers — `crates/fitdistcp-core/src/models/mod.rs`

Add small `pub(crate)` helpers next to the existing GEV guards:

```rust
/// Centered sum of squares of a predictor, `sum((t_i - mean(t))^2)`.
pub(crate) fn centered_sum_of_squares(t: &[f64]) -> f64

/// Whether `y` lies exactly on a straight line in `t` (zero residual SS).
pub(crate) fn exactly_linear_in(t: &[f64], y: &[f64]) -> bool
```

All return `false`/`0.0` for length mismatches and non-finite inputs.

### 3.2 `GenExtremeP1` — `crates/fitdistcp-core/src/dmgs/sampling.rs`

Extend the existing `impl PosteriorDensity for GenExtremeP1` block
([`sampling.rs:129`](crates/fitdistcp-core/src/dmgs/sampling.rs:129)) with:

```rust
fn posterior_is_proper(&self, y: &[f64]) -> bool {
    if self.t.is_empty() || self.t.len() != y.len() || y.len() < 5 {
        return false;
    }
    if !self.t.iter().chain(y).all(|v| v.is_finite()) {
        return false;
    }
    if crate::models::centered_sum_of_squares(&self.t) <= 0.0 {
        return false;
    }
    !crate::models::exactly_linear_in(&self.t, y)
}
```

### 3.3 `GenExtremeP12` — `crates/fitdistcp-core/src/dmgs/sampling.rs`

Extend the `impl PosteriorDensity for GenExtremeP12` block
([`sampling.rs:138`](crates/fitdistcp-core/src/dmgs/sampling.rs:138)) analogously, with
`y.len() >= 6`, both predictor length checks, both centered sums of squares, and the
noiseless-location test.

### 3.4 Call sites

No change required. Both call sites already branch on the predicate:

- [`api.rs:519`](crates/fitdistcp-core/src/api.rs:519) — `add_ru_output`, used by
  `predict_gev_p1` and `predict_gev_p12` via `with_ru`.
- [`api.rs:1265`](crates/fitdistcp-core/src/api.rs:1265) — the `norm_p1` path.

The `else` branch at [`api.rs:546`](crates/fitdistcp-core/src/api.rs:546) already emits
all-`NaN` `ru_pdf` / `ru_cdf` / `ru_quantiles` / `ru_deviates` / `theta_samples`.

---

## 4. Test plan

### 4.1 Unit tests — `crates/fitdistcp-core/src/dmgs/sampling.rs`

| Test | Record | Expectation |
|---|---|---|
| `gev_p1_below_minimum_n_is_improper` | `n = 4`, valid `t` | `false` |
| `gev_p1_constant_predictor_is_improper` | `n = 10`, `t` all equal | `false` |
| `gev_p1_exactly_linear_fit_is_improper` | `y = 2*t + 1`, `n = 10` | `false` |
| `gev_p1_missing_predictor_is_improper` | empty `t` | `false` |
| `gev_p1_minimum_size_well_formed_is_proper` | `n = 5`, varying `t` | `true` |
| `gev_p12_below_minimum_n_is_improper` | `n = 5` | `false` |
| `gev_p12_constant_location_predictor_is_improper` | `t1` all equal | `false` |
| `gev_p12_constant_scale_predictor_is_improper` | `t2` all equal | `false` |
| `gev_p12_collinear_predictors_can_be_proper` | `t2 = 2*t1 + 1` | `true` |
| `gev_p12_exactly_linear_location_fit_is_improper` | `y = 2*t1 + 1`, varying `t2` | `false` |
| `gev_p12_missing_predictor_is_improper` | empty `t1` or `t2` | `false` |
| `gev_p12_minimum_size_well_formed_is_proper` | `n = 6`, independent `t1`, `t2` | `true` |

### 4.2 API tests — `crates/fitdistcp-core/src/api.rs`

Mirror `improper_norm_p1_posterior_returns_nan_ru_output`
([`api.rs:2039`](crates/fitdistcp-core/src/api.rs:2039)):

- `improper_gev_p1_posterior_returns_nan_ru_output`
- `improper_gev_p12_posterior_returns_nan_ru_output`

Both assert every `theta_samples` entry and every `ru_deviates` entry is `NaN`, and that
`ru_nsamples` is still populated.

### 4.3 Binding parity

- R `testthat` and Python `pytest` cases for the same improper records, asserting the
  `NaN` RU block surfaces through the bindings.
- Confirm `ru = false` output is byte-identical to before the change.

### 4.4 Regression

- `cargo test --workspace` must stay green, in particular
  [`tests/ru_golden.rs`](crates/fitdistcp-core/tests/ru_golden.rs) and the
  `predictor_theta_samples_do_not_depend_on_*` tests at
  [`api.rs:2140`](crates/fitdistcp-core/src/api.rs:2140) and
  [`api.rs:2217`](crates/fitdistcp-core/src/api.rs:2217). Those fixtures use full-rank
  records with `n` well above the thresholds, so they should be unaffected — verify, do
  not assume.

---

## 5. Review decisions

- **Q1 — minimum sample sizes.** Keep the conservative `n >= 5` (`GenExtremeP1`)
  and `n >= 6` (`GenExtremeP12`) information-rank minimums; do not raise them to
  the statistical-adequacy-oriented `MIN_SUPPORTED_N = 8`.
- **Q2 — missing predictor.** Reject an empty predictor for posterior sampling.
  The homogeneous `GenExtreme` model remains the supported no-predictor path.
- **Q3 — exactly-linear tolerance.** Use an exact zero residual-SS test, with no
  relative tolerance. Near-perfect but nonzero fits are left to the numerical
  second layer.
- **Q4 — homogeneous `GenExtreme`.** Out of scope; it keeps the trait's `true`
  default because it is not a predictor regression model.
- **Predictor collinearity.** There is no `t1`/`t2` collinearity check. In
  `GenExtremeP12`, `t1` drives location and `t2` drives log scale, so even
  perfectly collinear predictor vectors can identify coefficients in separate
  parameter equations.

---

## 6. Out of scope

- Changing the sampler's `NaN`-row fallback behaviour (it stays as the second layer).
- Adding a `posterior_is_proper` guard to any model other than the two GEV predictor
  models.
- Re-deriving the `GEV_SCALE_FLOOR_REL` / `GEV_SHAPE_ARTIFACT_FLOOR` calibration.
- Proving necessary-and-sufficient propriety criteria for the GEV regression models.
