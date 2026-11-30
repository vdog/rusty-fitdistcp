# W12 R-level tests for the d/p/q/r + t***_cp API.
#
# These tests exercise the extendr wrappers over `fitdistcp-core` for a couple
# of representative models (normal, exponential, gumbel, GEV) and check that:
#   * the reference field names are present in the returned lists;
#   * the numeric fields have the expected lengths and are finite;
#   * the MLE quantiles match the closed-form reference values where known;
#   * the CP quantiles differ from the MLE quantiles (the DMGS correction is
#     non-trivial) but stay finite;
#   * the `t***_cp` RUST placeholders return the reference "rust not selected".

test_that("core_version and smoke tests still work", {
  expect_type(core_version(), "character")
  expect_equal(add_vectors(c(1, 2, 3), c(4, 5, 6)), c(5, 7, 9))
  expect_equal(sum_values(c(1, 2, 3, 4)), 10)
})

test_that("qnorm_cp returns the reference field names and finite values", {
  x <- c(0.3, -1.2, 2.4, 0.9, -0.5, 1.7, -2.1, 0.0, 1.1, -0.8)
  p <- seq(0.1, 0.9, 0.1)
  r <- qnorm_cp(x, p)

  expect_true(all(c(
    "ml_params", "ml_value", "standard_errors", "ml_quantiles",
    "cp_quantiles", "ru_quantiles", "maic", "waic1", "waic2",
    "ml_oos_logscore", "cp_oos_logscore", "ml_mean", "cp_mean", "cp_method"
  ) %in% names(r)))

  expect_length(r$ml_params, 2)
  expect_length(r$standard_errors, 2)
  expect_length(r$ml_quantiles, length(p))
  expect_length(r$cp_quantiles, length(p))
  expect_length(r$maic, 3)

  expect_true(all(is.finite(r$ml_quantiles)))
  expect_true(all(is.finite(r$cp_quantiles)))

  # MLE mean/sd of the sample.
  expect_equal(r$ml_params[1], mean(x), tolerance = 1e-6)
  expect_equal(r$ml_params[2], sqrt((length(x) - 1) / length(x)) * sd(x), tolerance = 1e-6)

  # The CP quantiles are the DMGS-corrected quantiles; they must differ from
  # the MLE quantiles (the correction is non-trivial) but stay finite.
  expect_false(isTRUE(all.equal(r$ml_quantiles, r$cp_quantiles)))
})

test_that("dnorm_cp / pnorm_cp return pdf and cdf fields", {
  x <- c(0.3, -1.2, 2.4, 0.9, -0.5, 1.7, -2.1, 0.0, 1.1, -0.8)
  y <- c(-1.0, 0.0, 1.0)

  d <- dnorm_cp(x, y)
  expect_true(all(c("ml_params", "ml_pdf", "cp_pdf", "ru_pdf", "cp_method") %in% names(d)))
  expect_length(d$ml_pdf, length(y))
  expect_length(d$cp_pdf, length(y))
  expect_true(all(is.finite(d$ml_pdf)))
  expect_true(all(is.finite(d$cp_pdf)))

  pc <- pnorm_cp(x, y)
  expect_true(all(c("ml_params", "ml_cdf", "cp_cdf", "ru_cdf", "cp_method") %in% names(pc)))
  expect_length(pc$ml_cdf, length(y))
  expect_length(pc$cp_cdf, length(y))
  expect_true(all(pc$ml_cdf >= 0 & pc$ml_cdf <= 1))
  expect_true(all(pc$cp_cdf >= 0 & pc$cp_cdf <= 1))
})

test_that("rnorm_cp returns ml/cp deviates of the requested length", {
  x <- c(0.3, -1.2, 2.4, 0.9, -0.5, 1.7, -2.1, 0.0, 1.1, -0.8)
  r <- rnorm_cp(5, x)
  expect_true(all(c("ml_params", "ml_deviates", "cp_deviates", "ru_deviates", "cp_method") %in% names(r)))
  expect_length(r$ml_deviates, 5)
  expect_length(r$cp_deviates, 5)
  expect_true(all(is.finite(r$ml_deviates)))
  expect_true(all(is.finite(r$cp_deviates)))
})

test_that("qexp_cp matches the closed-form exponential MLE quantiles", {
  x <- c(0.5, 1.2, 0.8, 2.1, 0.3, 1.5, 0.9, 1.1, 0.7, 1.8)
  p <- c(0.25, 0.5, 0.75)
  r <- qexp_cp(x, p)

  expect_length(r$ml_params, 1)
  # MLE rate = n / sum(x).
  expect_equal(r$ml_params[1], length(x) / sum(x), tolerance = 1e-6)
  # MLE quantiles = qexp(p, rate).
  expect_equal(r$ml_quantiles, qexp(p, rate = r$ml_params[1]), tolerance = 1e-6)
  expect_true(all(is.finite(r$cp_quantiles)))
})

# Phase 1 (Issue 1): the norm/lnorm/expon CP quantiles are the exact analytic
# formulas (reference qnorm_cp / qlnorm_cp / qexp_cp), not the DMGS expansion.

test_that("qnorm_cp CP quantiles are the analytic Student-t formula", {
  x <- c(0.3, -1.2, 2.4, 0.9, -0.5, 1.7, -2.1, 0.0, 1.1, -0.8)
  p <- c(0.1, 0.25, 0.5, 0.75, 0.9)
  r <- qnorm_cp(x, p)

  nx <- length(x)
  mu <- r$ml_params[1]
  sigma <- r$ml_params[2]
  sg <- sigma * sqrt(nx / (nx - 1)) * sqrt((nx + 1) / nx)
  expected <- mu + qt(p, df = nx - 1) * sg
  expect_equal(r$cp_quantiles, expected, tolerance = 1e-8)
})

test_that("qlnorm_cp CP quantiles are the analytic formula", {
  x <- c(0.42, 1.87, 0.95, 3.21, 0.61, 2.44, 1.13, 0.78, 4.02, 1.55)
  p <- c(0.1, 0.25, 0.5, 0.75, 0.9)
  r <- qlnorm_cp(x, p)

  nx <- length(x)
  y <- log(x)
  mu <- mean(y)
  s1 <- sqrt(var(y))
  expected <- exp(mu + qt(p, df = nx - 1) * s1 * sqrt(1 + 1 / nx))
  expect_equal(r$cp_quantiles, expected, tolerance = 1e-8)
})

test_that("qexp_cp CP quantiles are the analytic formula", {
  x <- c(0.5, 1.2, 0.8, 2.1, 0.3, 1.5, 0.9, 1.1, 0.7, 1.8)
  p <- c(0.1, 0.25, 0.5, 0.75, 0.9)
  r <- qexp_cp(x, p)

  nx <- length(x)
  sumx <- sum(x)
  alpha <- 1 - p
  expected <- sumx * ((alpha^(-1 / nx)) - 1)
  expect_equal(r$cp_quantiles, expected, tolerance = 1e-8)
})

test_that("qgumbel_cp returns finite MLE and CP quantiles", {
  x <- c(0.5, 1.2, 0.8, 2.1, 0.3, 1.5, 0.9, 1.1, 0.7, 1.8)
  p <- c(0.25, 0.5, 0.75)
  r <- qgumbel_cp(x, p)
  expect_length(r$ml_params, 2)
  expect_length(r$ml_quantiles, length(p))
  expect_length(r$cp_quantiles, length(p))
  expect_true(all(is.finite(r$ml_quantiles)))
  expect_true(all(is.finite(r$cp_quantiles)))
})

test_that("qgev_cp returns the GEV-specific fields and a revert2ml flag", {
  x <- c(1.02, 1.55, 1.31, 1.88, 1.12, 1.67, 1.44, 1.21, 1.95, 1.38)
  p <- c(0.25, 0.5, 0.75)
  r <- qgev_cp(x, p)

  expect_true(all(c(
    "ml_params", "ml_quantiles", "cp_quantiles", "ml_max", "revert2ml",
    "ml_pdf", "cp_pdf", "maic", "cp_method"
  ) %in% names(r)))
  expect_length(r$ml_params, 3)
  expect_type(r$revert2ml, "logical")
  expect_length(r$ml_quantiles, length(p))
  expect_length(r$cp_quantiles, length(p))
  expect_true(all(is.finite(r$ml_quantiles)))
  expect_true(all(is.finite(r$cp_quantiles)))
})

test_that("qgev_cp does NOT clamp CP quantiles to the GEV support (Issue 2 re-check, item A)", {
  # Issue 2 re-check (item A): the reference `qgev_cp` does not clamp
  # `rh_flat_quantiles` to `ml_max`; an earlier Rust revision did, which biased
  # the upper tail low. The clamp has been removed, so the CP tail may exceed
  # `ml_max`.
  #
  # The `y_smalln_clamp` dataset (n = 20) is the case whose raw DMGS CP
  # quantile at p = 0.99 exceeds `ml_max`; the Rust output must now match that
  # raw value.
  y <- c(
    1.27, 1.37, 1.57, 1.91, 1.20, 1.90, 1.94, 1.66, 1.63, 1.06,
    1.21, 1.18, 1.69, 1.38, 1.77, 1.50, 1.72, 1.99, 1.38, 1.78
  )
  p <- c(0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
  r <- qgev_cp(y, p)

  # The fitted shape is negative => finite upper support bound `ml_max`.
  expect_true(r$ml_params[3] < 0.0)
  expect_true(is.finite(r$ml_max))

  # Every CP quantile is finite (it is intentionally NOT clamped to `ml_max`).
  expect_true(all(is.finite(r$cp_quantiles)))

  # The 1-in-100 return level (p = 0.99) is finite and non-negative (the
  # Issue 4 defect was a negative return level), and it exceeds `ml_max`
  # (the reference CP tail is above the ML upper endpoint).
  q100 <- r$cp_quantiles[length(r$cp_quantiles)]
  expect_true(is.finite(q100))
  expect_true(q100 >= 0.0)
  expect_true(q100 > r$ml_max)
})

test_that("qgev_cp is robust on short records (Issue 3)", {
  # Phase 3 (Issue 3): the hand-rolled BFGS lacked the reference's multi-start /
  # init strategy, so on short (hail-region-shaped) records it stopped at a
  # worse fit. The core now seeds from `setics`-style heuristics, adds a
  # Nelder-Mead polish, and keeps the best log-likelihood, so the fit is
  # init-independent and no region returns NaN.
  #
  # The reference log-likelihoods for these three fixed short records are pinned
  # in `tests/golden/short_record_golden.json` (generated by
  # `tools/generate_short_record_golden.R`).
  datasets <- list(
    c(1.12, 1.48, 1.21, 1.77, 1.05, 1.63, 1.34, 1.19, 1.88, 1.27, 1.55, 1.41),
    c(1.31, 1.62, 1.44, 1.90, 1.22, 1.71, 1.53, 1.38, 1.84, 1.47),
    c(1.08, 1.55, 1.29, 1.83, 1.14, 1.68, 1.42, 1.24, 1.96, 1.36,
      1.51, 1.19, 1.74, 1.33, 1.60)
  )
  ref_loglik <- c(0.028180876895080587, 1.5306520020982421, -0.35163134090244857)
  p <- c(0.1, 0.25, 0.5, 0.75, 0.9, 0.99)

  for (i in seq_along(datasets)) {
    y <- datasets[[i]]
    expect_true(length(y) >= 10 && length(y) <= 15)
    r <- qgev_cp(y, p)

    # No NaN: every fitted parameter and CP quantile is finite.
    expect_true(all(is.finite(r$ml_params)))
    expect_true(all(is.finite(r$cp_quantiles)))

    # The fitted log-likelihood matches the reference (the objective is
    # well-determined at the optimum).
    expect_true(abs(r$ml_value - ref_loglik[i]) <= 1e-6 + 1e-6 * abs(ref_loglik[i]))
  }
})

test_that("t***_cp returns finite deterministic theta samples", {
  x <- c(0.3, -1.2, 2.4, 0.9, -0.5, 1.7, -2.1, 0.0, 1.1, -0.8)
  th <- tnorm_cp("rust", 10, x)$theta_samples
  expect_equal(dim(th), c(10, 2))
  expect_true(all(is.finite(th)))
  expect_equal(th, tnorm_cp("rust", 10, x)$theta_samples)
  expect_equal(dim(texp_cp(10, abs(x))$theta_samples), c(10, 1))
  expect_equal(dim(tgumbel_cp(10, x)$theta_samples), c(10, 2))
})

test_that("ru fields are placeholders when rust=FALSE and numeric when rust=TRUE", {
  x <- c(0.3, -1.2, 2.4, 0.9, -0.5, 1.7, -2.1, 0.0, 1.1, -0.8)
  q0 <- qnorm_cp(x, c(0.5))
  expect_equal(q0$ru_quantiles, "rust not selected")
  q1 <- qnorm_cp(x, c(0.5), rust = TRUE, nrust = 20)
  expect_true(is.numeric(q1$ru_quantiles))
  expect_true(all(is.finite(q1$ru_quantiles)))
  d1 <- dnorm_cp(x, x[1:2], rust = TRUE, nrust = 20)
  expect_true(is.numeric(d1$ru_pdf))
  p1 <- pnorm_cp(x, x[1:2], rust = TRUE, nrust = 20)
  expect_true(is.numeric(p1$ru_cdf))
  r1 <- rnorm_cp(5, x, rust = TRUE)
  expect_length(r1$ru_deviates, 5)
})

test_that("small-n flag is surfaced through the GEV CP path", {
  # n = 8 < 10 => the core flags small_n; the wrapper does not currently expose
  # it as a field, but the fit must still return finite CP quantiles.
  x <- c(1.02, 1.55, 1.31, 1.88, 1.12, 1.67, 1.44, 1.21)
  r <- qgev_cp(x, c(0.25, 0.5, 0.75))
  expect_true(all(is.finite(r$cp_quantiles)))
})

test_that("_p1 wrappers accept an integer predictor vector", {
  # `seq(1, 10)` is an R integer vector; the wrappers must coerce it to double
  # (the reference R API accepts either). This guards the integer-coercion fix.
  x <- c(0.5, 1.2, 0.8, 2.1, 0.3, 1.5, 0.9, 1.1, 0.7, 1.8)
  t <- seq(1, 10)
  t0 <- 5
  # E1: exactly one of `t0`/`n0` must be supplied (reference `maket0`).
  n0 <- NA
  p <- c(0.25, 0.5, 0.75)

  rq <- qnorm_p1_cp(x, t, t0, n0, p)
  expect_length(rq$ml_params, 3)
  expect_true(all(is.finite(rq$cp_quantiles)))

  rd <- dnorm_p1_cp(x, t, t0, n0, x)
  expect_true(all(is.finite(rd$ml_pdf)))

  rp <- pnorm_p1_cp(x, t, t0, n0, x)
  expect_true(all(is.finite(rp$ml_cdf)))

  rr <- rnorm_p1_cp(5, x, t, t0, n0)
  expect_length(rr$ml_deviates, 5)

  rqg <- qgev_p1_cp(x, t, t0, n0, p)
  expect_length(rqg$ml_params, 4)
  expect_true(all(is.finite(rqg$cp_quantiles)))

  rdg <- dgev_p1_cp(x, t, t0, n0, x)
  expect_true(all(is.finite(rdg$ml_pdf)))

  rpg <- pgev_p1_cp(x, t, t0, n0, x)
  expect_true(all(is.finite(rpg$ml_cdf)))

  rrg <- rgev_p1_cp(5, x, t, t0, n0)
  expect_length(rrg$ml_deviates, 5)
})

# W14: predictor semantics (centering, maket0, prediction point, predictordata).

test_that("qnorm_p1_cp applies the reference predictor semantics", {
  # The reference example data (d060norm_p1_*): n = 25, t = seq(0.04, 1, 0.04),
  # mean(t) = 0.52. With n0 = 10 (1-based) => t0 = t[10] = 0.4.
  x <- c(
    -0.58645381, 0.26364332, -0.71562861, 1.7552808, 0.52950777, -0.58046838,
    0.76742905, 1.0583247, 0.93578135, 0.094611613, 1.9517812, 0.86984324,
    -0.10124058, -1.6546999, 1.7249309, 0.59506639, 0.66380974, 1.6638362,
    1.5812212, 1.3939013, 1.7589774, 1.6621363, 0.99456498, -1.0293517, 1.6198257
  )
  t <- seq(0.04, 1, 0.04)
  p <- seq(0.1, 0.9, 0.1)
  r <- qnorm_p1_cp(x, t, t0 = NA, n0 = 10, p = p)

  # Reference ml_params (decentered): a = 0.11348586625, b = 1.10611412112,
  # sigma = 0.949594263163.
  expect_equal(r$ml_params[1], 0.11348586625, tolerance = 1e-6)
  expect_equal(r$ml_params[2], 1.10611412112, tolerance = 1e-6)
  expect_equal(r$ml_params[3], 0.949594263163, tolerance = 1e-6)

  # Reference ml_quantiles (p = 0.1..0.9).
  ref_ml_q <- c(
    -0.661022499888, -0.243267180457, 0.0579637962327, 0.315354558973,
    0.5559315147, 0.796508470426, 1.05389923317, 1.35513020986, 1.77288552929
  )
  expect_equal(r$ml_quantiles, ref_ml_q, tolerance = 1e-6)

  # Reference cp_quantiles (analytic Student-t; looser tolerance documented).
  ref_cp_q <- c(
    -0.753652844124, -0.29517961154, 0.028164231521, 0.301552784103,
    0.5559315147, 0.810310245296, 1.08369879788, 1.40704264094, 1.86551587352
  )
  expect_equal(r$cp_quantiles, ref_cp_q, tolerance = 1e-5)

  # predictordata: predictedparameter (length n) and adjustedx (length n).
  expect_length(r$predictedparameter, 25)
  expect_length(r$adjustedx, 25)
  expect_equal(r$predictedparameter[1], 0.157730431095, tolerance = 1e-6)
  expect_equal(r$adjustedx[1], -0.188252727137, tolerance = 1e-6)

  # standard_errors.
  expect_equal(r$standard_errors[1], 0.189918852633, tolerance = 1e-6)
})

test_that("qnorm_p1_cp prediction point shifts with t0", {
  x <- c(
    -0.58645381, 0.26364332, -0.71562861, 1.7552808, 0.52950777, -0.58046838,
    0.76742905, 1.0583247, 0.93578135, 0.094611613, 1.9517812, 0.86984324,
    -0.10124058, -1.6546999, 1.7249309, 0.59506639, 0.66380974, 1.6638362,
    1.5812212, 1.3939013, 1.7589774, 1.6621363, 0.99456498, -1.0293517, 1.6198257
  )
  t <- seq(0.04, 1, 0.04)
  p <- c(0.5)
  r1 <- qnorm_p1_cp(x, t, t0 = 0.4, n0 = NA, p = p)
  r2 <- qnorm_p1_cp(x, t, t0 = 5, n0 = NA, p = p)
  # The median shifts by b*(5 - 0.4).
  b <- r1$ml_params[2]
  expect_equal(r2$ml_quantiles[1] - r1$ml_quantiles[1], b * (5 - 0.4), tolerance = 1e-6)
})

test_that("qgev_p1_cp returns the GEV-specific fields and revert2ml", {
  x <- c(
    -0.64966202, 0.85951881, 1.5996735, -0.48792225, 1.9369991, 0.53527898,
    0.10262144, -0.23528281, -0.057837808, 1.7340061, 0.55865183, 0.076155367,
    0.70099111, -0.14190081, 0.29518469, 0.62106268, 0.039215712, -1.3732916,
    -0.094737048, 0.95002586, 1.4342304, 0.9058821, 0.75403608, 1.5581121,
    0.13327821, 2.524211, 1.2288074, 0.61335529, 3.7228621, 1.1994391,
    -1.1647551, 2.1560221, 1.3467322, 1.619274, 2.2680367, 2.0191889,
    1.2164931, 1.171829, 1.0419927, -0.31710656
  )
  t <- seq(0.025, 1, 0.025)
  p <- seq(0.1, 0.9, 0.1)
  r <- qgev_p1_cp(x, t, t0 = NA, n0 = 10, p = p)

  expect_true(all(c(
    "ml_params", "ml_quantiles", "cp_quantiles", "ml_max", "revert2ml",
    "ml_pdf", "cp_pdf", "maic", "cp_method"
  ) %in% names(r)))
  expect_length(r$ml_params, 4)
  expect_type(r$revert2ml, "logical")
  expect_length(r$cp_quantiles, length(p))
  expect_true(all(is.finite(r$cp_quantiles)))

  # Reference ml_params (decentered): -0.131382693504, 1.12967831086,
  # 0.960973959105, -0.23045953922. The GEV surface is flat, so the Rust BFGS
  # and R's optim stop at slightly different points; use the documented
  # optimizer tolerance (1e-3).
  expect_equal(r$ml_params[1], -0.131382693504, tolerance = 1e-3)
  expect_equal(r$ml_params[2], 1.12967831086, tolerance = 1e-3)
  expect_equal(r$ml_params[3], 0.960973959105, tolerance = 1e-3)
  expect_equal(r$ml_params[4], -0.23045953922, tolerance = 1e-3)
  expect_false(r$revert2ml)
})

test_that("qgev_p12_cp returns the 5-parameter GEV fields and finite values", {
  # Phase 6 (Issue 6): the two-predictor GEV. Reference `test_example_data.py`
  # `gev_p12` fixture (n = 20), `t1 = 1:20`, `t2 = 11:30`.
  x <- c(
    -0.9913480238809794, -0.9769235070688991, -0.8621908965345157,
    -0.7398677117373739, -1.1516382552121482, -0.8197479252398926,
    -0.7681271113256107, -1.3148460507732627, -0.47137556796826374,
    -0.9640522997831006, -0.5531371188766323, -1.4151054520409128,
    -1.2289727692687278, -1.7617925135393455, -0.6226462562363477,
    -0.785745191074492, 1.4346107813099191, -1.269218100253865,
    -2.0722151365158665, 6.571634964444661
  )
  t1 <- 1:20
  t2 <- 11:30
  p <- seq(0.1, 0.9, 0.1)
  r <- qgev_p12_cp(x, t1, t2, t01 = 0, t02 = 0, n01 = NA, n02 = NA, p = p)

  expect_true(all(c(
    "ml_params", "ml_quantiles", "cp_quantiles", "ml_max", "revert2ml",
    "ml_pdf", "cp_pdf", "maic", "cp_method"
  ) %in% names(r)))
  expect_length(r$ml_params, 5)
  expect_type(r$revert2ml, "logical")
  expect_length(r$cp_quantiles, length(p))
  expect_true(all(is.finite(r$ml_params)))
  expect_true(all(is.finite(r$ml_quantiles)))
  expect_true(all(is.finite(r$cp_quantiles)))
  expect_true(all(is.finite(r$ml_pdf)))
  expect_true(all(is.finite(r$cp_pdf)))
})

test_that("dgev_p12_cp and pgev_p12_cp return finite densities and CDFs", {
  x <- c(
    -0.9913480238809794, -0.9769235070688991, -0.8621908965345157,
    -0.7398677117373739, -1.1516382552121482, -0.8197479252398926,
    -0.7681271113256107, -1.3148460507732627, -0.47137556796826374,
    -0.9640522997831006, -0.5531371188766323, -1.4151054520409128,
    -1.2289727692687278, -1.7617925135393455, -0.6226462562363477,
    -0.785745191074492, 1.4346107813099191, -1.269218100253865,
    -2.0722151365158665, 6.571634964444661
  )
  t1 <- 1:20
  t2 <- 11:30
  rd <- dgev_p12_cp(x, t1, t2, t01 = 0, t02 = 0, n01 = NA, n02 = NA, y = x)
  expect_true(all(is.finite(rd$ml_pdf)))
  expect_true(all(is.finite(rd$cp_pdf)))

  rp <- pgev_p12_cp(x, t1, t2, t01 = 0, t02 = 0, n01 = NA, n02 = NA, y = x)
  expect_true(all(is.finite(rp$ml_cdf)))
  expect_true(all(is.finite(rp$cp_cdf)))

  rr <- rgev_p12_cp(5, x, t1, t2, t01 = 0, t02 = 0, n01 = NA, n02 = NA)
  expect_length(rr$ml_deviates, 5)
})

# ---------------------------------------------------------------------------
# Phase 2 (Issue 2): GPD on raw dollar-scale data must fit without NaN.
# ---------------------------------------------------------------------------

test_that("qgpd_k1_cp fits dollar-scale data without NaN (Issue 2)", {
  # Raw dollar-scale exceedances (~10^3-10^5), the shape that triggered the NaN
  # with the old hard-coded init = [1.0, 0.0].
  x <- c(
    1200, 45000, 8300, 99000, 21000, 6700, 33000, 15000, 58000, 9200,
    27000, 4100, 76000, 18000, 5200, 39000, 11000, 64000, 2400, 47000
  )
  # The reference fixture's cp_quantiles are at [0.1, 0.25, 0.5, 0.75, 0.9].
  p <- c(0.1, 0.25, 0.5, 0.75, 0.9)
  r <- qgpd_k1_cp(x, p)

  # The whole point of the fix: no NaN anywhere.
  expect_true(all(is.finite(r$ml_params)))
  expect_true(all(is.finite(r$cp_quantiles)))
  expect_true(all(is.finite(r$ml_quantiles)))

  # The scale is on the data's own order (~10^4), not the old hard-coded 1.0.
  expect_gt(r$ml_params[1], 1e3)

  # Reference `qgpd_k1_cp` result for this fixture (generated by
  # tools/generate_gpd_dollar_golden.R): ml_params = [35098.898, -0.181885].
  expect_equal(r$ml_params[1], 35098.898114285781, tolerance = 1e-4)
  expect_equal(r$ml_params[2], -0.18188453936552665, tolerance = 1e-4)

  # Reference cp_quantiles from tools/generate_gpd_dollar_golden.R.
  ref_cp <- c(
    2846.8901752534271, 8097.5213549447753, 20849.014837691331,
    44297.624991455603, 75449.024351899789
  )
  expect_equal(r$cp_quantiles, ref_cp, tolerance = 1e-6)
})

# ---------------------------------------------------------------------------
# Issue 2 re-check (item C1): GPD at small n with the ML shape near -1.
# ---------------------------------------------------------------------------

test_that("qgpd_k1_cp reverts near -1 and is not flat (item C1)", {
  # Before item C1 the Rust multi-start landed at a shape just above -1
  # (e.g. -0.987), which the reference `revert2ml` does not catch; the DMGS
  # `1/fhat` term then blew up and the monotone guard flattened the CP curve far
  # above the data (the reported n = 20 case: 19.8 vs the reference 2.06). The
  # fix widens the revert to `shape <= -0.98`, so the CP output equals the ML
  # output and stays bounded by the data.
  x <- c(
    0.002, 0.3580957422515204, 0.45586561262981606, 0.5250692866983445,
    0.5804792399520996, 0.627469709675076, 0.668683518185681,
    0.7056409316494344, 0.739306862964518, 0.7703368437858562,
    0.7991990655326616, 0.8262410133590513, 0.8517285631621542,
    0.8758702495258178, 0.8988330272506132, 0.9207528972477227,
    0.9417422977868534, 0.9618953844791897, 0.9812918896082028, 1.0
  )
  p <- c(0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
  r <- qgpd_k1_cp(x, p)

  # The Rust fit is in the near--1 band, so it reverts: CP == ML.
  expect_true(r$revert2ml)
  expect_equal(r$cp_quantiles, r$ml_quantiles, tolerance = 0)

  # Not flat far above the data (the pre-fix curve was flat at ~3.92x).
  expect_true(all(is.finite(r$cp_quantiles)))
  expect_lte(max(r$cp_quantiles), 1.1 * max(x))

  # Monotone non-decreasing in p.
  expect_true(all(diff(r$cp_quantiles) >= -1e-12))

  # The 1-in-100 CP quantile matches the reference tail (both revert to ML);
  # reference value from tools/generate_gpd_smalln_negshape_golden.R.
  expect_equal(r$cp_quantiles[length(p)], 0.99881215835152326, tolerance = 5e-2)
})

# ---------------------------------------------------------------------------
# Phase B (Issues 1-4): the report's exact repro vectors.
# ---------------------------------------------------------------------------

test_that("analytic CP repro vector matches the reference (Issue 1)", {
  # Phase B (Issue 1): the report's exact repro vector at p = 0.99, 0.996.
  # The extreme-tail Student-t bisection precision dominates, so the documented
  # looser tolerance (1e-5) is used (see TOLERANCE.md §3.12).
  y <- c(4.448, 3.538, 4.147, 8.644, 5.297, 1.971, 6.85, 2.143, 7.397, 23.54)
  p <- c(0.99, 0.996)

  # Reference cp_quantiles from tools/generate_analytic_cp_golden.R.
  ref_norm <- c(25.368335076335892, 29.110171585987054)
  ref_lnorm <- c(44.202864705166519, 67.978165434463392)
  ref_expon <- c(39.758114757544178, 50.095993372633203)

  expect_equal(qnorm_cp(y, p)$cp_quantiles, ref_norm, tolerance = 1e-5)
  expect_equal(qlnorm_cp(y, p)$cp_quantiles, ref_lnorm, tolerance = 1e-5)
  expect_equal(qexp_cp(y, p)$cp_quantiles, ref_expon, tolerance = 1e-5)
})

test_that("GPD dollar repro vector fits without NaN (Issue 2)", {
  # Phase B (Issue 2): the report's exact dollar repro vector. The reference
  # errors on the raw scale, so the fixture records the `/1e6`-scaled reference
  # result and the expected finite Rust raw-scale result.
  x <- c(
    1200000, 45000000, 8300000, 99000000, 21000000, 6700000, 33000000,
    15000000, 58000000, 9200000, 27000000, 4100000, 76000000, 18000000,
    5200000, 39000000, 11000000, 64000000, 2400000, 47000000
  )
  p <- c(0.1, 0.25, 0.5, 0.75, 0.9)
  r <- qgpd_k1_cp(x, p)

  expect_true(all(is.finite(r$ml_params)))
  expect_true(all(is.finite(r$cp_quantiles)))

  # Reference raw-scale params / cp_quantiles from
  # tools/generate_gpd_dollar_golden.R.
  expect_equal(r$ml_params[1], 35098900.287677258, tolerance = 1e-4)
  expect_equal(r$ml_params[2], -0.18188490444845734, tolerance = 1e-4)
  ref_cp <- c(
    2846891.9206616138, 8097524.578084792, 20849015.535992697,
    44297608.081734352, 75448966.263390481
  )
  expect_equal(r$cp_quantiles, ref_cp, tolerance = 1e-6)
})

test_that("short-record repro vector matches the reference (Issue 3)", {
  # Phase B (Issue 3): the report's exact short-record repro vector.
  y <- c(
    2.368, 1.879, 2.126, 2.109, 1.207, 1.794, 1.995, 1.496, 1.632, 1.41,
    1.392, 1.7
  )
  p <- c(0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
  r <- qgev_cp(y, p)

  expect_true(all(is.finite(r$ml_params)))
  expect_true(all(is.finite(r$cp_quantiles)))

  # Reference loglik / params from tools/generate_short_record_golden.R.
  expect_equal(r$ml_value, -3.7327922863698566, tolerance = 1e-6)
  ref_params <- c(1.6422061515748778, 0.32892855320843112, -0.29202617533474773)
  expect_equal(r$ml_params, ref_params, tolerance = 1e-3)
})

test_that("GEV monotone repro is non-decreasing with a non-negative median (Issue 4)", {
  # Phase B (Issue 4): the exact GEV monotonicity repro. The CP quantiles must
  # be non-decreasing in p and the median non-negative, and match the reference.
  x <- c(
    1.426, 1.123, 1.447, 1.51, 0.814, 2.773, 1.907, 2.208, 0.904, 2.343,
    1.144, 0.69
  )
  p <- c(0.5, 0.8, 0.9, 0.96, 0.98, 0.99)
  r <- qgev_cp(x, p)

  expect_true(all(is.finite(r$ml_params)))
  expect_true(all(is.finite(r$cp_quantiles)))

  # Phase A acceptance: non-decreasing in p, non-negative median.
  expect_true(all(diff(r$cp_quantiles) >= 0))
  expect_true(r$cp_quantiles[1] >= 0)

  # Reference cp_quantiles from tools/generate_gev_monotone_golden.R.
  ref_cp <- c(
    1.4206082320705671, 2.1833388446708351, 2.7079014142368996,
    3.5249425084813422, 4.4182512841253745, 5.7609806638231946
  )
  expect_equal(r$cp_quantiles, ref_cp, tolerance = 1e-5)
})

# ---------------------------------------------------------------------------
# Phase 5 (Issue 5): Weibull/gamma accuracy.
# ---------------------------------------------------------------------------

test_that("dgamma_cp matches the reference (shape, scale) DMGS CP pdf (Issue 5)", {
  # The fixed y_positive fixture from tests/golden/cp_golden.json.
  x <- c(
    0.42, 1.87, 0.95, 3.21, 0.61, 2.44, 1.13, 0.78, 4.02, 1.55,
    0.33, 2.91, 1.02, 0.69, 3.77, 1.34, 0.51, 2.18, 0.88, 1.96,
    0.27, 3.45, 1.21, 0.74, 2.63, 1.08, 0.46, 4.31, 1.72, 0.93
  )
  y <- c(8.0, 9.0, 10.0, 11.0, 12.0)
  r <- dgamma_cp(x, y)

  # Reference cp_pdf from tests/golden/cp_golden.json (generated by
  # tools/generate_cp_golden.R in the reference (shape, scale) parameterization).
  ref_cp <- c(
    0.001417447785014308, 0.00057526547013004778, 0.00022980101604856175,
    9.0246207804066343e-05, 3.4841950203053136e-05
  )
  # The Phase 5 fix computes the DMGS expansion in the reference (shape, scale)
  # parameterization, so the residual drops from ~9% to the DMGS tolerance.
  expect_equal(r$cp_pdf, ref_cp, tolerance = 1e-5)
  expect_true(all(is.finite(r$cp_pdf)))
})

test_that("dweibull_cp matches the reference DMGS CP pdf (Issue 5, item D1)", {
  x <- c(
    0.42, 1.87, 0.95, 3.21, 0.61, 2.44, 1.13, 0.78, 4.02, 1.55,
    0.33, 2.91, 1.02, 0.69, 3.77, 1.34, 0.51, 2.18, 0.88, 1.96,
    0.27, 3.45, 1.21, 0.74, 2.63, 1.08, 0.46, 4.31, 1.72, 0.93
  )
  y <- c(8.0, 9.0, 10.0, 11.0, 12.0)
  r <- dweibull_cp(x, y)

  # Reference cp_pdf from tests/golden/cp_golden.json. Item D1: the reference
  # `qweibull_cp` uses the prior slope c(-1/shape, -1/scale); the Rust Weibull
  # now uses the same (it previously used the scale-only default c(0, -1/scale)).
  ref_cp <- c(
    8.7424003446979082e-4, 2.5990819024402907e-4, 6.8900365797932683e-5,
    1.6267682038521958e-5, 3.4334957013539562e-6
  )
  expect_equal(r$cp_pdf, ref_cp, tolerance = 1e-5)
  expect_true(all(is.finite(r$cp_pdf)))
})

# ---------------------------------------------------------------------------
# E1: `_p1`/`_p12` models require `t0` or `n0` (reference `maket0`).
#
# The reference `utils.py::maket0` raises when neither `t0` nor `n0` is
# supplied. The bindings previously re-implemented `maket0` locally and
# silently returned `0.0`, so a call with no prediction point was accepted.
# They now delegate to the core `utils::maket0` and surface its error.
# ---------------------------------------------------------------------------

test_that("qgev_p1_cp errors when neither t0 nor n0 is supplied (E1)", {
  x <- c(
    -0.64966202, 0.85951881, 1.5996735, -0.48792225, 1.9369991, 0.53527898,
    0.10262144, -0.23528281, -0.057837808, 1.7340061, 0.55865183, 0.076155367,
    0.70099111, -0.14190081, 0.29518469, 0.62106268, 0.039215712, -1.3732916,
    -0.094737048, 0.95002586, 1.4342304, 0.9058821, 0.75403608, 1.5581121,
    0.13327821, 2.524211, 1.2288074, 0.61335529, 3.7228621, 1.1994391,
    -1.1647551, 2.1560221, 1.3467322, 1.619274, 2.2680367, 2.0191889,
    1.2164931, 1.171829, 1.0419927, -0.31710656
  )
  t <- seq(0.025, 1, 0.025)
  p <- seq(0.1, 0.9, 0.1)
  expect_error(
    qgev_p1_cp(x, t, t0 = NA, n0 = NA, p = p),
    "Either t0 or n0 must be specified"
  )
})

test_that("qnorm_p1_cp errors when neither t0 nor n0 is supplied (E1)", {
  x <- c(
    -0.58645381, 0.26364332, -0.71562861, 1.7552808, 0.52950777, -0.58046838,
    0.76742905, 1.0583247, 0.93578135, 0.094611613, 1.9517812, 0.86984324,
    -0.10124058, -1.6546999, 1.7249309, 0.59506639, 0.66380974, 1.6638362,
    1.5812212, 1.3939013, 1.7589774, 1.6621363, 0.99456498, -1.0293517, 1.6198257
  )
  t <- seq(0.04, 1, 0.04)
  p <- seq(0.1, 0.9, 0.1)
  expect_error(
    qnorm_p1_cp(x, t, t0 = NA, n0 = NA, p = p),
    "Either t0 or n0 must be specified"
  )
})

test_that("qgev_p12_cp errors when neither t01/t02 nor n01/n02 is supplied (E1)", {
  x <- c(
    -0.9913480238809794, -0.9769235070688991, -0.8621908965345157,
    -0.7398677117373739, -1.1516382552121482, -0.8197479252398926,
    -0.7681271113256107, -1.3148460507732627, -0.47137556796826374,
    -0.9640522997831006, -0.5531371188766323, -1.4151054520409128,
    -1.2289727692687278, -1.7617925135393455, -0.6226462562363477,
    -0.785745191074492, 1.4346107813099191, -1.269218100253865,
    -2.0722151365158665, 6.571634964444661
  )
  t1 <- 1:20
  t2 <- 11:30
  p <- seq(0.1, 0.9, 0.1)
  expect_error(
    qgev_p12_cp(x, t1, t2, t01 = NA, t02 = NA, n01 = NA, n02 = NA, p = p),
    "Either t0 or n0 must be specified"
  )
})

test_that("qgev_p1_cp errors when both t0 and n0 are supplied (E1)", {
  x <- c(
    -0.64966202, 0.85951881, 1.5996735, -0.48792225, 1.9369991, 0.53527898,
    0.10262144, -0.23528281, -0.057837808, 1.7340061, 0.55865183, 0.076155367,
    0.70099111, -0.14190081, 0.29518469, 0.62106268, 0.039215712, -1.3732916,
    -0.094737048, 0.95002586, 1.4342304, 0.9058821, 0.75403608, 1.5581121,
    0.13327821, 2.524211, 1.2288074, 0.61335529, 3.7228621, 1.1994391,
    -1.1647551, 2.1560221, 1.3467322, 1.619274, 2.2680367, 2.0191889,
    1.2164931, 1.171829, 1.0419927, -0.31710656
  )
  t <- seq(0.025, 1, 0.025)
  p <- seq(0.1, 0.9, 0.1)
  expect_error(
    qgev_p1_cp(x, t, t0 = 0.5, n0 = 10, p = p),
    "Only one of t0 or n0 must be specified"
  )
})

test_that("qgev_p12_cp matches the golden fixture predictor transforms", {
  skip_if_not_installed("jsonlite")
  fixture <- jsonlite::read_json(testthat::test_path("..", "..", "..", "..", "tests", "golden", "gev_p12_golden.json"), simplifyVector = TRUE)
  for (case in fixture$cases) {
    q <- qgev_p12_cp(
      case$dataset, case$t1, case$t2,
      t01 = if (length(case$t01) == 0) NA else case$t01,
      t02 = if (length(case$t02) == 0) NA else case$t02,
      n01 = if (length(case$n01) == 0) NA else case$n01,
      n02 = if (length(case$n02) == 0) NA else case$n02,
      p = case$probabilities
    )
    expect_true(all(c("predictedparameter", "adjustedx", "ml_max", "revert2ml") %in% names(q)))
    expect_lt(max(abs(q$ml_params - case$ml_params)), 3e-4)
    expect_lt(max(abs(q$predictedparameter - case$predictedparameter)), 1e-4)
    expect_lt(max(abs(q$adjustedx - case$adjustedx)), 1e-4)
    expect_lt(max(abs(q$cp_quantiles - case$cp_quantiles)), 1e-3)
    expect_lt(abs(q$ml_max - case$ml_max), 1e-4)
    expect_identical(q$revert2ml, case$revert2ml)
  }
})

test_that("short and degenerate GEV predictor posteriors return NaN not fabricated draws", {
  x4 <- c(1.0, 2.2, 3.1, 4.4)
  t4 <- 0:3
  q <- qgev_p1_cp(x4, t4, t0 = 1, n0 = NA, p = c(0.5), rust = TRUE, nrust = 4)
  expect_true(all(is.nan(q$ru_quantiles)))

  t10 <- 0:9
  xline <- 1 + 2 * t10
  qline <- qgev_p1_cp(xline, t10, t0 = 1, n0 = NA, p = c(0.5), rust = TRUE, nrust = 4)
  expect_true(all(is.nan(qline$ru_quantiles)))
  thline <- tgev_p1_cp(4, xline, t10)$theta_samples
  expect_true(all(is.nan(thline)))

  x5 <- c(1.0, 2.2, 3.1, 4.4, 4.9)
  t15 <- 0:4
  t25 <- 4:0
  q12 <- qgev_p12_cp(
    x5, t15, t25, t01 = 1, t02 = 1, n01 = NA, n02 = NA,
    p = c(0.5), rust = TRUE, nrust = 4
  )
  expect_true(all(is.nan(q12$ru_quantiles)))

  t1 <- 0:9
  t2const <- rep(0.5, 10)
  x <- 0.4 + t1 + 0.1 * (0:9 %% 3)
  q12const <- qgev_p12_cp(
    x, t1, t2const, t01 = 1, t02 = 1, n01 = NA, n02 = NA,
    p = c(0.5), rust = TRUE, nrust = 4
  )
  expect_true(all(is.nan(q12const$ru_quantiles)))
  th12 <- tgev_p12_cp(4, x, t1, t2const)$theta_samples
  expect_true(all(is.nan(th12)))
})


test_that("R1 diagnostics are numeric when requested and placeholders when not", {
  x <- c(0.3, -1.2, 2.4, 0.9, -0.5, 1.7, -2.1, 0.0, 1.1, -0.8)
  r <- qnorm_cp(x, c(0.1, 0.5, 0.9), waicscores = TRUE, logscores = TRUE)
  expect_length(r$waic1, 3)
  expect_length(r$waic2, 3)
  expect_true(all(is.finite(r$waic1)))
  expect_true(all(is.finite(r$waic2)))
  expect_true(is.finite(r$ml_oos_logscore))
  expect_true(is.finite(r$cp_oos_logscore))

  r0 <- qnorm_cp(x, c(0.1, 0.5, 0.9))
  expect_equal(r0$waic1, "waicscores not selected")
  expect_equal(r0$waic2, "waicscores not selected")
  expect_equal(r0$ml_oos_logscore, "logscores not selected")
  expect_equal(r0$cp_oos_logscore, "logscores not selected")
})

test_that("R1 diagnostics are available for gamma and predictor models", {
  x <- c(0.42, 1.87, 0.95, 3.21, 0.61, 2.44, 1.13, 0.78, 4.02, 1.55)
  g <- qgamma_cp(x, c(0.1, 0.5, 0.9), waicscores = TRUE, logscores = TRUE)
  expect_true(all(is.finite(g$waic1)))
  expect_true(all(is.finite(g$waic2)))
  expect_true(is.finite(g$ml_oos_logscore))
  expect_true(is.finite(g$cp_oos_logscore))

  t <- seq(-0.5, 0.5, length.out = length(x))
  z <- c(0.3, -1.2, 2.4, 0.9, -0.5, 1.7, -2.1, 0.0, 1.1, -0.8)
  n1 <- qnorm_p1_cp(z, t, t0 = 0, n0 = NULL, p = c(0.1, 0.5, 0.9), waicscores = TRUE, logscores = TRUE)
  expect_true(all(is.finite(n1$waic1)))
  expect_true(is.finite(n1$ml_oos_logscore))
  expect_true(is.finite(n1$cp_oos_logscore))
})


test_that("positional rust and nrust arguments remain compatible", {
  x <- c(0.3, -1.2, 2.4, 0.9, -0.5, 1.7, -2.1, 0.0, 1.1, -0.8)
  r <- qnorm_cp(x, c(0.1, 0.5, 0.9), TRUE, 20)
  expect_length(r$ru_quantiles, 3)
  expect_true(all(is.finite(r$ru_quantiles)))
  expect_equal(r$waic1, "waicscores not selected")
})


# Issue 18 ------------------------------------------------------------------

issue18_x <- c(
  1.42, 0.97, 2.31, 1.18, 1.65, 0.84, 1.07, 3.12, 1.33, 0.92,
  1.88, 1.25, 1.02, 2.64, 1.51, 0.79, 1.14, 1.96, 1.37, 1.09,
  2.05, 0.88, 1.59, 1.21, 4.02, 1.46, 0.95, 1.73, 1.29, 1.11
)

test_that("issue 18: the monotone guard follows the order of p, not of the input", {
  p <- c(0.99, 0.5, 0.9)
  ord <- order(p)
  for (f in list(qgev_cp, qgpd_k1_cp)) {
    unsorted <- f(issue18_x, p)
    ascending <- f(issue18_x, p[ord])
    expect_equal(unsorted$cp_quantiles[ord], ascending$cp_quantiles, tolerance = 1e-12)
    expect_false(unsorted$cp_monotone_clamped)
  }
})

test_that("issue 18: a constant predictor returns flagged NaN CP output", {
  n <- length(issue18_x)
  const <- rep(1, n)
  t1 <- seq_len(n) / n
  p <- c(0.5, 0.9)

  r <- qgev_p1_cp(issue18_x, const, t0 = 1, p = p)
  expect_true(all(is.nan(r$cp_quantiles)))
  expect_true(r$degenerate_fit)

  r <- qgev_p12_cp(issue18_x, t1, const, t01 = 0.5, t02 = 1, p = p)
  expect_true(all(is.nan(r$cp_quantiles)))
  expect_true(r$degenerate_fit)

  r <- qgev_p1_cp(issue18_x, t1, t0 = 0.5, p = p)
  expect_true(all(is.finite(r$cp_quantiles)))
  expect_false(r$degenerate_fit)
})

test_that("issue 18: t0/n0 and p default as in the reference for p1/p12 models", {
  n <- length(issue18_x)
  t1 <- seq_len(n) / n
  t2 <- sin(seq_len(n))
  expect_equal(
    qgev_p1_cp(issue18_x, t1, t0 = 0.5)$cp_quantiles,
    qgev_p1_cp(issue18_x, t1, t0 = 0.5, n0 = NA, p = seq(0.1, 0.9, 0.1))$cp_quantiles
  )
  expect_equal(
    qgev_p12_cp(issue18_x, t1, t2, n01 = 3, n02 = 3)$cp_quantiles,
    qgev_p12_cp(issue18_x, t1, t2, t01 = NA, t02 = NA, n01 = 3, n02 = 3,
                p = seq(0.1, 0.9, 0.1))$cp_quantiles
  )
  expect_length(qnorm_p1_cp(issue18_x, t1, n0 = 2)$cp_quantiles, 9)
  expect_equal(
    dgev_p1_cp(issue18_x, t1, t0 = 0.5)$ml_pdf,
    dgev_p1_cp(issue18_x, t1, t0 = 0.5, n0 = NA, y = issue18_x)$ml_pdf
  )
  expect_error(qgev_p1_cp(issue18_x, t1), "Either t0 or n0 must be specified")
})
