# Phase R4 model selection drivers against the reference data frames in
# tests/golden/r4_golden.json (tools/generate_r4_golden.R). Tolerances:
# tests/golden/TOLERANCE.md §12.

golden_path <- file.path("..", "..", "..", "..", "tests", "golden", "r4_golden.json")

r4_golden <- function() {
  skip_if_not_installed("jsonlite")
  skip_if_not(file.exists(golden_path), "r4 golden fixture not available")
  jsonlite::fromJSON(golden_path, simplifyVector = FALSE)
}

num <- function(v) {
  suppressWarnings(as.numeric(unlist(lapply(v, function(e) if (is.null(e)) NA else e))))
}

# Compare one numeric column: non-finite entries must agree exactly, finite
# ones within `rtol` (relative) or `atol` (absolute).
expect_col <- function(port, ref, rtol, atol = 0, label = "") {
  port <- as.numeric(port)
  ref <- num(ref)
  expect_identical(length(port), length(ref), label = label)
  fin <- is.finite(ref)
  expect_identical(is.finite(port), fin, label = paste(label, "finite pattern"))
  expect_identical(port[!fin & !is.na(ref)], ref[!fin & !is.na(ref)], label = label)
  err <- abs(port[fin] - ref[fin])
  ok <- err <= atol + rtol * abs(ref[fin])
  expect_true(all(ok), label = paste(label, "max abs err", max(c(0, err[!ok]))))
}

# Scores agree to the optimizer/DMGS tolerance of the underlying families;
# weights are percentages rounded to one decimal.
SCORE_RTOL <- 1e-3
WEIGHT_ATOL <- 0.31

expect_selection <- function(port, ref, label) {
  expect_identical(as.character(port[[1]]), as.character(unlist(ref[[1]])))
  for (j in c(2, 4, 6, 8)) expect_col(port[[j]], ref[[j]], SCORE_RTOL, label = paste(label, "score", j))
  for (j in c(3, 5, 7, 9)) expect_col(port[[j]], ref[[j]], 0, WEIGHT_ATOL, label = paste(label, "weight", j))
}

with_null_device <- function(code) {
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  force(code)
}

test_that("ms_flat_1tail matches the reference", {
  g <- r4_golden()
  for (case in g$flat_1tail) {
    r <- with_null_device(ms_flat_1tail(
      unlist(case$x), index = case$index, nyears = case$nyears,
      plottingposition = case$plottingposition, quiet = TRUE
    ))
    ref <- case$result
    expect_named(r, c("mleparams_df", "modelselection_df", "means_df", "return_period_df"))
    expect_identical(colnames(r$mleparams_df), c("models", "maxlik value", "param 1", "param 2"))
    expect_identical(
      colnames(r$modelselection_df),
      c("model", "maic", "weights1", "logscore", "weights2", "waic1", "weights3", "waic2", "weights4")
    )
    expect_identical(colnames(r$return_period_df), c(case$plottingposition, "maxlik", "cp"))

    expect_col(r$mleparams_df[[2]], ref$mleparams_df[[2]], 1e-6, label = "ml_value")
    expect_col(r$mleparams_df[[3]], ref$mleparams_df[[3]], 2e-3, label = "param 1")
    expect_col(r$mleparams_df[[4]], ref$mleparams_df[[4]], 2e-3, label = "param 2")
    expect_selection(r$modelselection_df, ref$modelselection_df, case$name)

    # frechet_k1 (row 5): the reference ML mean formula is only valid for a
    # tail index above 1; the port reports Inf below it.
    rows <- if (r$mleparams_df[5, 4] > 1) 1:10 else c(1:4, 6:10)
    expect_col(r$means_df$ml_means[rows], ref$means_df[[2]][rows], 2e-3, label = "ml_means")
    # lnorm (4) and invgauss (9) CP means: Monte-Carlo / DMGS-mean accuracy.
    expect_col(r$means_df$cp_means, ref$means_df[[3]], 2e-2, label = "cp_means")
    # Standard deviations are Monte-Carlo; frechet_k1 (5) and invgamma (8)
    # have infinite ML variance for these fits, so their sample values are noise.
    # pareto_k2 (2): finite only for a fitted shape above 2 (the reference
    # tests the log-likelihood instead).
    sd_rows <- c(1, 3:4, 6:7, 9:10)
    expect_identical(is.finite(r$means_df$ml_sds[2]), r$mleparams_df[2, 3] > 2)
    expect_col(r$means_df$ml_sds[sd_rows], ref$means_df[[4]][sd_rows], 5e-2, label = "ml_sds")
    expect_col(r$means_df$cp_sds, ref$means_df[[5]], 1e-1, label = "cp_sds")

    expect_col(r$return_period_df[[1]], ref$return_period_df[[1]], 1e-12, label = "empirical rp")
    # Row 1: the reference never fills the exponential ML return period.
    expect_col(r$return_period_df$maxlik[-1], ref$return_period_df[[2]][-1], 2e-3, label = "ml rp")
    expect_true(is.finite(r$return_period_df$maxlik[1]) && r$return_period_df$maxlik[1] > 0)
    # Row 9 (invgauss): CP cdf by quantile inversion vs the reference's
    # first-order cdf expansion.
    expect_col(r$return_period_df$cp[-9], ref$return_period_df[[3]][-9], 2e-3, label = "cp rp")
    expect_col(r$return_period_df$cp[9], ref$return_period_df[[3]][9], 0.15, label = "cp rp invgauss")
  }
})

test_that("ms_flat_2tail matches the reference", {
  g <- r4_golden()
  for (case in g$flat_2tail) {
    r <- with_null_device(ms_flat_2tail(unlist(case$x)))
    ref <- case$result
    expect_named(r, c("mleparams_df", "modelselection_df", "means_df"))
    for (j in 2:4) expect_col(r$mleparams_df[[j]], ref$mleparams_df[[j]], 2e-3, 2e-4, label = "params")
    expect_selection(r$modelselection_df, ref$modelselection_df, case$name)
    expect_col(r$means_df$ml_means, ref$means_df[[2]], 2e-3, 2e-4, label = "ml_means")
    expect_col(r$means_df$cp_means, ref$means_df[[3]], 2e-3, 2e-4, label = "cp_means")
    expect_col(r$means_df$ml_sds, ref$means_df[[4]], 2e-2, label = "ml_sds")
    expect_col(r$means_df$cp_sds, ref$means_df[[5]], 2e-2, label = "cp_sds")
  }
})

test_that("ms_predictors_1tail matches the reference", {
  g <- r4_golden()
  for (case in g$predictors_1tail) {
    r <- with_null_device(suppressMessages(ms_predictors_1tail(unlist(case$x), unlist(case$t))))
    expect_named(r, "df")
    expect_selection(r$df, case$result$df, case$name)
  }
})

test_that("ms_predictors_2tail matches the reference", {
  g <- r4_golden()
  for (case in g$predictors_2tail) {
    r <- with_null_device(ms_predictors_2tail(unlist(case$x), unlist(case$t)))
    expect_s3_class(r, "data.frame")
    expect_selection(r, case$result$df, case$name)
  }
})

test_that("flat q routines fill the means only when asked", {
  x <- c(1.2, 0.7, 2.9, 1.6, 0.4, 3.3, 1.1, 2.2, 0.9, 1.8)
  off <- qexp_cp(x, 0.5)
  expect_true(is.nan(off$ml_mean) && is.nan(off$cp_mean))
  on <- qexp_cp(x, 0.5, means = TRUE)
  expect_equal(on$ml_mean, mean(x))
  expect_gt(on$cp_mean, on$ml_mean)
  expect_identical(qpareto_k2_cp(x + 1, 0.5, means = TRUE)$cp_mean, Inf)
  l <- qlogis_cp(x, 0.5, means = TRUE)
  expect_identical(l$cp_mean, l$ml_mean)
})

test_that("model selection helpers behave as the reference", {
  w <- rusty.fitdistcp:::ms_weights(matrix(c(-10, -12, NA)))
  expect_equal(sum(w, na.rm = TRUE), 100, tolerance = 0.2)
  expect_true(is.na(w[3]))
  # Very negative scores must not underflow to 0/0.
  expect_equal(as.vector(rusty.fitdistcp:::ms_weights(c(-2000, -2002))), c(73.1, 26.9))
  # Detrending is the identity at the prediction point.
  x <- c(1.5, 2.5, 4)
  t <- c(0.1, 0.5, 0.9)
  for (m in c("exp_p1", "pareto_p1k2", "weibull_p2", "norm_p1")) {
    a <- rusty.fitdistcp:::ms_adjustedx(m, x, t, 0.9, c(0.3, 0.7, 0.2))
    expect_equal(a[3], x[3])
  }
  expect_error(with_null_device(ms_flat_1tail(x, plottype = "nope")), "plottype")
})

test_that("ms_predictors_1tail shifts data with a zero minimum", {
  set.seed(4)
  t <- (1:40) / 40
  x <- rlnorm(40, meanlog = t, sdlog = 0.2)
  x[7] <- 0
  r <- suppressMessages(with_null_device(ms_predictors_1tail(x, t)))
  expect_true(all(is.finite(r$df$maic)))
})
