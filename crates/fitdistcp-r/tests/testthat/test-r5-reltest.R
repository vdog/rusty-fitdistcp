# Phase R5: reltest, reltest2 and their plots, checked sample by sample against
# reference fixtures (tools/generate_r5_golden.R).

num <- function(x) as.numeric(unlist(x))
r5_golden <- function() {
  skip_if_not_installed("jsonlite")
  jsonlite::fromJSON(test_path("fixtures", "r5_golden.json"),
                     simplifyVector = FALSE)
}
centred_tt <- function(nx) {
  tt <- seq_len(nx) / nx
  tt - mean(tt)
}
# Exceedance probabilities are what reltest accumulates, so the port is held
# to the reference on that scale (see tests/golden/TOLERANCE.md).
R5_EP_ATOL <- 1e-3
R5_CDF_ATOL <- 1e-10

test_that("reltest covers every reference model", {
  expect_length(reltest_models, 37)
  for (m in setdiff(reltest_models, "lst_p12k3")) {
    expect_true(is.numeric(reltest_params(m, NA)), info = m)
  }
  expect_identical(reltest_params("norm", c(3, 2)), c(3, 2))
  expect_error(reltest("lst_p12k3", plotflag = FALSE), "disabled")
  expect_error(reltest("nosuchmodel", plotflag = FALSE), "unknown reltest model")
  expect_identical(reltest_model("pareto_k1"), "pareto_k2")
})

test_that("reltest predictions and exceedances match the reference", {
  g <- r5_golden()
  tt <- centred_tt(g$nx)
  n0 <- g$nx
  t0 <- tt[n0]
  seen <- character()
  for (c in g$reltest) {
    m <- c$model
    seen <- union(seen, m)
    par <- num(c$params)
    # True CDFs: reference exceedance of the reference quantiles.
    expect_equal(reltest_makeep(m, num(c$ml_quantiles), t0, t0, t0, t0, par),
                 num(c$ml_ep), tolerance = R5_CDF_ATOL, info = m)
    expect_equal(reltest_makeep(m, num(c$cp_quantiles), t0, t0, t0, t0, par),
                 num(c$cp_ep), tolerance = R5_CDF_ATOL, info = m)
    r <- reltest_predict(m, num(c$dataset), tt, tt, tt, tt, n0, n0, n0, n0,
                         1 - num(c$alpha), par)
    expect_identical(dim(r$pred), c(2L, length(c$alpha)))
    expect_true(all(is.finite(r$pred)), info = m)
    # gev_p123: the reference optimizer does not converge (TOLERANCE.md), so
    # only the structure is checked.
    if (m == "gev_p123") next
    ep_ml <- reltest_makeep(m, r$pred[1, ], t0, t0, t0, t0, par)
    ep_cp <- reltest_makeep(m, r$pred[2, ], t0, t0, t0, t0, par)
    expect_lt(max(abs(ep_ml - num(c$ml_ep))), R5_EP_ATOL, label = paste(m, "ml"))
    expect_lt(max(abs(ep_cp - num(c$cp_ep))), R5_EP_ATOL, label = paste(m, "cp"))
    if (!is.null(c$maxep)) {
      maxep <- reltest_makemaxep(m, r$ml_max, t0, t0, t0, t0, par)
      expect_lt(abs(maxep - c$maxep), R5_EP_ATOL, label = paste(m, "maxep"))
    } else {
      expect_identical(r$ml_max, "Only available for some EVT models")
    }
  }
  expect_setequal(seen, setdiff(reltest_models, "lst_p12k3"))
})

test_that("unbiasedv and pwm replace the ML row as in the reference", {
  g <- r5_golden()
  tt <- centred_tt(g$nx)
  n0 <- g$nx
  for (c in g$reltest_variants) {
    r <- reltest_predict(c$model, num(c$dataset), tt, tt, tt, tt, n0, n0, n0,
                         n0, 1 - num(c$alpha), num(c$params),
                         unbiasedv = c$variant == "unbiasedv",
                         pwm = c$variant == "pwm")
    expect_equal(r$pred[1, ], num(c$ml_quantiles), tolerance = 1e-3,
                 info = c$variant)
  }
  x <- num(g$reltest_variants[[1]]$dataset)
  expect_error(reltest_predict("exp", abs(x), tt, tt, tt, tt, n0, n0, n0, n0,
                               0.5, 1, unbiasedv = TRUE), "unbiasedv")
  expect_error(reltest_predict("norm", x, tt, tt, tt, tt, n0, n0, n0, n0,
                               0.5, c(0, 1), pwm = TRUE), "pwm")
  r <- reltest_predict("norm", x, tt, tt, tt, tt, n0, n0, n0, n0, 0.5,
                       c(0, 1), dmgs = FALSE)
  expect_identical(r$pred[2, ], 0)
})

test_that("reltest2 predictions and exceedances match the reference", {
  g <- r5_golden()
  tt <- seq_len(g$nx2) / g$nx2
  for (c in g$reltest2) {
    m <- c$model
    par <- num(c$params)
    ref <- matrix(num(c$pred), c$nmethods, byrow = TRUE)
    refep <- matrix(num(c$ep), c$nmethods, byrow = TRUE)
    cases <- reltest2_cases(m, g$nx2, par)
    expect_identical(cases$nmethods, as.numeric(c$nmethods))
    expect_identical(cases$case, as.numeric(c$case))
    pred <- reltest2_predict(m, num(c$dataset), tt, 1, 1 - num(c$alpha), par,
                             cases$case, cases$nmethods)
    # The reference leaves the flat, jp and rh_ml rows at zero.
    expect_identical(pred[c(1, 2, 4), ], ref[c(1, 2, 4), ])
    for (im in seq_len(cases$nmethods)) {
      expect_equal(reltest2_makeep(m, ref[im, ], tt[1], par), refep[im, ],
                   tolerance = R5_CDF_ATOL, info = m)
      ep <- reltest2_makeep(m, pred[im, ], tt[1], par)
      expect_lt(max(abs(ep - refep[im, ])), R5_EP_ATOL,
                label = paste("reltest2", m, im))
    }
  }
})

test_that("simulators draw from the distributions the exceedances use", {
  # Probability integral transform: the true CDF of a sample is uniform.
  set.seed(5)
  nx <- 600
  tt <- centred_tt(nx)
  for (m in setdiff(reltest_models, "lst_p12k3")) {
    par <- reltest_params(m, NA)
    xx <- reltest_simulate(m, nx, tt, tt, tt, tt, par)
    expect_length(xx, nx)
    u <- reltest_truecdf(m, xx, tt, tt, tt, tt, par)
    expect_lt(abs(mean(u) - 0.5), 0.06, label = paste(m, "mean"))
    expect_lt(abs(stats::var(u) - 1 / 12), 0.02, label = paste(m, "var"))
  }
})

test_that("gev_p123 shape limits hold at every training point", {
  set.seed(7)
  nx <- 30
  tt <- (1:nx) / nx - mean((1:nx) / nx)
  for (i in 1:5) {
    xx <- reltest_simulate("gev_p123", nx, tt1 = tt, tt2 = tt, tt3 = tt,
                           params = c(0, 1, 0, 0.01, 0.1, 0),
                           minxi = -0.3, maxxi = 0.3)
    par <- qgev_p123_cp(xx, tt, tt, tt, n01 = nx, n02 = nx, n03 = nx,
                        p = 0.5)$ml_params
    xi <- par[5] + par[6] * tt
    expect_true(all(xi >= -0.3 & xi <= 0.3))
  }
})

test_that("minxi and maxxi bound the fitted shape of the training data", {
  set.seed(11)
  for (i in 1:5) {
    xx <- reltest_simulate("gev", 30, params = c(0, 1, 0.1), minxi = 0,
                           maxxi = 0.2)
    xi <- qgev_cp(xx, 0.5)$ml_params[3]
    expect_true(xi >= 0 && xi <= 0.2)
    x2 <- reltest2_simulate("gpd_k1", 50, seq_len(50) / 50, c(0, 1, 0.1))$xx
    expect_lte(abs(qgpd_k1_cp(x2, 0.5)$ml_params[2]), 0.45)
  }
  expect_error(
    reltest_simulate("gev", 30, params = c(0, 1, 0.1), minxi = 5, maxxi = 6),
    "no sample"
  )
})

test_that("reltest returns the reference structure", {
  set.seed(3)
  alpha <- c(0.1, 0.5, 0.9)
  r <- reltest("norm", ntrials = 200, nrepeats = 2, nx = 20, alpha = alpha,
               plotflag = FALSE, verbose = FALSE)
  expect_named(r, c("nmethods", "alpha", "freqexceeded", "maxfreqexceeded"))
  expect_identical(r$nmethods, 2)
  expect_identical(dim(r$freqexceeded), c(2L, 2L, 3L))
  expect_identical(as.numeric(r$maxfreqexceeded), c(0, 0))
  # CP for the normal is exactly reliable; ML is over-confident in the tail.
  expect_lt(max(abs(r$freqexceeded[2, , ] - rep(alpha, each = 2))), 0.03)
  expect_gt(mean(r$freqexceeded[1, , 1]), 0.1)

  r1 <- reltest("norm", ntrials = 5, nrepeats = 1, alpha = alpha,
                plotflag = FALSE, verbose = FALSE, dmgs = FALSE)
  expect_identical(r1$nmethods, 1)
  expect_identical(dim(r1$freqexceeded), c(1L, 1L, 3L))

  set.seed(4)
  e <- reltest("gev", ntrials = 5, nrepeats = 2, nx = 30, alpha = alpha,
               plotflag = FALSE, verbose = FALSE, minxi = -0.45, maxxi = 0.45)
  expect_length(e$maxfreqexceeded, 2)
  expect_true(all(e$maxfreqexceeded >= 0 & e$maxfreqexceeded <= 1))
  msgs <- capture_messages(reltest("exp", ntrials = 1, nrepeats = 1,
                                   plotflag = FALSE))
  expect_true(any(grepl("model=exp", msgs)))
  expect_silent(reltest("exp", ntrials = 1, nrepeats = 1, plotflag = FALSE,
                        verbose = FALSE))
})

test_that("reltest2 returns the reference structure", {
  set.seed(6)
  alpha <- c(0.1, 0.5, 0.9)
  for (m in c("gev", "gpd_k1", "gev_p1")) {
    par <- if (m == "gev_p1") c(0, 1, 1, 0.1) else c(0, 1, 0.1)
    r <- reltest2(m, ntrials = 4, nrepeats = 2, params = par, alpha = alpha,
                  plotflag = FALSE, verbose = FALSE)
    expect_named(r, c("nmethods", "alpha", "freqexceeded"))
    expect_identical(r$nmethods, 5)
    expect_identical(dim(r$freqexceeded), c(5L, 2L, 3L))
    expect_true(all(r$freqexceeded >= 0 & r$freqexceeded <= 1))
  }
  expect_error(reltest2("norm", plotflag = FALSE), "unknown reltest2 model")
  expect_error(reltest2("gev_p1", plotflag = FALSE), "needs 4 params")
})

test_that("the nine-panel plots draw", {
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  set.seed(7)
  expect_no_error(reltest("norm", ntrials = 5, verbose = FALSE))
  expect_no_error(reltest("norm", ntrials = 5, verbose = FALSE, dmgs = FALSE))
  expect_no_error(reltest2("gev", ntrials = 3, params = c(0, 1, 0.1),
                           verbose = FALSE))
  alpha <- seq(0.005, 0.995, 0.005)
  f <- array(rep(alpha, each = 2 * 3), c(2, 3, length(alpha)))
  expect_null(testppm_plot("norm", 10, 3, 20, c(0, 1), 2, alpha, f))
  f5 <- array(rep(alpha, each = 5 * 3), c(5, 3, length(alpha)))
  expect_null(reltest2_plot("gev", 10, 3, 50, c(0, 1, 0), 5, alpha, f5, 1))
})
