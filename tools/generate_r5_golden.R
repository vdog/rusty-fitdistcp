#!/usr/bin/env Rscript
# Generate reference fixtures for Phase R5 (`reltest`, `reltest2`).
#
# For every reliability model this stores a few simulated training samples
# together with the reference predictions (`reltest_predict`), the true
# exceedance probabilities (`reltest_makeep`) and, for the EVT models, the
# exceedance probability of the predicted maximum (`reltest_makemaxep`).
# The port is then checked sample by sample, which avoids comparing two
# different random number streams.
#
# Where the reference dispatch is broken (see tests/golden/README.md) the
# sample or prediction comes from the underlying reference routine instead;
# `source` records which path was used.

local_lib <- "tools/Rlib"
if (dir.exists(local_lib)) .libPaths(c(normalizePath(local_lib), .libPaths()))
suppressPackageStartupMessages({
  library(actuar)
  library(fdrtool)
  library(gnorm)
  library(pracma)
  library(extraDistr)  # last: the reference relies on its rgev/rpareto/...
  library(jsonlite)
})
# The reference calls these with actuar's argument names.
rinvgamma <- actuar::rinvgamma
pinvgamma <- actuar::pinvgamma
rinvgauss <- actuar::rinvgauss
pinvgauss <- actuar::pinvgauss

ref_dir <- "tools/fitdistcp-ref/R"
for (f in sort(list.files(ref_dir, pattern = "[.]R$", full.names = TRUE))) source(f)

nx <- 30
ntrials <- 3
alpha <- c(0.01, 0.1, 0.5, 0.9, 0.99)
pp <- 1 - alpha
tt <- (1:nx) / nx
tt <- tt - mean(tt)
n0 <- nx
tt0 <- tt[n0]

# Parameters for the models whose reference defaults are missing or too short.
fixed_params <- list(
  pareto_k2 = c(1, 1), unif = c(0, 1), frechet_k1 = c(0, 1, 2),
  pareto_p1k2 = c(1, 0, 1), frechet_p2k1 = c(0, 0, 0.001, 2),
  gpd_k1 = c(0, 1, 0.1), norm_p12 = c(0, 1, 0, 1),
  gev_p123 = c(0, 1, 0, 0.01, 0.1, 0)
)

# Direct calls for the models the reference dispatch cannot run.
direct_simulate <- list(
  norm_p12 = function(p) rnorm(nx, mean = p[1] + p[2] * tt, sd = exp(p[3] + p[4] * tt)),
  gev_p123 = function(p) extraDistr::rgev(nx, mu = p[1] + p[2] * tt,
    sigma = exp(p[3] + p[4] * tt), xi = p[5] + p[6] * tt)
)
direct_predict <- list(
  gev_p1k3 = function(xx, p) qgev_p1k3_cp(xx, tt, n0 = n0, p = pp, kshape = p[4]),
  norm_p12 = function(xx, p) qnorm_p12_cp(xx, tt, tt, n01 = n0, n02 = n0, p = pp),
  gev_p123 = function(xx, p) qgev_p123_cp(xx, tt, tt, tt, n01 = n0, n02 = n0, n03 = n0, p = pp)
)
direct_ep <- list(
  norm_p12 = function(q, p) 1 - pnorm(q, mean = p[1] + p[2] * tt0, sd = exp(p[3] + p[4] * tt0)),
  gev_p123 = function(q, p) 1 - extraDistr::pgev(q, mu = p[1] + p[2] * tt0,
    sigma = exp(p[3] + p[4] * tt0), xi = p[5] + p[6] * tt0)
)

models <- c(
  "exp", "pareto_k2", "halfnorm", "unif", "norm", "norm_dmgs", "gnorm_k3",
  "lnorm", "lnorm_dmgs", "logis", "lst_k3", "cauchy", "gumbel", "frechet_k1",
  "weibull", "gev_k3", "exp_p1", "pareto_p1k2", "norm_p1", "lnorm_p1",
  "logis_p1", "lst_p1k3", "cauchy_p1", "gumbel_p1", "frechet_p2k1",
  "weibull_p2", "gev_p1k3", "norm_p12", "gamma", "invgamma", "invgauss",
  "gev", "gpd_k1", "gev_p1", "gev_p12", "gev_p123"
)
maxep_models <- c("gev", "gpd_k1", "gev_p1", "gev_p12")

set.seed(20261130L)
reltest_cases <- list()
for (model in models) {
  params <- if (!is.null(fixed_params[[model]])) fixed_params[[model]] else reltest_params(model, NA)
  for (it in seq_len(ntrials)) {
    src <- "reltest"
    xx <- if (!is.null(direct_simulate[[model]])) {
      src <- "direct"
      direct_simulate[[model]](params)
    } else {
      reltest_simulate(model, nx, tt, tt, tt, tt, params, minxi = -0.45, maxxi = 0.45)
    }
    if (!is.null(direct_predict[[model]])) {
      src <- "direct"
      pred0 <- suppressWarnings(direct_predict[[model]](xx, params))
      pred <- rbind(as.numeric(pred0$ml_quantiles), as.numeric(pred0$cp_quantiles))
      ml_max <- NULL
    } else {
      r <- suppressWarnings(reltest_predict(model, xx, tt, tt, tt, tt, n0, n0, n0, n0, pp, params,
        minxi = -10, maxxi = 10))
      pred <- r$pred
      ml_max <- r$ml_max
    }
    ep <- if (!is.null(direct_ep[[model]])) {
      rbind(direct_ep[[model]](pred[1, ], params), direct_ep[[model]](pred[2, ], params))
    } else {
      rbind(as.numeric(reltest_makeep(model, pred[1, ], tt0, tt0, tt0, tt0, params)),
            as.numeric(reltest_makeep(model, pred[2, ], tt0, tt0, tt0, tt0, params)))
    }
    case <- list(model = model, source = src, params = params, alpha = alpha,
      dataset = as.numeric(xx), ml_quantiles = pred[1, ], cp_quantiles = pred[2, ],
      ml_ep = ep[1, ], cp_ep = ep[2, ])
    if (model %in% maxep_models) {
      case$ml_max <- if (is.finite(ml_max)) ml_max else "Inf"
      case$maxep <- as.numeric(reltest_makemaxep(model, ml_max, tt0, tt0, tt0, tt0, params))
    }
    reltest_cases[[length(reltest_cases) + 1]] <- case
  }
}

# Variants of the ML row: unbiased variance (norm) and PWM (gev).
variant_cases <- list()
for (it in seq_len(ntrials)) {
  xx <- reltest_simulate("norm", nx, tt, tt, tt, tt, c(0, 1))
  r <- reltest_predict("norm", xx, tt, tt, tt, tt, n0, n0, n0, n0, pp, c(0, 1), unbiasedv = TRUE)
  variant_cases[[length(variant_cases) + 1]] <- list(model = "norm", variant = "unbiasedv",
    params = c(0, 1), alpha = alpha, dataset = as.numeric(xx), ml_quantiles = r$pred[1, ])
  xx <- reltest_simulate("gev", nx, tt, tt, tt, tt, c(0, 1, 0.1), minxi = -0.45, maxxi = 0.45)
  r <- suppressWarnings(reltest_predict("gev", xx, tt, tt, tt, tt, n0, n0, n0, n0, pp, c(0, 1, 0.1), pwm = TRUE))
  variant_cases[[length(variant_cases) + 1]] <- list(model = "gev", variant = "pwm",
    params = c(0, 1, 0.1), alpha = alpha, dataset = as.numeric(xx), ml_quantiles = r$pred[1, ])
}

# reltest2: uncentred predictor, prediction at the first point.
nx2 <- 50
tt2 <- (1:nx2) / nx2
reltest2_cases_out <- list()
for (model in c("gev", "gpd_k1", "gev_p1")) {
  params <- if (model == "gev_p1") c(0, 1, 1, 0.1) else c(0, 1, 0.1)
  cases <- reltest2_cases("gev", nx2, params)
  for (it in seq_len(ntrials)) {
    xx <- suppressWarnings(reltest2_simulate(model, nx2, tt2, params)$xx)
    pred <- suppressWarnings(reltest2_predict(model, xx, tt2, 1, pp, params, cases$case, cases$nmethods))
    ep <- t(sapply(seq_len(cases$nmethods), function(im) {
      as.numeric(reltest2_makeep(model, pred[im, ], tt2[1], params))
    }))
    reltest2_cases_out[[length(reltest2_cases_out) + 1]] <- list(model = model, params = params,
      alpha = alpha, nmethods = cases$nmethods, case = cases$case, dataset = as.numeric(xx),
      pred = pred, ep = ep)
  }
}

out <- list(
  reference_version = as.character(read.dcf("tools/fitdistcp-ref/DESCRIPTION")[1, "Version"]),
  nx = nx, reltest = reltest_cases, reltest_variants = variant_cases,
  nx2 = nx2, reltest2 = reltest2_cases_out
)
write_json(out, "tests/golden/r5_golden.json", digits = NA, auto_unbox = TRUE, pretty = TRUE)
# The R package tests read their own copy (the package is built without tests/golden).
invisible(file.copy("tests/golden/r5_golden.json",
  "crates/fitdistcp-r/tests/testthat/fixtures/r5_golden.json", overwrite = TRUE))
cat("wrote tests/golden/r5_golden.json:", length(reltest_cases), "reltest,",
    length(variant_cases), "variant,", length(reltest2_cases_out), "reltest2 cases\n")
