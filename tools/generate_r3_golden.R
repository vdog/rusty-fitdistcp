#!/usr/bin/env Rscript
# Generate reference fixtures for the Phase-R3 optional outputs:
# GEV PWM parameters/quantiles, GEV custom-prior quantiles, and the GPD
# `extramodels` quantiles (lp, lp2, dpi).
#
# Bootstrap output is not stored: the reference resamples through R's global
# RNG while the port uses its own explicit seeded stream.

local_lib <- "tools/Rlib"
if (dir.exists(local_lib)) .libPaths(c(normalizePath(local_lib), .libPaths()))
suppressPackageStartupMessages({
  library(extraDistr)
  requireNamespace("fExtremes")  # not attached: it masks extraDistr::qgev
  library(jsonlite)
})

ref_dir <- "tools/fitdistcp-ref/R"
for (f in sort(list.files(ref_dir, pattern = "[.]R$", full.names = TRUE))) source(f)

p <- c(0.01, 0.1, 0.5, 0.9, 0.99)

set.seed(20261129L)
gev_sets <- list(
  gev_pos = extraDistr::rgev(40, mu = 10, sigma = 2, xi = 0.2),
  gev_neg = extraDistr::rgev(60, mu = 0, sigma = 1, xi = -0.2),
  gev_gumbelish = extraDistr::rgev(50, mu = 5, sigma = 3, xi = 0.02)
)
gpd_sets <- list(
  gpd_pos = extraDistr::rgpd(40, mu = 0, sigma = 2, xi = 0.2),
  gpd_neg = extraDistr::rgpd(60, mu = 0, sigma = 1, xi = -0.15)
)

gev_cases <- lapply(names(gev_sets), function(nm) {
  x <- gev_sets[[nm]]
  lapply(c(0, -1, 0.5), function(cpr) {
    q <- qgev_cp(x, p, pwm = TRUE, extramodels = TRUE, customprior = cpr)
    list(
      name = nm, dataset = x, probabilities = p, customprior = cpr,
      ml_params = as.numeric(q$ml_params),
      pw_params = as.numeric(q$pw_params),
      pw_quantiles = as.numeric(q$pw_quantiles),
      custom_quantiles = as.numeric(q$custom_quantiles)
    )
  })
})
gev_cases <- do.call(c, gev_cases)

gpd_cases <- lapply(names(gpd_sets), function(nm) {
  x <- gpd_sets[[nm]]
  lapply(c(0, -1, 0.5), function(cpr) {
    q <- qgpd_k1_cp(x, p, kloc = 0, extramodels = TRUE, customprior = cpr)
    list(
      name = nm, dataset = x, probabilities = p, customprior = cpr, kloc = 0,
      ml_params = as.numeric(q$ml_params),
      lp_quantiles = as.numeric(q$lp_quantiles),
      lp2_quantiles = as.numeric(q$lp2_quantiles),
      dpi_quantiles = as.numeric(q$dpi_quantiles)
    )
  })
})
gpd_cases <- do.call(c, gpd_cases)

# norm_p12: Laplace-method quantiles (`extramodels = TRUE`).
np12_n <- 40L
np12_t1 <- seq(-1, 1, length.out = np12_n)
np12_t2 <- np12_t1 + 0.2 * np12_t1^2 + 0.17 * sin(9 * np12_t1)
np12_x <- 10 + 1.5 * np12_t1 + exp(0.2 + 0.4 * np12_t2) * rnorm(np12_n)
np12_p <- c(0.01, 0.1, 0.5, 0.9, 0.99)
np12_q <- qnorm_p12_cp(np12_x, np12_t1, np12_t2, t01 = 0.6, t02 = 0.4,
                       p = np12_p, extramodels = TRUE)
norm_p12_cases <- list(list(
  name = "norm_p12",
  dataset = np12_x, t1 = np12_t1, t2 = np12_t2, t01 = 0.6, t02 = 0.4,
  probabilities = np12_p,
  ml_params = as.numeric(np12_q$ml_params),
  ml_quantiles = as.numeric(np12_q$ml_quantiles),
  lp_quantiles = as.numeric(np12_q$lp_quantiles)
))

out <- list(
  reference_version = "0.2.3",
  gev = gev_cases,
  gpd = gpd_cases,
  norm_p12 = norm_p12_cases
)
writeLines(
  toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE),
  "tests/golden/r3_golden.json"
)
cat("wrote tests/golden/r3_golden.json\n")
