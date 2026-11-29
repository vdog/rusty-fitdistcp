#!/usr/bin/env Rscript
# Generate reference posterior-sampling fixtures for Phase 2.
#
# The reference implementation uses Northrop's `rust` package through R's
# process-global RNG. Every reference call below is preceded by set.seed() so
# the fixture is reproducible. Raw samples are not stored: the Rust port uses
# its own explicit seeded stream, so only Monte-Carlo summary statistics and
# predictive outputs are compared.

local_lib <- "tools/Rlib"
if (dir.exists(local_lib)) .libPaths(c(normalizePath(local_lib), .libPaths()))
suppressPackageStartupMessages({
  library(rust)
  library(extraDistr)
  library(jsonlite)
})

ref_dir <- "tools/fitdistcp-ref/R"
for (f in sort(list.files(ref_dir, pattern = "[.]R$", full.names = TRUE))) source(f)

nru <- 10000L
p <- c(0.1, 0.5, 0.9)
seed0 <- 20251129L

y_general <- c(
  9.13, 11.42, 8.77, 10.55, 12.31, 9.88, 7.94, 10.02, 11.77, 9.41,
  10.93, 8.21, 12.05, 10.66, 9.02, 11.18, 8.55, 10.34, 9.71, 11.90,
  7.63, 10.81, 9.29, 12.44, 8.98, 10.17, 11.53, 9.60, 10.72, 8.40
)
y_positive <- c(
  0.42, 1.87, 0.95, 3.21, 0.61, 2.44, 1.13, 0.78, 4.02, 1.55,
  0.33, 2.91, 1.02, 0.69, 3.77, 1.34, 0.51, 2.18, 0.88, 1.96,
  0.27, 3.45, 1.21, 0.74, 2.63, 1.08, 0.46, 4.31, 1.72, 0.93
)
t_p1 <- c(
  -1.21, 0.44, -0.87, 1.33, -0.15, 0.92, -1.55, 0.28, 1.71, -0.63,
   0.05, -1.02, 1.18, -0.39, 0.77, -1.44, 0.61, -0.08, 1.49, -0.91,
   0.22, -1.28, 0.98, -0.52, 1.05, -0.71, 0.36, -1.11, 0.83, -0.24
)
t2_p12 <- 0.8 + 0.35 * t_p1 + 0.08 * scale(seq_along(t_p1))[, 1]

x_p1 <- c(
  -0.6496620155, 0.8595188103, 1.5996735378, -0.4879222534, 1.9369990537,
  0.5352789761, 0.1026214406, -0.2352828067, -0.0578378077, 1.7340061048,
  0.5586518301, 0.0761553670, 0.7009911053, -0.1419008138, 0.2951846923,
  0.6210626814, 0.0392157115, -1.3732915540, -0.0947370485, 0.9500258630,
  1.4342303601, 0.9058821048, 0.7540360796, 1.5581120538, 0.1332782097,
  2.5242109543, 1.2288074482, 0.6133552910, 3.7228621117, 1.1994391429,
  -1.1647550833, 2.1560221466, 1.3467321649, 1.6192740351, 2.2680367239,
  2.0191888598, 1.2164931186, 1.1718289697, 1.0419927261, -0.3171065633
)
t_p1_gev <- seq(0.025, 1, 0.025)
x_p12 <- c(
  -0.004062, -0.004153, 0.003594, 0.036799, -0.027316, 0.052595,
  0.079845, 0.021851, 0.019671, -0.108012, -0.058404, -0.072761,
  0.042236, -0.024873, 0.074245, 0.001459, 0.065734, 0.348805,
  -0.034306, 0.103267, 0.227079, -0.111589, 0.061861, -0.181713,
  -0.095877, -0.042814, -0.458540, -0.047424, 0.226922, -0.072209,
  -0.001204, 0.059860, 0.005302, -0.191322, 0.229197, 0.111349,
  0.210852, -0.309460, 0.162387, -0.044592, 0.263183, 0.115944,
  0.235440, 0.052967, 0.037623, 0.260001, -0.684387, 0.000933,
  0.216461, 0.182584
)
t1_p12 <- 0.1 * seq_len(50) / 50
t2_p12 <- 0.2 * seq_len(50) / 50

theta_summary <- function(th) {
  list(
    mean = as.numeric(colMeans(th)),
    sd = as.numeric(apply(th, 2, sd)),
    q10 = as.numeric(apply(th, 2, quantile, probs = 0.1, names = FALSE)),
    q50 = as.numeric(apply(th, 2, quantile, probs = 0.5, names = FALSE)),
    q90 = as.numeric(apply(th, 2, quantile, probs = 0.9, names = FALSE))
  )
}

make_case <- function(name, x, qfun, dfun, pfun, tfun, ygrid) {
  cat("case", name, "\n")
  seed <- seed0 + match(name, c("norm", "expon", "lnorm", "gumbel", "weibull", "gamma", "gev", "gpd_k1", "norm_p1", "gev_p1", "gev_p12"))
  set.seed(seed); q <- qfun()
  set.seed(seed); d <- dfun()
  set.seed(seed); pc <- pfun()
  set.seed(seed); th <- tfun()$theta_samples
  list(
    model = name,
    dataset = as.numeric(x),
    grid = as.numeric(ygrid),
    probabilities = p,
    ru_nsamples = nru,
    seed = seed,
    ru_quantiles = as.numeric(q$ru_quantiles),
    ru_pdf = as.numeric(d$ru_pdf),
    ru_cdf = as.numeric(pc$ru_cdf),
    theta_summary = theta_summary(th)
  )
}

cases <- list()
cases$norm <- make_case("norm", y_general,
  function() qnorm_cp(y_general, p, rust = TRUE, nrust = nru),
  function() dnorm_cp(y_general, y_general[c(5, 15, 25)], rust = TRUE, nrust = nru),
  function() pnorm_cp(y_general, y_general[c(5, 15, 25)], rust = TRUE, nrust = nru),
  function() tnorm_cp("rust", nru, y_general), y_general[c(5, 15, 25)])
cases$expon <- make_case("expon", y_positive,
  function() qexp_cp(y_positive, p, rust = TRUE, nrust = nru),
  function() dexp_cp(y_positive, y_positive[c(5, 15, 25)], rust = TRUE, nrust = nru),
  function() pexp_cp(y_positive, y_positive[c(5, 15, 25)], rust = TRUE, nrust = nru),
  function() texp_cp(nru, y_positive), y_positive[c(5, 15, 25)])
cases$lnorm <- make_case("lnorm", y_positive,
  function() qlnorm_cp(y_positive, p, rust = TRUE, nrust = nru),
  function() dlnorm_cp(y_positive, y_positive[c(5, 15, 25)], rust = TRUE, nrust = nru),
  function() plnorm_cp(y_positive, y_positive[c(5, 15, 25)], rust = TRUE, nrust = nru),
  function() tlnorm_cp(nru, y_positive), y_positive[c(5, 15, 25)])
cases$gumbel <- make_case("gumbel", y_general,
  function() qgumbel_cp(y_general, p, rust = TRUE, nrust = nru),
  function() dgumbel_cp(y_general, y_general[c(5, 15, 25)], rust = TRUE, nrust = nru),
  function() pgumbel_cp(y_general, y_general[c(5, 15, 25)], rust = TRUE, nrust = nru),
  function() tgumbel_cp(nru, y_general), y_general[c(5, 15, 25)])
cases$weibull <- make_case("weibull", y_positive,
  function() qweibull_cp(y_positive, p, rust = TRUE, nrust = nru),
  function() dweibull_cp(y_positive, y_positive[c(5, 15, 25)], rust = TRUE, nrust = nru),
  function() pweibull_cp(y_positive, y_positive[c(5, 15, 25)], rust = TRUE, nrust = nru),
  function() tweibull_cp(nru, y_positive), y_positive[c(5, 15, 25)])
cases$gamma <- make_case("gamma", y_positive,
  function() qgamma_cp(y_positive, p, rust = TRUE, nrust = nru),
  function() dgamma_cp(y_positive, y_positive[c(5, 15, 25)], rust = TRUE, nrust = nru),
  function() pgamma_cp(y_positive, y_positive[c(5, 15, 25)], rust = TRUE, nrust = nru),
  function() tgamma_cp(nru, y_positive), y_positive[c(5, 15, 25)])
cases$gev <- make_case("gev", y_general,
  function() qgev_cp(y_general, p, rust = TRUE, nrust = nru),
  function() dgev_cp(y_general, y_general[c(5, 15, 25)], rust = TRUE, nrust = nru),
  function() pgev_cp(y_general, y_general[c(5, 15, 25)], rust = TRUE, nrust = nru),
  function() tgev_cp("rust", nru, y_general), y_general[c(5, 15, 25)])
cases$gpd_k1 <- make_case("gpd_k1", y_positive,
  function() qgpd_k1_cp(y_positive, p, rust = TRUE, nrust = nru),
  function() dgpd_k1_cp(y_positive, y_positive[c(5, 15, 25)], rust = TRUE, nrust = nru),
  function() pgpd_k1_cp(y_positive, y_positive[c(5, 15, 25)], rust = TRUE, nrust = nru),
  function() tgpd_k1_cp(nru, y_positive), y_positive[c(5, 15, 25)])
cases$norm_p1 <- make_case("norm_p1", y_general,
  function() qnorm_p1_cp(y_general, t_p1, t0 = 0.2, p = p, rust = TRUE, nrust = nru),
  function() dnorm_p1_cp(y_general, t_p1, t0 = 0.2, y = y_general[c(5, 15, 25)], rust = TRUE, nrust = nru),
  function() pnorm_p1_cp(y_general, t_p1, t0 = 0.2, y = y_general[c(5, 15, 25)], rust = TRUE, nrust = nru),
  function() tnorm_p1_cp(nru, y_general, t_p1), y_general[c(5, 15, 25)])
cases$gev_p1 <- make_case("gev_p1", x_p1,
  function() qgev_p1_cp(x_p1, t_p1_gev, t0 = max(t_p1_gev), p = p, rust = TRUE, nrust = nru),
  function() dgev_p1_cp(x_p1, t_p1_gev, t0 = max(t_p1_gev), y = x_p1[c(5, 15, 20)], rust = TRUE, nrust = nru),
  function() pgev_p1_cp(x_p1, t_p1_gev, t0 = max(t_p1_gev), y = x_p1[c(5, 15, 20)], rust = TRUE, nrust = nru),
  function() tgev_p1_cp(nru, x_p1, t_p1_gev), x_p1[c(5, 15, 20)])
cases$gev_p12 <- make_case("gev_p12", x_p12,
  function() qgev_p12_cp(x_p12, t1_p12, t2_p12, t01 = max(t1_p12), t02 = max(t2_p12), p = p, rust = TRUE, nrust = nru),
  function() dgev_p12_cp(x_p12, t1_p12, t2_p12, t01 = max(t1_p12), t02 = max(t2_p12), y = x_p12[c(5, 25, 50)], rust = TRUE, nrust = nru),
  function() pgev_p12_cp(x_p12, t1_p12, t2_p12, t01 = max(t1_p12), t02 = max(t2_p12), y = x_p12[c(5, 25, 50)], rust = TRUE, nrust = nru),
  function() tgev_p12_cp(nru, x_p12, t1_p12, t2_p12), x_p12[c(5, 25, 50)])

# Add the predictors after case construction so they do not contaminate `dataset`.
cases$norm_p1$t <- t_p1
cases$gev_p1$t <- t_p1_gev
cases$gev_p12$t1 <- t1_p12
cases$gev_p12$t2 <- t2_p12
cases$gev_p12$t01 <- max(t1_p12)
cases$gev_p12$t02 <- max(t2_p12)
cases$norm_p1$t0 <- 0.2
cases$gev_p1$t0 <- max(t_p1_gev)

out <- list(
  description = "Reference fitdistcp/rust posterior-sampling fixtures; summary statistics only, fixed seeds",
  generator = "tools/generate_ru_golden.R",
  rust_package_version = as.character(utils::packageVersion("rust")),
  cases = cases
)
write_json(out, "tests/golden/ru_golden.json", pretty = TRUE, digits = 15, auto_unbox = TRUE)
cat("wrote tests/golden/ru_golden.json with", length(cases), "cases\n")
