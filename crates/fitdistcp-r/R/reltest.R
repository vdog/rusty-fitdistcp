# Reliability testing (reference `002a_reltest.R`, `002b_reltest_libs.R`).
#
# R-level orchestration over the `q***_cp` bindings. The simulators and the
# true CDFs are written in base R so the package needs no extra imports.

reltest_models <- c(
  "exp", "pareto_k2", "halfnorm", "unif", "norm", "norm_dmgs", "gnorm_k3",
  "lnorm", "lnorm_dmgs", "logis", "lst_k3", "cauchy", "gumbel", "frechet_k1",
  "weibull", "gev_k3", "exp_p1", "pareto_p1k2", "norm_p1", "lnorm_p1",
  "logis_p1", "lst_p1k3", "cauchy_p1", "gumbel_p1", "frechet_p2k1",
  "weibull_p2", "gev_p1k3", "norm_p12", "lst_p12k3", "gamma", "invgamma",
  "invgauss", "gev", "gpd_k1", "gev_p1", "gev_p12", "gev_p123"
)

# Stale names used by the reference documentation for the same models.
reltest_aliases <- c(
  pareto_k1 = "pareto_k2", pareto_p1k3 = "pareto_p1k2", lst_p1k4 = "lst_p1k3",
  gev_p1k4 = "gev_p1k3", lst_p12k5 = "lst_p12k3"
)

reltest_maxep_models <- c("gev", "gpd_k1", "gev_p1", "gev_p12")

reltest_model <- function(model) {
  if (model %in% names(reltest_aliases)) model <- reltest_aliases[[model]]
  if (!(model %in% reltest_models)) {
    stop("unknown reltest model: ", model, call. = FALSE)
  }
  if (model == "lst_p12k3") {
    stop("reltest model lst_p12k3 is disabled in the reference and has no ",
         "q***_cp routine", call. = FALSE)
  }
  model
}

#' Default parameters for a `reltest` model
#'
#' @param model model name (see [reltest()]).
#' @param params parameter vector, or `NA` for the defaults.
#' @return Numeric vector of true parameters.
#' @keywords internal
reltest_params <- function(model = "exp", params = NA) {
  if (!is.na(params[1])) return(params)
  switch(model,
    exp = 1, pareto_k2 = c(1, 1), halfnorm = 1, unif = c(0, 1),
    norm = c(0, 1), norm_dmgs = c(0, 1), gnorm_k3 = c(0, 1, 4),
    lnorm = c(0, 1), lnorm_dmgs = c(0, 1), logis = c(0, 1),
    lst_k3 = c(0, 1, 10), cauchy = c(0, 1), gumbel = c(0, 1),
    frechet_k1 = c(0, 1, 2), weibull = c(1, 1), gev_k3 = c(0, 1, 0.1),
    exp_p1 = c(0, 1), pareto_p1k2 = c(1, 0, 1), norm_p1 = c(0, 1, 1),
    lnorm_p1 = c(0, 1, 1), logis_p1 = c(0, 1, 2), lst_p1k3 = c(0, 1, 1, 10),
    cauchy_p1 = c(0, 1, 2), gumbel_p1 = c(0, 1, 1),
    frechet_p2k1 = c(0, 0, 0.001, 2), weibull_p2 = c(2, 0, 0),
    gev_p1k3 = c(0, 1, 1, 0.1), norm_p12 = c(0, 1, 0, 1),
    gamma = c(1, 1), invgamma = c(1, 1), invgauss = c(2, 2),
    gev = c(0, 1, 0.1), gpd_k1 = c(0, 1, 0.1), gev_p1 = c(0, 1, 1, 0.1),
    gev_p12 = c(0, 0.0001, 0.01, 0.01, 0.1),
    gev_p123 = c(0, 1, 0, 0.01, 0.1, 0),
    stop("unknown reltest model: ", model, call. = FALSE)
  )
}

# --- true distributions (base R) -------------------------------------------

rt_pgev <- function(q, mu, sigma, xi) {
  z <- (q - mu) / sigma
  xi <- rep_len(xi, length(z))
  out <- numeric(length(z))
  g <- abs(xi) < 1e-12
  out[g] <- exp(-exp(-z[g]))
  u <- 1 + xi[!g] * z[!g]
  out[!g] <- ifelse(u > 0, exp(-pmax(u, 0)^(-1 / xi[!g])),
                    ifelse(xi[!g] > 0, 0, 1))
  out
}
rt_rgev <- function(n, mu, sigma, xi) {
  e <- -log(stats::runif(n))
  xi <- rep_len(xi, n)
  z <- ifelse(abs(xi) < 1e-12, -log(e), (e^(-xi) - 1) / ifelse(xi == 0, 1, xi))
  mu + sigma * z
}
rt_pgpd <- function(q, mu, sigma, xi) {
  z <- pmax((q - mu) / sigma, 0)
  if (abs(xi) < 1e-12) return(1 - exp(-z))
  1 - pmax(1 + xi * z, 0)^(-1 / xi)
}
rt_rgpd <- function(n, mu, sigma, xi) {
  u <- stats::runif(n)
  if (abs(xi) < 1e-12) return(mu - sigma * log(u))
  mu + sigma * (u^(-xi) - 1) / xi
}
rt_ppareto <- function(q, a, b) ifelse(q < b, 0, 1 - (b / q)^a)
rt_rpareto <- function(n, a, b) b * stats::runif(n)^(-1 / a)
rt_halfnorm_sd <- function(theta) sqrt(pi / 2) / theta
rt_pgnorm <- function(q, mu, alpha, beta) {
  0.5 + sign(q - mu) * stats::pgamma((abs(q - mu) / alpha)^beta, 1 / beta) / 2
}
rt_rgnorm <- function(n, mu, alpha, beta) {
  mu + sample(c(-1, 1), n, replace = TRUE) *
    alpha * stats::rgamma(n, shape = 1 / beta)^(1 / beta)
}
rt_pgumbel <- function(q, mu, sigma) exp(-exp(-(q - mu) / sigma))
rt_rgumbel <- function(n, mu, sigma) mu - sigma * log(-log(stats::runif(n)))
rt_pfrechet <- function(q, lambda, sigma, mu) {
  z <- (q - mu) / sigma
  ifelse(z > 0, exp(-pmax(z, 0)^(-lambda)), 0)
}
rt_rfrechet <- function(n, lambda, sigma, mu) {
  mu + sigma * (-log(stats::runif(n)))^(-1 / lambda)
}
rt_pinvgauss <- function(q, mean, shape) {
  out <- numeric(length(q))
  ok <- q > 0
  x <- q[ok]
  r <- sqrt(shape / x)
  out[ok] <- stats::pnorm(r * (x / mean - 1)) +
    exp(2 * shape / mean + stats::pnorm(-r * (x / mean + 1), log.p = TRUE))
  out
}
rt_rinvgauss <- function(n, mean, shape) {
  y <- stats::rnorm(n)^2
  x <- mean + mean^2 * y / (2 * shape) -
    mean / (2 * shape) * sqrt(4 * mean * shape * y + mean^2 * y^2)
  ifelse(stats::runif(n) <= mean / (mean + x), x, mean^2 / x)
}

# Redraw until the fitted shape, at every point `xihat` returns, lies in
# [minxi, maxxi] (reference `*_minmax`).
reltest_minmax <- function(draw, xihat, minxi, maxxi) {
  for (i in seq_len(1000L)) {
    xx <- draw()
    xi <- tryCatch(xihat(xx), error = function(e) NA_real_)
    if (all(is.finite(xi)) && all(xi >= minxi) && all(xi <= maxxi)) return(xx)
  }
  stop("reltest: no sample with fitted shape in [minxi, maxxi] after 1000 draws",
       call. = FALSE)
}

#' Random training data from one `reltest` model
#'
#' @param model model name (see [reltest()]).
#' @param nx length of the training data.
#' @param tt,tt1,tt2,tt3 predictor vectors.
#' @param params true parameters.
#' @param minxi,maxxi limits on the fitted EVT shape parameter.
#' @return Numeric vector of length `nx`.
#' @keywords internal
reltest_simulate <- function(model = "exp", nx = 20, tt, tt1, tt2, tt3, params,
                             minxi = -10, maxxi = 10) {
  p <- params
  n0 <- nx
  switch(model,
    exp = stats::rexp(nx, rate = p[1]),
    pareto_k2 = rt_rpareto(nx, a = p[2], b = p[1]),
    halfnorm = abs(stats::rnorm(nx, sd = rt_halfnorm_sd(p[1]))),
    unif = stats::runif(nx, min = p[1], max = p[2]),
    norm = , norm_dmgs = stats::rnorm(nx, mean = p[1], sd = p[2]),
    gnorm_k3 = rt_rgnorm(nx, mu = p[1], alpha = p[2], beta = 4),
    lnorm = , lnorm_dmgs = stats::rlnorm(nx, meanlog = p[1], sdlog = p[2]),
    logis = stats::rlogis(nx, location = p[1], scale = p[2]),
    lst_k3 = p[1] + p[2] * stats::rt(nx, df = p[3]),
    cauchy = stats::rcauchy(nx, location = p[1], scale = p[2]),
    gumbel = rt_rgumbel(nx, mu = p[1], sigma = p[2]),
    frechet_k1 = rt_rfrechet(nx, lambda = p[3], sigma = p[2], mu = p[1]),
    weibull = stats::rweibull(nx, shape = p[1], scale = p[2]),
    gev_k3 = rt_rgev(nx, mu = p[1], sigma = p[2], xi = p[3]),
    gamma = stats::rgamma(nx, shape = p[1], scale = p[2]),
    invgamma = p[2] / stats::rgamma(nx, shape = p[1]),
    invgauss = rt_rinvgauss(nx, mean = p[1], shape = p[2]),
    gev = reltest_minmax(
      function() rt_rgev(nx, p[1], p[2], p[3]),
      function(xx) qgev_cp(xx, 0.5)$ml_params[3], minxi, maxxi
    ),
    gpd_k1 = reltest_minmax(
      function() rt_rgpd(nx, p[1], p[2], p[3]),
      function(xx) qgpd_k1_cp(xx - p[1], 0.5)$ml_params[2], minxi, maxxi
    ),
    exp_p1 = stats::rexp(nx, rate = 1 / exp(p[1] + p[2] * tt)),
    pareto_p1k2 = rt_rpareto(nx, a = 1 / exp(p[2] + p[3] * tt), b = p[1]),
    norm_p1 = stats::rnorm(nx, mean = p[1] + p[2] * tt, sd = p[3]),
    lnorm_p1 = stats::rlnorm(nx, meanlog = p[1] + p[2] * tt, sdlog = p[3]),
    logis_p1 = stats::rlogis(nx, location = p[1] + p[2] * tt, scale = p[3]),
    lst_p1k3 = p[1] + p[2] * tt + p[3] * stats::rt(nx, df = p[4]),
    cauchy_p1 = stats::rcauchy(nx, location = p[1] + p[2] * tt, scale = p[3]),
    gumbel_p1 = rt_rgumbel(nx, mu = p[1] + p[2] * tt, sigma = p[3]),
    frechet_p2k1 = rt_rfrechet(nx, lambda = p[4],
                               sigma = exp(p[2] + p[3] * tt), mu = p[1]),
    weibull_p2 = stats::rweibull(nx, shape = p[1],
                                 scale = exp(p[2] + p[3] * tt)),
    gev_p1k3 = rt_rgev(nx, mu = p[1] + p[2] * tt, sigma = p[3], xi = p[4]),
    norm_p12 = stats::rnorm(nx, mean = p[1] + p[2] * tt1,
                            sd = exp(p[3] + p[4] * tt2)),
    gev_p1 = reltest_minmax(
      function() rt_rgev(nx, p[1] + p[2] * tt1, p[3], p[4]),
      function(xx) qgev_p1_cp(xx, tt1, NA, n0, 0.5)$ml_params[4], minxi, maxxi
    ),
    gev_p12 = reltest_minmax(
      function() rt_rgev(nx, p[1] + p[2] * tt1, exp(p[3] + p[4] * tt2), p[5]),
      function(xx) {
        qgev_p12_cp(xx, tt1, tt2, NA, NA, n0, n0, 0.5)$ml_params[5]
      }, minxi, maxxi
    ),
    gev_p123 = reltest_minmax(
      function() {
        rt_rgev(nx, p[1] + p[2] * tt1, exp(p[3] + p[4] * tt2),
                p[5] + p[6] * tt3)
      },
      function(xx) {
        par <- qgev_p123_cp(xx, tt1, tt2, tt3, n01 = n0, n02 = n0, n03 = n0,
                            p = 0.5)$ml_params
        par[5] + par[6] * tt3
      }, minxi, maxxi
    ),
    stop("unknown reltest model: ", model, call. = FALSE)
  )
}

#' ML and CP quantile predictions for one `reltest` sample
#'
#' @param xx training data.
#' @param n0,n10,n20,n30 index of the prediction point in each predictor.
#' @param pp probabilities at which to predict quantiles.
#' @param dmgs logical: also return the calibrating-prior quantiles.
#' @param debug,aderivs accepted for reference compatibility; the Rust core
#'   has no debug output and always uses analytic derivatives.
#' @param unbiasedv logical: use the unbiased-variance normal instead of
#'   maximum likelihood (model `norm`).
#' @param pwm logical: use PWM instead of maximum likelihood (model `gev`).
#' @param minxi,maxxi accepted for reference compatibility; the shape limits
#'   are applied when the training data are simulated.
#' @inheritParams reltest_simulate
#' @return List with `pred` (methods by probabilities) and `ml_max`.
#' @keywords internal
reltest_predict <- function(model, xx, tt, tt1, tt2, tt3, n0, n10, n20, n30,
                            pp, params, dmgs = TRUE, debug = FALSE,
                            aderivs = TRUE, unbiasedv = FALSE, pwm = FALSE,
                            minxi = -10, maxxi = 10) {
  shift <- 0
  pred0 <- switch(model,
    exp = qexp_cp(xx, pp),
    pareto_k2 = qpareto_k2_cp(xx, pp, kscale = params[1]),
    halfnorm = qhalfnorm_cp(xx, pp),
    unif = qunif_cp(xx, pp),
    norm = qnorm_cp(xx, pp),
    norm_dmgs = qnorm_dmgs_cp(xx, pp),
    lnorm = qlnorm_cp(xx, pp),
    lnorm_dmgs = qlnorm_dmgs_cp(xx, pp),
    gnorm_k3 = qgnorm_k3_cp(xx, pp, kbeta = 4),
    logis = qlogis_cp(xx, pp),
    lst_k3 = qlst_k3_cp(xx, pp, kdf = params[3]),
    cauchy = qcauchy_cp(xx, pp),
    gumbel = qgumbel_cp(xx, pp),
    frechet_k1 = qfrechet_k1_cp(xx, pp, kloc = params[1]),
    weibull = qweibull_cp(xx, pp),
    gev_k3 = qgev_k3_cp(xx, pp, kshape = params[3]),
    exp_p1 = qexp_p1_cp(xx, tt, n0 = n0, p = pp),
    pareto_p1k2 = qpareto_p1k2_cp(xx, tt, n0 = n0, p = pp, kscale = params[1]),
    norm_p1 = qnorm_p1_cp(xx, tt, NA, n0, pp),
    lnorm_p1 = qlnorm_p1_cp(xx, tt, n0 = n0, p = pp),
    logis_p1 = qlogis_p1_cp(xx, tt, n0 = n0, p = pp),
    lst_p1k3 = qlst_p1k3_cp(xx, tt, n0 = n0, p = pp, kdf = params[4]),
    cauchy_p1 = qcauchy_p1_cp(xx, tt, n0 = n0, p = pp),
    gumbel_p1 = qgumbel_p1_cp(xx, tt, n0 = n0, p = pp),
    frechet_p2k1 = qfrechet_p2k1_cp(xx, tt, n0 = n0, p = pp, kloc = params[1]),
    weibull_p2 = qweibull_p2_cp(xx, tt, n0 = n0, p = pp),
    gev_p1k3 = qgev_p1k3_cp(xx, tt, n0 = n0, p = pp, kshape = params[4]),
    norm_p12 = qnorm_p12_cp(xx, tt1, tt2, n01 = n10, n02 = n20, p = pp),
    gamma = qgamma_cp(xx, pp),
    invgamma = qinvgamma_cp(xx, pp),
    invgauss = qinvgauss_cp(xx, pp),
    gev = qgev_cp(xx, pp, pwm = pwm),
    gpd_k1 = {
      # The binding fixes the GPD location at 0, so shift by `kloc`.
      shift <- params[1]
      qgpd_k1_cp(xx - shift, pp)
    },
    gev_p1 = qgev_p1_cp(xx, tt1, NA, n10, pp),
    gev_p12 = qgev_p12_cp(xx, tt1, tt2, NA, NA, n10, n20, pp),
    gev_p123 = qgev_p123_cp(xx, tt1, tt2, tt3, n01 = n10, n02 = n20,
                            n03 = n30, p = pp),
    stop("unknown reltest model: ", model, call. = FALSE)
  )

  pred <- matrix(0, 2, length(pp))
  pred[1, ] <- pred0$ml_quantiles + shift
  if (unbiasedv) {
    if (model != "norm") stop("unbiasedv is only available for model norm",
                              call. = FALSE)
    pred[1, ] <- stats::qnorm(pp, mean = mean(xx), sd = stats::sd(xx))
  }
  if (pwm) {
    if (model != "gev") stop("pwm is only available for model gev",
                             call. = FALSE)
    pred[1, ] <- pred0$pw_quantiles
  }
  if (dmgs) pred[2, ] <- pred0$cp_quantiles + shift

  ml_max <- "Only available for some EVT models"
  if (model %in% reltest_maxep_models) {
    ml_max <- if (model == "gpd_k1") {
      # Upper end point of the fitted GPD (infinite unless the shape < 0).
      xi <- pred0$ml_params[2]
      if (xi < 0) shift - pred0$ml_params[1] / xi else Inf
    } else {
      pred0$ml_max
    }
  }
  list(pred = pred, ml_max = ml_max)
}

reltest_truecdf <- function(model, q, tt0, tt10, tt20, tt30, params) {
  p <- params
  switch(model,
    exp = stats::pexp(q, rate = p[1]),
    pareto_k2 = rt_ppareto(q, a = p[2], b = p[1]),
    halfnorm = pmax(2 * stats::pnorm(q, sd = rt_halfnorm_sd(p[1])) - 1, 0),
    unif = stats::punif(q, min = p[1], max = p[2]),
    norm = , norm_dmgs = stats::pnorm(q, mean = p[1], sd = p[2]),
    gnorm_k3 = rt_pgnorm(q, mu = p[1], alpha = p[2], beta = 4),
    lnorm = , lnorm_dmgs = stats::plnorm(q, meanlog = p[1], sdlog = p[2]),
    logis = stats::plogis(q, location = p[1], scale = p[2]),
    lst_k3 = stats::pt((q - p[1]) / p[2], df = p[3]),
    cauchy = stats::pcauchy(q, location = p[1], scale = p[2]),
    gumbel = rt_pgumbel(q, mu = p[1], sigma = p[2]),
    frechet_k1 = rt_pfrechet(q, lambda = p[3], sigma = p[2], mu = p[1]),
    weibull = stats::pweibull(q, shape = p[1], scale = p[2]),
    gev_k3 = , gev = rt_pgev(q, mu = p[1], sigma = p[2], xi = p[3]),
    exp_p1 = stats::pexp(q, rate = 1 / exp(p[1] + p[2] * tt0)),
    pareto_p1k2 = rt_ppareto(q, a = 1 / exp(p[2] + p[3] * tt0), b = p[1]),
    norm_p1 = stats::pnorm(q, mean = p[1] + p[2] * tt0, sd = p[3]),
    lnorm_p1 = stats::plnorm(q, meanlog = p[1] + p[2] * tt0, sdlog = p[3]),
    logis_p1 = stats::plogis(q, location = p[1] + p[2] * tt0, scale = p[3]),
    lst_p1k3 = stats::pt((q - p[1] - p[2] * tt0) / p[3], df = p[4]),
    cauchy_p1 = stats::pcauchy(q, location = p[1] + p[2] * tt0, scale = p[3]),
    gumbel_p1 = rt_pgumbel(q, mu = p[1] + p[2] * tt0, sigma = p[3]),
    frechet_p2k1 = rt_pfrechet(q, lambda = p[4],
                               sigma = exp(p[2] + p[3] * tt0), mu = p[1]),
    weibull_p2 = stats::pweibull(q, shape = p[1],
                                 scale = exp(p[2] + p[3] * tt0)),
    gev_p1k3 = , gev_p1 = rt_pgev(q, mu = p[1] + p[2] * tt0, sigma = p[3],
                                  xi = p[4]),
    norm_p12 = stats::pnorm(q, mean = p[1] + p[2] * tt10,
                            sd = exp(p[3] + p[4] * tt20)),
    gamma = stats::pgamma(q, shape = p[1], scale = p[2]),
    invgamma = stats::pgamma(p[2] / q, shape = p[1], lower.tail = FALSE),
    invgauss = rt_pinvgauss(q, mean = p[1], shape = p[2]),
    gpd_k1 = rt_pgpd(q, mu = p[1], sigma = p[2], xi = p[3]),
    gev_p12 = rt_pgev(q, mu = p[1] + p[2] * tt10,
                      sigma = exp(p[3] + p[4] * tt20), xi = p[5]),
    gev_p123 = rt_pgev(q, mu = p[1] + p[2] * tt10,
                       sigma = exp(p[3] + p[4] * tt20),
                       xi = p[5] + p[6] * tt30),
    stop("unknown reltest model: ", model, call. = FALSE)
  )
}

#' True exceedance probabilities of predicted quantiles
#'
#' @param pred1 quantile predictions.
#' @param tt0,tt10,tt20,tt30 predictor values at the prediction point.
#' @inheritParams reltest_simulate
#' @return Numeric vector of exceedance probabilities.
#' @keywords internal
reltest_makeep <- function(model, pred1, tt0, tt10, tt20, tt30, params) {
  1 - reltest_truecdf(model, pred1, tt0, tt10, tt20, tt30, params)
}

#' True exceedance probability of the predicted maximum (EVT models)
#'
#' @param ml_max predicted upper end point.
#' @inheritParams reltest_makeep
#' @return Exceedance probability.
#' @keywords internal
reltest_makemaxep <- function(model, ml_max, tt0, tt10, tt20, tt30, params) {
  1 - reltest_truecdf(model, ml_max, tt0, tt10, tt20, tt30, params)
}

#' Evaluation of reliability for the `q***_cp` routines
#'
#' Uses simulations to evaluate the reliability of the maximum-likelihood and
#' calibrating-prior predictive quantiles (reference `reltest`).
#'
#' @param model which distribution to test: one of `exp`, `pareto_k2`,
#'   `halfnorm`, `unif`, `norm`, `norm_dmgs`, `gnorm_k3`, `lnorm`,
#'   `lnorm_dmgs`, `logis`, `lst_k3`, `cauchy`, `gumbel`, `frechet_k1`,
#'   `weibull`, `gev_k3`, `exp_p1`, `pareto_p1k2`, `norm_p1`, `lnorm_p1`,
#'   `logis_p1`, `lst_p1k3`, `cauchy_p1`, `gumbel_p1`, `frechet_p2k1`,
#'   `weibull_p2`, `gev_p1k3`, `norm_p12`, `gamma`, `invgamma`, `invgauss`,
#'   `gev`, `gpd_k1`, `gev_p1`, `gev_p12`, `gev_p123`. `lst_p12k3` is listed by
#'   the reference but disabled there, and raises an error.
#' @param ntrials number of trials per repeat.
#' @param nrepeats number of complete repeats of the test.
#' @param nx length of the training data.
#' @param params true parameter values (`NA` for the model defaults).
#' @param alpha exceedance probabilities at which to test.
#' @param plotflag logical: draw the nine-panel plot ([testppm_plot()]).
#' @param verbose logical: report progress with messages.
#' @param dmgs logical: include the calibrating-prior predictions.
#' @param debug,aderivs accepted for reference compatibility and ignored.
#' @param unbiasedv logical: unbiased variance instead of maximum likelihood
#'   (model `norm`).
#' @param pwm logical: PWM instead of maximum likelihood (model `gev`).
#' @param minxi,maxxi limits on the fitted shape parameter of the simulated
#'   training data for `gev`, `gpd_k1`, `gev_p1`, `gev_p12` and `gev_p123`.
#' @return A list with `nmethods`, `alpha`, `freqexceeded` (methods by repeats
#'   by `alpha`) and `maxfreqexceeded` (one value per repeat, non-zero only
#'   for `gev`, `gpd_k1`, `gev_p1` and `gev_p12`).
#' @export
reltest <- function(model = "exp", ntrials = 1000, nrepeats = 3, nx = 20,
                    params = NA, alpha = seq(0.005, 0.995, 0.005),
                    plotflag = TRUE, verbose = TRUE, dmgs = TRUE,
                    debug = FALSE, aderivs = TRUE, unbiasedv = FALSE,
                    pwm = FALSE, minxi = -10, maxxi = 10) {
  model <- reltest_model(model)
  pp <- 1 - alpha
  nalpha <- length(alpha)
  tt <- seq_len(nx) / nx
  tt <- tt - mean(tt)
  n0 <- nx
  tt1 <- tt2 <- tt3 <- tt
  tt0 <- tt[n0]
  params <- reltest_params(model, params)
  nmethods <- if (dmgs) 2 else 1
  hasmax <- model %in% reltest_maxep_models

  epsum <- array(0, c(nmethods, nrepeats, nalpha))
  maxepsum <- array(0, c(nrepeats))
  if (verbose) message("\nmodel=", model)
  for (ir in seq_len(nrepeats)) {
    if (verbose) message(" \nrepeat:", ir)
    for (it in seq_len(ntrials)) {
      if (verbose) message(it)
      xx <- reltest_simulate(model, nx, tt, tt1, tt2, tt3, params,
                             minxi = minxi, maxxi = maxxi)
      pred <- reltest_predict(model, xx, tt, tt1, tt2, tt3, n0, n10 = n0,
                              n20 = n0, n30 = n0, pp, params, dmgs = dmgs,
                              debug = debug, aderivs = aderivs,
                              unbiasedv = unbiasedv, pwm = pwm,
                              minxi = minxi, maxxi = maxxi)
      for (im in seq_len(nmethods)) {
        epsum[im, ir, ] <- epsum[im, ir, ] +
          reltest_makeep(model, pred$pred[im, ], tt0, tt0, tt0, tt0, params)
      }
      if (hasmax) {
        maxepsum[ir] <- maxepsum[ir] +
          reltest_makemaxep(model, pred$ml_max, tt0, tt0, tt0, tt0, params)
      }
    }
  }
  freqexceeded <- epsum / ntrials
  maxfreqexceeded <- maxepsum / ntrials

  if (plotflag) {
    testppm_plot(model, ntrials, nrepeats, nx, params, nmethods, alpha,
                 freqexceeded)
  }
  list(nmethods = nmethods, alpha = alpha, freqexceeded = freqexceeded,
       maxfreqexceeded = maxfreqexceeded)
}
