# Reliability testing of the extra prediction methods (reference
# `003a_reltest2.R`, `003b_reltest2_libs.R`).

reltest2_models <- c("gev", "gpd_k1", "gev_p1")

#' Number of methods and plot case for a `reltest2` model
#'
#' The reference also lists experimental `*_ppm` models here; those are not
#' ported, so every supported model has five methods and case 1.
#' @param model,nx,params as for [reltest2()].
#' @return List with `nmethods` and `case`.
#' @keywords internal
reltest2_cases <- function(model = "gev", nx = 50, params) {
  list(nmethods = 5, case = 1)
}

#' Random training data for one `reltest2` model
#'
#' Redraws until the fitted shape parameter lies in `[-0.45, 0.45]`.
#' @param model,nx,params as for [reltest2()].
#' @param tt predictor vector.
#' @return List with `xx`, `rh_ml_flag` and `cp_flag`.
#' @keywords internal
reltest2_simulate <- function(model = "gev", nx = 50, tt, params) {
  p <- params
  xx <- switch(model,
    gev = reltest_minmax(
      function() rt_rgev(nx, p[1], p[2], p[3]),
      function(xx) qgev_cp(xx, 0.5)$ml_params[3], -0.45, 0.45
    ),
    gpd_k1 = reltest_minmax(
      function() rt_rgpd(nx, p[1], p[2], p[3]),
      # As in the reference, the shape check fits with the true location.
      function(xx) qgpd_k1_cp(xx - p[1], 0.5)$ml_params[2], -0.45, 0.45
    ),
    gev_p1 = reltest_minmax(
      function() rt_rgev(nx, p[1] + p[2] * tt, p[3], p[4]),
      function(xx) qgev_p1_cp(xx, tt, NA, 1, 0.5)$ml_params[4], -0.45, 0.45
    )
  )
  list(xx = xx, rh_ml_flag = TRUE, cp_flag = TRUE)
}

#' Predictions for one `reltest2` sample
#'
#' Rows are `flat`, `jp`, `ml`, `rh_ml`, `cp`. As in the reference, only the
#' `ml` and `cp` rows are filled; the other three are left at zero.
#' @param xx training data.
#' @param n0 index of the prediction point in `tt`.
#' @param pp probabilities at which to predict quantiles.
#' @param case,nmethods from [reltest2_cases()].
#' @inheritParams reltest2_simulate
#' @return Matrix of predictions (methods by probabilities).
#' @keywords internal
reltest2_predict <- function(model = "gev", xx, tt, n0, pp, params, case,
                             nmethods) {
  pred0 <- switch(model,
    gev = qgev_cp(xx, pp, extramodels = TRUE),
    gpd_k1 = qgpd_k1_cp(xx, pp, extramodels = TRUE),
    gev_p1 = qgev_p1_cp(xx, tt, NA, n0, pp)
  )
  pred <- matrix(0, nmethods, length(pp))
  pred[3, ] <- pred0$ml_quantiles
  pred[5, ] <- pred0$cp_quantiles
  pred
}

#' True exceedance probabilities for `reltest2` predictions
#'
#' @param pred1 quantile predictions.
#' @param tt0 predictor value at the prediction point.
#' @inheritParams reltest2_simulate
#' @return Numeric vector of exceedance probabilities.
#' @keywords internal
reltest2_makeep <- function(model, pred1, tt0, params) {
  1 - reltest_truecdf(model, pred1, tt0, tt0, tt0, tt0, params)
}

#' Reliability of the extra prediction methods for the EVT models
#'
#' Reference `reltest2`: the same simulation as [reltest()] for `gev`,
#' `gpd_k1` and `gev_p1`, reported for five prediction methods (`flat`, `jp`,
#' `ml`, `rh_ml`, `cp`). The reference fills only the `ml` and `cp` rows and
#' leaves the others at a zero prediction; this port does the same.
#'
#' @param model one of `gev`, `gpd_k1`, `gev_p1`.
#' @param params true parameter values: three for `gev` (location, scale,
#'   shape) and `gpd_k1` (location, scale, shape; the fit assumes location
#'   0), four for `gev_p1` (intercept, slope, scale, shape).
#' @param plotflag logical: draw the nine-panel plot ([reltest2_plot()]).
#' @inheritParams reltest
#' @return A list with `nmethods`, `alpha` and `freqexceeded` (methods by
#'   repeats by `alpha`).
#' @export
reltest2 <- function(model = "gev", ntrials = 100, nrepeats = 3, nx = 50,
                     params = c(0, 1, 0), alpha = seq(0.005, 0.995, 0.005),
                     plotflag = TRUE, verbose = TRUE) {
  if (!(model %in% reltest2_models)) {
    stop("unknown reltest2 model: ", model, call. = FALSE)
  }
  nparams <- if (model == "gev_p1") 4 else 3
  if (length(params) != nparams) {
    stop("reltest2 model ", model, " needs ", nparams, " params", call. = FALSE)
  }
  pp <- 1 - alpha
  nalpha <- length(alpha)
  tt <- seq_len(nx) / nx
  n0 <- 1
  tt0 <- tt[n0]
  cases <- reltest2_cases(model, nx, params)
  nmethods <- cases$nmethods
  case <- cases$case
  if (verbose) message("nmethods=", nmethods)
  if (verbose) message("case=", case)

  epsum <- array(0, c(nmethods, nrepeats, nalpha))
  if (verbose) message("model=", model)
  for (ir in seq_len(nrepeats)) {
    if (verbose) message(" \nrepeat:", ir)
    for (it in seq_len(ntrials)) {
      if (verbose) message(it)
      xx <- reltest2_simulate(model, nx, tt, params)$xx
      pred <- reltest2_predict(model, xx, tt, n0, pp, params, case, nmethods)
      for (im in seq_len(nmethods)) {
        epsum[im, ir, ] <- epsum[im, ir, ] +
          reltest2_makeep(model, pred[im, ], tt0, params)
      }
    }
  }
  freqexceeded <- epsum / ntrials

  if (plotflag) {
    reltest2_plot(model, ntrials, nrepeats, nx, params, nmethods, alpha,
                  freqexceeded, case)
  }
  list(nmethods = nmethods, alpha = alpha, freqexceeded = freqexceeded)
}
