# Phase R3 optional outputs: bootstrap, PWM, custom prior, and GPD extramodels.

gev_x <- c(
  9.13, 11.42, 8.77, 10.55, 12.31, 9.88, 7.94, 10.02, 11.77, 9.41,
  10.93, 8.21, 12.05, 10.66, 9.02, 11.18, 8.55, 10.34, 9.71, 11.90,
  7.63, 10.81, 9.29, 12.44, 8.98, 10.17, 11.53, 9.60, 10.72, 8.40
)
gpd_x <- c(
  0.42, 1.87, 0.95, 3.21, 0.61, 2.44, 1.13, 0.78, 4.02, 1.55,
  0.33, 2.91, 1.02, 0.69, 3.77, 1.34, 0.51, 2.18, 0.88, 1.96,
  0.27, 3.45, 1.21, 0.74, 2.63, 1.08, 0.46, 4.31, 1.72, 0.93
)
p <- c(0.1, 0.5, 0.9)

test_that("optional outputs keep the reference placeholders by default", {
  q <- qgev_cp(gev_x, p)
  expect_identical(q$pw_params, "pwm not selected")
  expect_identical(q$pw_quantiles, "pwm not selected")
  expect_identical(q$custom_quantiles, "extramodels not selected")
  expect_identical(q$bs_quantiles, "bootstrap not selected")
  expect_identical(dgev_cp(gev_x, gev_x)$bs_pdf, "bootstrap not selected")
  expect_identical(pgev_cp(gev_x, gev_x)$bs_cdf, "bootstrap not selected")
  expect_identical(rgev_cp(5, gev_x)$bs_deviates, "bootstrap not selected")
  g <- qgpd_k1_cp(gpd_x, p)
  expect_identical(g$lp_quantiles, "extramodels not selected")
  expect_identical(g$lp2_quantiles, "extramodels not selected")
  expect_identical(g$dpi_quantiles, "extramodels not selected")
})

test_that("qgev_cp pwm returns PWM parameters and their quantiles", {
  q <- qgev_cp(gev_x, p, pwm = TRUE)
  expect_length(q$pw_params, 3)
  expect_true(all(is.finite(q$pw_params)))
  expect_gt(q$pw_params[2], 0)
  expect_length(q$pw_quantiles, length(p))
  expect_false(is.unsorted(q$pw_quantiles))
  # PWM and ML estimates agree roughly on a well-behaved sample.
  expect_lt(abs(q$pw_params[1] - q$ml_params[1]), 0.5)
})

test_that("qgev_cp custom prior reduces to the CP quantiles at customprior = 0", {
  q0 <- qgev_cp(gev_x, p, extramodels = TRUE)
  expect_equal(q0$custom_quantiles, q0$cp_quantiles, tolerance = 1e-12)
  q1 <- qgev_cp(gev_x, p, extramodels = TRUE, customprior = 2)
  expect_true(all(is.finite(q1$custom_quantiles)))
  expect_false(isTRUE(all.equal(q1$custom_quantiles, q0$custom_quantiles)))
})

test_that("GEV bootstrap outputs are deterministic and well formed", {
  q <- qgev_cp(gev_x, p, boot = TRUE, nboot = 200)
  expect_length(q$bs_quantiles, length(p))
  expect_false(is.unsorted(q$bs_quantiles))
  expect_identical(q, qgev_cp(gev_x, p, boot = TRUE, nboot = 200))
  expect_lt(abs(q$bs_quantiles[2] - q$ml_quantiles[2]), 0.5)

  y <- c(8, 10, 12)
  d <- dgev_cp(gev_x, y, boot = TRUE, nboot = 200)
  expect_length(d$bs_pdf, 3)
  expect_true(all(d$bs_pdf > 0))
  cdf <- pgev_cp(gev_x, y, boot = TRUE, nboot = 200)
  expect_false(is.unsorted(cdf$bs_cdf))
  expect_true(all(cdf$bs_cdf > 0 & cdf$bs_cdf < 1))

  r <- rgev_cp(50, gev_x, boot = TRUE)
  expect_length(r$bs_deviates, 50)
  th <- tgev_cp("boot", 25, gev_x)$theta_samples
  expect_equal(dim(th), c(25L, 3L))
  expect_true(all(th[, 2] > 0))
})

test_that("qgpd_k1_cp extramodels returns the three prior variants", {
  g <- qgpd_k1_cp(gpd_x, p, extramodels = TRUE, customprior = 0.5)
  for (f in c("lp_quantiles", "lp2_quantiles", "dpi_quantiles")) {
    expect_length(g[[f]], length(p))
    expect_true(all(is.finite(g[[f]])))
  }
  expect_false(isTRUE(all.equal(g$lp_quantiles, g$lp2_quantiles)))
  expect_false(isTRUE(all.equal(g$lp2_quantiles, g$dpi_quantiles)))
})

test_that("normal bootstrap outputs are wired", {
  x <- c(9.1, 10.4, 11.2, 9.8, 10.9, 12.3, 10.1, 11.7, 9.5, 10.6)
  y <- c(9, 10.5, 12)
  expect_identical(dnorm_cp(x, y)$bs_pdf, "bootstrap not selected")
  expect_identical(pnorm_cp(x, y)$bs_cdf, "bootstrap not selected")
  d <- dnorm_cp(x, y, boot = TRUE, nboot = 200)
  p <- pnorm_cp(x, y, boot = TRUE, nboot = 200)
  expect_length(d$bs_pdf, 3)
  expect_true(all(d$bs_pdf > 0))
  expect_true(all(diff(p$bs_cdf) > 0) && all(p$bs_cdf > 0 & p$bs_cdf < 1))
  expect_equal(d$bs_pdf, d$ml_pdf, tolerance = 0.25)
  th <- tnorm_cp("boot", 50, x)$theta_samples
  expect_equal(dim(th), c(50L, 2L))
  expect_equal(mean(th[, 1]), mean(x), tolerance = 0.05)
  expect_equal(th, tnorm_cp("boot", 50, x)$theta_samples)
})

test_that("norm_p12 bootstrap and Laplace quantiles are wired", {
  grid <- seq(0, 1, length.out = 30)
  t1 <- seq(-1, 1, length.out = 30)
  t2 <- t1 + 0.2 * t1 * t1 + 0.17 * sin(9 * t1)
  x <- 10 + 1.5 * t1 + 0.35 * sin(17 * grid) + 0.11 * cos(31 * grid)
  y <- c(9, 10.5, 12)
  q0 <- qnorm_p12_cp(x, t1, t2, t01 = 0.5, t02 = 0.3, p = c(0.1, 0.5, 0.9))
  expect_identical(q0$lp_quantiles, "extramodels not selected")
  q <- qnorm_p12_cp(x, t1, t2, t01 = 0.5, t02 = 0.3, p = c(0.1, 0.5, 0.9),
                    extramodels = TRUE)
  expect_true(all(is.finite(q$lp_quantiles)) && all(diff(q$lp_quantiles) > 0))
  expect_false(isTRUE(all.equal(q$lp_quantiles, q$ml_quantiles)))
  expect_equal(q$cp_quantiles, q0$cp_quantiles)
  expect_identical(dnorm_p12_cp(x, t1, t2, t01 = 0.5, t02 = 0.3, y = y)$bs_pdf,
                   "bootstrap not selected")
  d <- dnorm_p12_cp(x, t1, t2, t01 = 0.5, t02 = 0.3, y = y, boot = TRUE, nboot = 20)
  p <- pnorm_p12_cp(x, t1, t2, t01 = 0.5, t02 = 0.3, y = y, boot = TRUE, nboot = 20)
  expect_length(d$bs_pdf, 3)
  expect_true(all(is.finite(d$bs_pdf)) && all(d$bs_pdf >= 0))
  expect_true(all(diff(p$bs_cdf) >= 0) && all(p$bs_cdf >= 0 & p$bs_cdf <= 1))
  th <- tnorm_p12_cp(15, x, t1, t2, method = "boot")$theta_samples
  expect_equal(dim(th), c(15L, 4L))
  expect_equal(mean(th[, 2]), q$ml_params[2], tolerance = 0.2)
  expect_equal(dim(tnorm_p12_cp(15, x, t1, t2)$theta_samples), c(15L, 4L))
})

test_that("norm_p12 bootstrap refits x and evaluates at y", {
  grid <- seq(0, 1, length.out = 30)
  t1 <- seq(-1, 1, length.out = 30)
  t2 <- t1 + 0.2 * t1 * t1 + 0.17 * sin(9 * t1)
  x <- 10 + 1.5 * t1 + 0.35 * sin(17 * grid) + 0.11 * cos(31 * grid)
  y <- c(8.7, 10.2, 11.9, 13)
  th <- tnorm_p12_cp(20, x, t1, t2, method = "boot")$theta_samples
  mu <- th[, 1] + 0.5 * th[, 2]
  sg <- exp(th[, 3] + 0.3 * th[, 4])
  want_pdf <- sapply(y, function(v) mean(stats::dnorm(v, mu, sg)))
  want_cdf <- sapply(y, function(v) mean(stats::pnorm(v, mu, sg)))
  d <- dnorm_p12_cp(x, t1, t2, t01 = 0.5, t02 = 0.3, y = y, boot = TRUE, nboot = 20)
  p <- pnorm_p12_cp(x, t1, t2, t01 = 0.5, t02 = 0.3, y = y, boot = TRUE, nboot = 20)
  expect_equal(d$bs_pdf, want_pdf, tolerance = 1e-8)
  expect_equal(p$bs_cdf, want_cdf, tolerance = 1e-8)
})
