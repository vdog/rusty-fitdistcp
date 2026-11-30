#!/usr/bin/env Rscript
# Generate reference fixtures for the Phase-R4 model selection drivers
# (`ms_flat_1tail`, `ms_flat_2tail`, `ms_predictors_1tail`,
# `ms_predictors_2tail`): the returned data frames, as column lists.
#
# Standard deviations and the lnorm CP mean come from R's global RNG in the
# reference and from the port's own seeded stream in the port, so they agree
# only to Monte-Carlo accuracy (TOLERANCE.md §12).
#
# Run from the repository root: Rscript tools/generate_r4_golden.R

local_lib <- "tools/Rlib"
if (dir.exists(local_lib)) .libPaths(c(normalizePath(local_lib), .libPaths()))
suppressPackageStartupMessages({
  library(fdrtool)
  library(gnorm)
  library(pracma)
  library(actuar)
  library(rust)
  library(extraDistr)
  requireNamespace("fExtremes")  # not attached: it masks extraDistr::qgev
  library(jsonlite)
})

ref_dir <- "tools/fitdistcp-ref/R"
for (f in sort(list.files(ref_dir, pattern = "[.]R$", full.names = TRUE))) source(f)

# `ms_flat_2tail` only uses the ML/CP deviates of `rgev_cp`, but the reference
# default (`method = "rust"`) also draws 100000 ratio-of-uniforms deviates,
# which takes hours. Skip that unused branch.
rgev_cp_reference <- rgev_cp
rgev_cp <- function(n, x, ...) rgev_cp_reference(n, x, method = "none", ...)

grDevices::pdf(NULL)
cols <- function(df) unname(lapply(df, function(v) as.vector(v)))
frames <- function(l) lapply(l, cols)

set.seed(1)
x1 <- rlnorm(50)
set.seed(1)
x1s <- rlnorm(40, meanlog = -1) - 0.2 # exercises both data shifts
set.seed(1)
x2 <- rnorm(50)
set.seed(3)
t3 <- (1:100) / 100
x3 <- rlnorm(100, meanlog = t3, sdlog = 0.1)
set.seed(2)
t4 <- (1:100) / 100
x4 <- rnorm(100, mean = t4, sd = 1)

set.seed(20261130L)
out <- list(
  flat_1tail = list(
    list(name = "lnorm50", x = x1, index = 1, nyears = 10,
         plottingposition = "Weibull",
         result = frames(ms_flat_1tail(x1, quiet = TRUE))),
    list(name = "shifted40", x = x1s, index = 7, nyears = 25,
         plottingposition = "Hazen",
         result = frames(ms_flat_1tail(x1s, index = 7, nyears = 25,
                                       plottingposition = "Hazen", quiet = TRUE)))
  ),
  flat_2tail = list(
    list(name = "norm50", x = x2, result = frames(ms_flat_2tail(x2)))
  ),
  predictors_1tail = list(
    list(name = "lnorm_trend100", x = x3, t = t3,
         result = frames(ms_predictors_1tail(x3, t3)))
  ),
  predictors_2tail = list(
    list(name = "norm_trend100", x = x4, t = t4,
         result = list(df = cols(ms_predictors_2tail(x4, t4))))
  )
)
write_json(out, "tests/golden/r4_golden.json", digits = NA, auto_unbox = TRUE,
           pretty = TRUE, na = "string")
