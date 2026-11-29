#!/usr/bin/env Rscript
# Generate the genextreme_p12 CP golden fixture from the reference R package.
# The dataset is fixed (it is the reference example recipe with seed 1), and no
# posterior/RNG output is used, so regeneration is deterministic.

.libPaths(c(normalizePath("tools/Rlib"), .libPaths()))
suppressPackageStartupMessages({
  library(rust)
  library(extraDistr)
  library(jsonlite)
})
for (f in sort(list.files("tools/fitdistcp-ref/R", full.names = TRUE))) source(f)

set.seed(6)
n <- 30L
t1 <- 0.1 * seq_len(n) / n
t2 <- 0.2 * seq_len(n) / n
x <- (t1 + rlogis(n)) * t2
p <- c(0.1, 0.5, 0.9)

make_case <- function(name, t01, t02, n01, n02) {
  q <- qgev_p12_cp(
    x, t1, t2,
    t01 = t01, t02 = t02, n01 = n01, n02 = n02,
    p = p, pdf = TRUE, rust = FALSE
  )
  list(
    name = name,
    dataset = as.numeric(x),
    t1 = as.numeric(t1),
    t2 = as.numeric(t2),
    t01 = if (is.na(t01)) NULL else as.numeric(t01),
    t02 = if (is.na(t02)) NULL else as.numeric(t02),
    n01 = if (is.na(n01)) NULL else as.numeric(n01),
    n02 = if (is.na(n02)) NULL else as.numeric(n02),
    probabilities = as.numeric(p),
    ml_params = as.numeric(q$ml_params),
    predictedparameter = as.numeric(q$predictedparameter),
    adjustedx = as.numeric(q$adjustedx),
    ml_max = as.numeric(q$ml_max),
    revert2ml = as.logical(q$revert2ml),
    ml_quantiles = as.numeric(q$ml_quantiles),
    cp_quantiles = as.numeric(q$cp_quantiles),
    ml_pdf = as.numeric(q$ml_pdf),
    cp_pdf = as.numeric(q$cp_pdf)
  )
}

out <- list(
  source = "stephenjewson/fitdistcp (R package, v0.2.3)",
  generator = "tools/generate_gev_p12_golden.R",
  tolerance = list(param_rtol = 2e-4, param_atol = 2e-6, cp_rtol = 5e-3, cp_atol = 1e-5),
  cases = list(
    explicit_t0 = make_case("explicit_t0", max(t1), max(t2), NA, NA),
    positional_n0 = make_case("positional_n0", NA, NA, 20, 20)
  )
)
write_json(out, "tests/golden/gev_p12_golden.json", pretty = TRUE, digits = 15, auto_unbox = TRUE)
cat("wrote tests/golden/gev_p12_golden.json\n")
