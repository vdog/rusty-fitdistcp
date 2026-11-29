#!/usr/bin/env Rscript
# Generate reference WAIC and leave-one-out log-score fixtures for roadmap R1.
# GEV/GPD/GEV-predictor reference wrappers do not expose log-scores; those are
# recorded as null and covered by finite-value binding tests instead.
.libPaths(c(normalizePath('tools/Rlib'), .libPaths()))
suppressPackageStartupMessages({library(rust);library(extraDistr);library(jsonlite)})
for (f in sort(list.files('tools/fitdistcp-ref/R', pattern='[.]R$', full.names=TRUE))) source(f)

p <- c(0.1, 0.5, 0.9)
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

numornull <- function(z) if (is.numeric(z) && length(z) > 0) as.numeric(z) else NULL
entry <- function(model, dataset, q, predictors=list()) c(
  list(model=model, dataset=as.numeric(dataset), probabilities=as.numeric(p),
       waic1=numornull(q$waic1), waic2=numornull(q$waic2),
       ml_oos_logscore=numornull(q$ml_oos_logscore), cp_oos_logscore=numornull(q$cp_oos_logscore)),
  predictors)
cases <- list(
  entry('norm', y_general, qnorm_cp(y_general,p,waicscores=TRUE,logscores=TRUE)),
  entry('expon', y_positive, qexp_cp(y_positive,p,waicscores=TRUE,logscores=TRUE)),
  entry('lnorm', y_positive, qlnorm_cp(y_positive,p,waicscores=TRUE,logscores=TRUE)),
  entry('gumbel', y_general, qgumbel_cp(y_general,p,waicscores=TRUE,logscores=TRUE)),
  entry('weibull', y_positive, qweibull_cp(y_positive,p,waicscores=TRUE,logscores=TRUE)),
  entry('gamma', y_positive, qgamma_cp(y_positive,p,waicscores=TRUE,logscores=TRUE)),
  entry('gev', y_general, qgev_cp(y_general,p,waicscores=TRUE)),
  entry('gpd_k1', y_positive, qgpd_k1_cp(y_positive,p,waicscores=TRUE)),
  entry('norm_p1', y_general, qnorm_p1_cp(y_general,t_p1,t0=max(t_p1),p=p,waicscores=TRUE,logscores=TRUE), list(t=as.numeric(t_p1),t0=max(t_p1))),
  entry('gev_p1', y_general, qgev_p1_cp(y_general,t_p1,t0=max(t_p1),p=p,waicscores=TRUE), list(t=as.numeric(t_p1),t0=max(t_p1))),
  entry('gev_p12', y_general, qgev_p12_cp(y_general,t_p1,t2_p12,t01=max(t_p1),t02=max(t2_p12),p=p,waicscores=TRUE), list(t1=as.numeric(t_p1),t2=as.numeric(t2_p12),t01=max(t_p1),t02=max(t2_p12)))
)
out <- list(
  source='stephenjewson/fitdistcp (R package, v0.2.3)', generator='tools/generate_diagnostics_golden.R',
  tolerance=list(waic_rtol=2e-3, waic_atol=2e-3, logscore_rtol=2e-3, logscore_atol=2e-3),
  notes='Null log-scores are absent from the reference implementation; the Rust port computes generic DMGS values there and binding tests assert finiteness.',
  cases=cases
)
write_json(out,'tests/golden/diagnostics_golden.json',pretty=TRUE,digits=15,auto_unbox=TRUE)
cat('wrote tests/golden/diagnostics_golden.json\n')
