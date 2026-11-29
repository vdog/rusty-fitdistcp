#!/usr/bin/env Rscript
# Generate reference CP quantile fixtures for roadmap R2 families.
.libPaths(c(normalizePath('tools/Rlib'), .libPaths()))
suppressPackageStartupMessages({library(fdrtool);library(gnorm);library(pracma);library(actuar);library(rust);library(extraDistr);library(jsonlite)})
for (f in sort(list.files('tools/fitdistcp-ref/R', pattern='[.]R$', full.names=TRUE))) source(f)

p <- c(0.1, 0.5, 0.9)
yg <- c(9.13,11.42,8.77,10.55,12.31,9.88,7.94,10.02,11.77,9.41,
        10.93,8.21,12.05,10.66,9.02,11.18,8.55,10.34,9.71,11.90)
yp <- c(0.42,1.87,0.95,3.21,0.61,2.44,1.13,0.78,4.02,1.55,
        0.33,2.91,1.02,0.69,3.77,1.34,0.51,2.18,0.88,1.96)
t1 <- c(-1.21,0.44,-0.87,1.33,-0.15,0.92,-1.55,0.28,1.71,-0.63,
        0.05,-1.02,1.18,-0.39,0.77,-1.44,0.61,-0.08,1.49,-0.91)
t2 <- 0.8 + 0.35*t1 + 0.02*seq_along(t1)
t3 <- -0.4 + 0.2*t1 - 0.015*seq_along(t1)
tm <- cbind(t1,t2)

pack <- function(model,dataset,q,extra=list()) {
  c(list(model=model,dataset=as.numeric(dataset),probabilities=as.numeric(p),
         ml_params=as.numeric(q$ml_params),ml_quantiles=as.numeric(q$ml_quantiles),
         cp_quantiles=as.numeric(q$cp_quantiles)),extra)
}
cases <- list(
  pack('cauchy',yg,qcauchy_cp(yg,p)),
  pack('logis',yg,qlogis_cp(yg,p)),
  pack('frechet_k1',yp,qfrechet_k1_cp(yp,p,kloc=0)),
  pack('halfnorm',yp,qhalfnorm_cp(yp,p)),
  pack('unif',yp,qunif_cp(yp,p)),
  pack('pareto_k2',yp+1.1,qpareto_k2_cp(yp+1.1,p,kscale=1)),
  pack('gnorm_k3',yg,qgnorm_k3_cp(yg,p,kbeta=4)),
  pack('lst_k3',yg,qlst_k3_cp(yg,p,kdf=5)),
  pack('gev_k3',yg,qgev_k3_cp(yg,p,kshape=0)),
  pack('invgamma',yp,qinvgamma_cp(yp,p)),
  pack('invgauss',yp,qinvgauss_cp(yp,p)),
  pack('norm_dmgs',yg,qnorm_dmgs_cp(yg,p)),
  pack('lnorm_dmgs',yp,qlnorm_dmgs_cp(yp,p)),
  pack('exp_p1',yp,qexp_p1_cp(yp,t1,t0=max(t1),p=p),list(t=as.numeric(t1),t0=max(t1))),
  pack('pareto_p1k2',yp+1.1,qpareto_p1k2_cp(yp+1.1,t1,t0=max(t1),p=p,kscale=1),list(t=as.numeric(t1),t0=max(t1),kscale=1)),
  pack('lnorm_p1',yp,qlnorm_p1_cp(yp,t1,t0=max(t1),p=p),list(t=as.numeric(t1),t0=max(t1))),
  pack('logis_p1',yg,qlogis_p1_cp(yg,t1,t0=max(t1),p=p),list(t=as.numeric(t1),t0=max(t1))),
  pack('cauchy_p1',yg,qcauchy_p1_cp(yg,t1,t0=max(t1),p=p),list(t=as.numeric(t1),t0=max(t1))),
  pack('gumbel_p1',yg,qgumbel_p1_cp(yg,t1,t0=max(t1),p=p),list(t=as.numeric(t1),t0=max(t1))),
  pack('frechet_p2k1',yp,qfrechet_p2k1_cp(yp,t1,t0=max(t1),p=p,kloc=0),list(t=as.numeric(t1),t0=max(t1),kloc=0)),
  pack('weibull_p2',yp,qweibull_p2_cp(yp,t1,t0=max(t1),p=p),list(t=as.numeric(t1),t0=max(t1))),
  pack('gev_p1k3',yg,qgev_p1k3_cp(yg,t1,t0=max(t1),p=p,kshape=0),list(t=as.numeric(t1),t0=max(t1),kshape=0)),
  pack('lst_p1k3',yg,qlst_p1k3_cp(yg,t1,t0=max(t1),p=p,kdf=10),list(t=as.numeric(t1),t0=max(t1),kdf=10)),
  pack('norm_p12',yg,qnorm_p12_cp(yg,t1,t2,t01=max(t1),t02=max(t2),p=p),list(t1=as.numeric(t1),t2=as.numeric(t2),t01=max(t1),t02=max(t2))),
  pack('gev_p1n',yg,qgev_p1n_cp(yg,tm,t0=c(max(t1),max(t2)),p=p),list(t1=as.numeric(t1),t2=as.numeric(t2),t01=max(t1),t02=max(t2))),
  pack('gev_p123',yg,qgev_p123_cp(yg,t1,t2,t3,t01=max(t1),t02=max(t2),t03=max(t3),p=p),list(t1=as.numeric(t1),t2=as.numeric(t2),t3=as.numeric(t3),t01=max(t1),t02=max(t2),t03=max(t3)))
)
out <- list(
  source='stephenjewson/fitdistcp (R package, v0.2.3)',
  generator='tools/generate_r2_golden.R',
  tolerance=list(ml_rtol=5e-3,ml_atol=5e-3,cp_rtol=2e-2,cp_atol=2e-2),
  notes='R2 CP quantile fixtures. CP DMGS finite-difference paths are given a wider tolerance than MLE paths because the reference uses finite-difference derivatives in several families.',
  cases=cases
)
write_json(out,'tests/golden/r2_golden.json',pretty=TRUE,digits=15,auto_unbox=TRUE)
cat('wrote tests/golden/r2_golden.json with',length(cases),'cases\n')
