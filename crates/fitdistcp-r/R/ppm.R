# Phase R6 -- experimental `ppm` placeholders (reference `300_ppm_temporary.R`).
#
# The reference ships these nine functions with empty bodies (they return
# `NULL`). The port keeps the names, signatures and documentation but raises
# "not implemented" so a call cannot be mistaken for a result.

ppm_not_implemented <- function(name) {
  stop(name, " is not implemented: the ppm models are experimental ",
       "placeholders in the reference package", call. = FALSE)
}

#' Temporary dummy for one of the cp models
#'
#' Experimental placeholder: always raises a "not implemented" error (the
#' reference function has an empty body).
#' @inherit man return
#' @inheritParams man
#' @export
qgamma_k1_ppm=function(x,p){
  ppm_not_implemented("qgamma_k1_ppm")
}

#' Temporary dummy for one of the ppm models
#'
#' Experimental placeholder: always raises a "not implemented" error (the
#' reference function has an empty body).
#' @inherit man return
#' @inheritParams man
#' @export
qgamma_ppm=function(x,p){
  ppm_not_implemented("qgamma_ppm")
}

#' Temporary dummy for one of the ppm models
#'
#' Experimental placeholder: always raises a "not implemented" error (the
#' reference function has an empty body).
#' @inherit man return
#' @inheritParams man
#' @export
gev_k12_ppm_minusloglik=function(x){
  ppm_not_implemented("gev_k12_ppm_minusloglik")
}

#' Temporary dummy for one of the ppm models
#'
#' Experimental placeholder: always raises a "not implemented" error (the
#' reference function has an empty body).
#' @inherit man return
#' @inheritParams man
#' @export
qntt_ppm=function(x,p){
  ppm_not_implemented("qntt_ppm")
}

#' Temporary dummy for one of the ppm models
#'
#' Experimental placeholder: always raises a "not implemented" error (the
#' reference function has an empty body).
#' @inherit man return
#' @inheritParams man
#' @export
qgev_ppm=function(x,p){
  ppm_not_implemented("qgev_ppm")
}

#' Temporary dummy for one of the ppm models
#'
#' Experimental placeholder: always raises a "not implemented" error (the
#' reference function has an empty body).
#' @inherit man return
#' @inheritParams man
#' @export
qgpd_k1_ppm=function(x,p){
  ppm_not_implemented("qgpd_k1_ppm")
}

#' Temporary dummy for one of the ppm models
#'
#' Experimental placeholder: always raises a "not implemented" error (the
#' reference function has an empty body).
#' @inherit man return
#' @inheritParams man
#' @export
qgev_k12_ppm=function(x,p){
  ppm_not_implemented("qgev_k12_ppm")
}

#' Temporary dummy for one of the ppm models
#'
#' Experimental placeholder: always raises a "not implemented" error (the
#' reference function has an empty body).
#' @inherit man return
#' @inheritParams man
#' @export
qgev_mpd_ppm=function(x,p){
  ppm_not_implemented("qgev_mpd_ppm")
}

#' Temporary dummy for one of the ppm models
#'
#' Experimental placeholder: always raises a "not implemented" error (the
#' reference function has an empty body).
#' @inherit man return
#' @inheritParams man
#' @export
qgev_p1_ppm=function(x,t,n0,p){
  ppm_not_implemented("qgev_p1_ppm")
}

