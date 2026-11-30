# Phase R6 parity check against the reference R package (not run in CI: it
# needs the reference clone at tools/fitdistcp-ref, see README).
#
#   Rscript tools/check_r6_against_reference.R
#
# Checks: example data byte-identical, manual helper / data .Rd pages
# identical, helper and ppm signatures identical, and the plot routines (the
# two reliability plots and the model selection QQ panel) draw the same
# uncompressed PDF as the reference on the same inputs.
ref <- "tools/fitdistcp-ref"
pkg <- "crates/fitdistcp-r"
stopifnot(dir.exists(ref))
suppressMessages(devtools::load_all(pkg, quiet = TRUE))
fail <- character(0)
check <- function(ok, what) {
  if (!isTRUE(ok)) fail <<- c(fail, what)
}

# 1. Example data.
rda <- list.files(file.path(ref, "data"), pattern = "\\.rda$")
check(identical(rda, list.files(file.path(pkg, "data"))), "data file list")
for (f in rda) {
  check(unname(tools::md5sum(file.path(ref, "data", f))) ==
          unname(tools::md5sum(file.path(pkg, "data", f))), paste("data", f))
}

# 2. .Rd pages (ignoring the "Please edit" source-file comment).
rd <- function(path) grep("^% Please edit", readLines(path), invert = TRUE, value = TRUE,
       useBytes = TRUE)
# The reference's committed man.Rd predates the `weighttype` argument that its
# own 006_man.R documents, so those lines are dropped before comparing.
drop_weighttype <- function(x) {
  x <- x[!grepl("weighttype", x)]
  x[!(x == "" & c(x[-1], "") == "" )]
}
pages <- c(list.files(file.path(ref, "man"), pattern = "^(man|d[0-9]).*\\.Rd$"))
for (p in pages) {
  a <- rd(file.path(ref, "man", p)); b <- rd(file.path(pkg, "man", p))
  if (p == "man.Rd") { a <- drop_weighttype(a); b <- drop_weighttype(b) }
  check(identical(a, b), paste("Rd", p))
}

# 3. Signatures of the manual helpers and ppm placeholders.
e <- new.env()
for (f in c("006_man.R", "007_manf.R", "008_manr.R", "300_ppm_temporary.R")) {
  sys.source(file.path(ref, "R", f), envir = e)
}
for (n in ls(e)) {
  check(exists(n, envir = asNamespace("rusty.fitdistcp")), paste("missing", n))
  check(identical(names(formals(e[[n]])), names(formals(get(n)))), paste("formals", n))
  check(n %in% getNamespaceExports("rusty.fitdistcp"), paste("export", n))
}

# 4. Reliability plots: same inputs, identical uncompressed PDF.
r <- new.env()
for (f in c("002c_reltest_plot_libs.R", "003c_reltest2_plot_libs.R")) {
  sys.source(file.path(ref, "R", f), envir = r)
}
draw <- function(fun, ...) {
  out <- tempfile(fileext = ".pdf")
  grDevices::pdf(out, compress = FALSE)
  fun(...)
  grDevices::dev.off()
  grep("^/(CreationDate|ModDate)", readLines(out, warn = FALSE), invert = TRUE, value = TRUE,
       useBytes = TRUE)
}
alpha <- seq(0.01, 0.99, 0.01)
set.seed(1)
f2 <- array(rep(alpha, each = 6) + rnorm(6 * length(alpha), 0, 0.01), c(2, 3, length(alpha)))
check(identical(draw(r$testppm_plot, "norm", 10, 3, 20, c(0, 1), 2, alpha, f2),
                draw(testppm_plot, "norm", 10, 3, 20, c(0, 1), 2, alpha, f2)),
      "testppm_plot")
f5 <- array(rep(alpha, each = 15) + rnorm(15 * length(alpha), 0, 0.01), c(5, 3, length(alpha)))
check(identical(draw(r$reltest2_plot, "gev", 10, 3, 50, c(0, 1, 0), 5, alpha, f5, 1),
                draw(reltest2_plot, "gev", 10, 3, 50, c(0, 1, 0), 5, alpha, f5, 1)),
      "reltest2_plot")

# 5. Model selection QQ panel: the reference defines `plot1` inside each
# driver, so it is lifted out of the parsed function body.
ref_plot1 <- function(file, driver, xlab_env) {
  m <- new.env()
  sys.source(file.path(ref, "R", file), envir = m)
  for (s in as.list(body(m[[driver]]))) {
    if (is.call(s) && identical(s[[1]], as.name("=")) &&
          identical(s[[2]], as.name("plot1"))) {
      return(eval(s[[3]], xlab_env))
    }
  }
  stop("plot1 not found in ", driver)
}
qx <- sort(rnorm(30)); q1 <- qx * 1.1; q2 <- qx * 0.9 + 0.05
titles <- list2env(list(prettytitles_tf = FALSE, models = "norm"), parent = globalenv())
p1 <- ref_plot1("004a_ms_flat_1tail.R", "ms_flat_1tail", titles)
for (pt in c("both", "empirical", "cp")) {
  check(identical(draw(p1, qx, q1, q2, 1, pt),
                  draw(ms_qq_panel, qx, q1, q2, "norm", "data", pt)),
        paste("ms_flat_1tail QQ panel", pt))
}
panels <- list(c("004b_ms_flat_2tail.R", "ms_flat_2tail", "data"),
               c("004c_ms_predictors_1tail.R", "ms_predictors_1tail", "residuals"),
               c("004d_ms_predictors_2tail.R", "ms_predictors_2tail", "residuals"))
for (p in panels) {
  check(identical(draw(ref_plot1(p[1], p[2], titles), qx, q1, q2, 1),
                  draw(ms_qq_panel, qx, q1, q2, "norm", p[3])),
        paste(p[2], "QQ panel"))
}
check(!identical(draw(ms_qq_panel, qx, q1, q2, "norm", "data", "cp"),
                 draw(ms_qq_panel, qx, q1, q2, "norm", "data", "both")),
      "plot comparison is insensitive")

if (length(fail)) stop("R6 parity failures: ", paste(fail, collapse = "; "))
cat("R6 parity: OK (", length(rda), "datasets,", length(pages), "Rd pages,",
    length(ls(e)), "functions, 2 reliability plots, 4 QQ panels )\n")
