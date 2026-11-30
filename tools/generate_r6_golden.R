#!/usr/bin/env Rscript
# Generate reference fixtures for Phase R6 (example data, manual helpers and
# the `ppm` placeholders).
#
# Stores every reference example dataset in full and the argument names of
# the documentation-only helpers (`man`, `manf`, the `man*` return blocks)
# and of the `ppm` placeholders, so the R package can be checked without the
# reference clone. Run from the repository root:
#
#   Rscript tools/generate_r6_golden.R

ref <- "tools/fitdistcp-ref"
datasets <- list()
for (f in sort(list.files(file.path(ref, "data"), pattern = "[.]rda$", full.names = TRUE))) {
  e <- new.env()
  for (n in load(f, envir = e)) datasets[[n]] <- as.numeric(e[[n]])
}

signatures <- function(files) {
  e <- new.env()
  for (f in files) sys.source(file.path(ref, "R", f), envir = e)
  lapply(mget(sort(ls(e)), envir = e), function(f) as.list(names(formals(f))))
}

golden <- list(
  reference = "fitdistcp 0.2.3",
  datasets = datasets,
  helpers = signatures(c("006_man.R", "007_manf.R", "008_manr.R")),
  ppm = signatures("300_ppm_temporary.R")
)
json <- jsonlite::toJSON(golden, digits = NA, auto_unbox = FALSE, pretty = FALSE)
for (out in c("tests/golden/r6_golden.json",
              "crates/fitdistcp-r/tests/testthat/fixtures/r6_golden.json")) {
  writeLines(json, out)
}
cat("wrote", length(datasets), "datasets,", length(golden$helpers), "helpers,",
    length(golden$ppm), "ppm placeholders\n")
