# Phase R6: example data, manual helpers, `ppm` placeholders and the QQ
# panels, checked against reference fixtures (tools/generate_r6_golden.R).

r6_golden <- function() {
  skip_if_not_installed("jsonlite")
  jsonlite::fromJSON(test_path("fixtures", "r6_golden.json"),
                     simplifyVector = FALSE)
}
r6_data <- function(name) {
  get(name, envir = asNamespace("rusty.fitdistcp"))
}
r6_null_device <- function(code) {
  grDevices::pdf(NULL)
  on.exit(grDevices::dev.off())
  force(code)
}

test_that("the example datasets equal the reference", {
  g <- r6_golden()
  expect_length(g$datasets, 61)
  shipped <- utils::data(package = "rusty.fitdistcp")$results[, "Item"]
  expect_setequal(shipped, names(g$datasets))
  for (n in names(g$datasets)) {
    # the JSON fixture keeps 15 significant digits
    expect_equal(as.numeric(r6_data(n)), as.numeric(unlist(g$datasets[[n]])),
                 tolerance = 1e-13, info = n)
  }
})

test_that("the manual helpers keep the reference signatures", {
  g <- r6_golden()
  expect_length(g$helpers, 18)
  for (n in names(g$helpers)) {
    f <- getExportedValue("rusty.fitdistcp", n)
    expect_identical(as.character(names(formals(f))),
                     as.character(unlist(g$helpers[[n]])),
                     info = n)
    expect_null(do.call(f, list()), info = n)
  }
})

test_that("the ppm placeholders raise not implemented", {
  g <- r6_golden()
  expect_length(g$ppm, 9)
  for (n in names(g$ppm)) {
    f <- getExportedValue("rusty.fitdistcp", n)
    args <- as.character(unlist(g$ppm[[n]]))
    expect_identical(names(formals(f)), args, info = n)
    expect_error(do.call(f, as.list(seq_along(args))),
                 paste(n, "is not implemented"), info = n)
  }
})

test_that("model selection draws its QQ panels on the example data", {
  x <- r6_data("d052weibull_example_data_v1")
  for (plottype in c("empirical", "cp", "both")) {
    r <- r6_null_device(ms_flat_1tail(x, plottype = plottype, quiet = TRUE))
    expect_identical(nrow(r$modelselection_df), 10L, info = plottype)
  }
  r <- r6_null_device(ms_flat_2tail(r6_data("d030norm_example_data_v1")))
  expect_identical(nrow(r$modelselection_df), 7L)
  xp <- r6_data("d060norm_p1_example_data_v1_x")
  tp <- r6_data("d060norm_p1_example_data_v1_t")
  expect_no_error(r6_null_device(ms_predictors_2tail(xp, tp)))
  expect_no_error(r6_null_device(ms_predictors_1tail(
    r6_data("d061lnorm_p1_example_data_v1_x"),
    r6_data("d061lnorm_p1_example_data_v1_t")
  )))
})
