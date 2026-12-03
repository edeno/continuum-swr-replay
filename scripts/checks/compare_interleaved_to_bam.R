# Fit one synthetic data set with mgcv's bam (fREML, bs = "ps") for
# compare_interleaved_to_bam.py, and write what that script compares as JSON.
#
# Usage: Rscript compare_interleaved_to_bam.R <data.csv> <kind> <k> <lo> <hi> <grid.csv> <epsilon> <discrete> <out.json>
#
# kind: poisson_one_smooth (y ~ s(s) + rew, offset log(expo)) or poisson_two_smooths
# (y ~ s(s) + s(u) + rew, offset log(expo)). Every smooth is a cubic P-spline with a
# second-order difference penalty (bs = "ps", m = c(2, 2)) on k basis functions whose
# knots split [lo, hi] into k - 3 equal intervals, as the shared fitter's PSplineBasis.
# epsilon is bam's convergence tolerance on the relative change of the penalized
# deviance (gam.control's epsilon; 1e-7 by default); maxit is raised to 1000.
# chunk.size is the number of rows: bam otherwise sets up the smooths (their
# sum-to-zero constraint and the scaling of their penalties) on a sample of
# chunk.size rows (10,000 by default), a basis that is not the shared fitter's.
# discrete (TRUE or FALSE) is bam's discrete: FALSE fits by bgam.fit (a full
# fast.REML.fit of the working model at each iteration), TRUE by bgam.fitd (one
# Newton step of the log smoothing parameters per iteration, Sl.fitChol); TRUE
# rounds a covariate with more unique values than its discretization allows.

suppressMessages(library(mgcv))
args <- commandArgs(TRUE)
d <- read.csv(args[1])
kind <- args[2]
k <- as.integer(args[3])
lo <- as.numeric(args[4])
hi <- as.numeric(args[5])
grid <- read.csv(args[6])$x
epsilon <- as.numeric(args[7])
discrete <- as.logical(args[8])
out <- args[9]

h <- (hi - lo) / (k - 3)
kn <- lo + h * seq(-3, k)
control <- gam.control(epsilon = epsilon, maxit = 1000)

g <- switch(kind,
  poisson_one_smooth = bam(
    y ~ s(s, bs = "ps", k = k, m = c(2, 2)) + rew + offset(log(expo)),
    family = poisson, method = "fREML", discrete = discrete, control = control, chunk.size = nrow(d),
    data = d, knots = list(s = kn)
  ),
  poisson_two_smooths = bam(
    y ~ s(s, bs = "ps", k = k, m = c(2, 2)) + s(u, bs = "ps", k = k, m = c(2, 2)) +
      rew + offset(log(expo)),
    family = poisson, method = "fREML", discrete = discrete, control = control, chunk.size = nrow(d),
    data = d, knots = list(s = kn, u = kn)
  ),
  stop("unknown kind ", kind)
)

st <- summary(g)
res <- list(
  kind = kind,
  r_version = R.version.string,
  mgcv_version = as.character(packageVersion("mgcv")),
  epsilon = epsilon,
  discrete = discrete,
  n_rows = nrow(d),
  y_sum = sum(d$y),
  converged = g$converged,
  iterations = g$iter,
  sp = unname(g$sp),
  trace_S = sapply(g$smooth, function(sm) sum(diag(sm$S[[1]]))),
  S_scale = sapply(g$smooth, function(sm) sm$S.scale),
  edf = unname(st$s.table[, "edf"])
)
i <- which(names(coef(g)) == "rew")
res$coef_rew <- unname(coef(g)[i])
res$se_rew <- sqrt(g$Vp[i, i])
nd <- data.frame(s = grid, u = grid, rew = 0, expo = 1)
pr <- predict(g, nd, type = "link", se.fit = TRUE)
res$eta <- unname(pr$fit)
res$se_eta <- unname(pr$se.fit)
writeLines(jsonlite::toJSON(res, digits = NA, auto_unbox = TRUE), out)
