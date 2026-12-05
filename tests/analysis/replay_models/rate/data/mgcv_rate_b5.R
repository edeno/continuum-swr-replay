# B5 of the rate series (without the reward-effect curve) on one synthetic
# unit by mgcv (REML, Poisson with the exposure offset), for
# make_mgcv_fixtures.py b5. Usage: Rscript mgcv_rate_b5.R <dir>
# <dir> holds rows.csv, Ls.csv, Ws.csv, setup.json; writes mgcv.json.
suppressMessages(library(mgcv))
suppressMessages(library(jsonlite))
dir <- commandArgs(TRUE)[1]
setup <- fromJSON(file.path(dir, "setup.json"))
d <- read.csv(file.path(dir, "rows.csv"))
d$session <- factor(d$session)
d$Ls <- as.matrix(read.csv(file.path(dir, "Ls.csv")))
d$Ws <- as.matrix(read.csv(file.path(dir, "Ws.csv")))
kn <- function(b) {
  h <- (b$hi - b$lo) / (b$k - 3)
  b$lo + h * seq(-3, b$k)
}
ba <- setup$bases$arrival
bl <- setup$bases$leaving
bh <- setup$bases$history
inside <- function(x, b) {
  k <- kn(b)
  pmin(pmax(x, k[4]), k[b$k + 1])
}
d$la <- inside(d$la, ba)
d$ll <- inside(d$ll, bl)
d$Ls <- inside(d$Ls, bh)
control <- gam.control(epsilon = 1e-12, newton = list(conv.tol = 1e-10))
g <- gam(
  count ~ session + s(la, bs = "ps", k = ba$k, m = c(2, 2)) + rew +
    s(ll, bs = "ps", k = bl$k, m = c(2, 2)) +
    s(Ls, by = Ws, bs = "ps", k = bh$k, m = c(2, 2), pc = bh$hi) +
    offset(log(exposure)),
  family = poisson, method = "REML", control = control, data = d,
  knots = list(la = kn(ba), ll = kn(bl), Ls = kn(bh)),
  paraPen = list(rew = list(diag(1), sp = setup$rew_sp))
)
st <- summary(g)
i <- which(names(coef(g)) == "rew")
term_at <- function(column, values, term) {
  n <- length(values)
  nd <- data.frame(session = factor(levels(d$session)[1], levels = levels(d$session)),
                   la = ba$lo, rew = 0, ll = bl$lo, exposure = 1)
  nd <- nd[rep(1, n), ]
  nd$Ls <- matrix(bh$hi, n, 1); nd$Ws <- matrix(0, n, 1)
  if (column == "Ls") {
    nd$Ls <- matrix(inside(values, bh), n, 1); nd$Ws <- matrix(1, n, 1)
  } else if (column == "la") {
    nd$la <- inside(values, ba)
  } else {
    nd$ll <- inside(values, bl)
  }
  predict(g, nd, type = "terms", se.fit = TRUE)
}
pa <- term_at("la", setup$arrival_grid_axis)
pl <- term_at("ll", setup$leaving_grid_axis)
ph <- term_at("Ls", setup$history_grid_axis)
res <- list(
  r_version = R.version.string,
  mgcv_version = as.character(packageVersion("mgcv")),
  n_rows = nrow(d),
  y_sum = sum(d$count),
  converged = g$converged,
  sp = as.list(setNames(unname(g$sp), names(g$sp))),
  edf = as.list(setNames(unname(st$s.table[, "edf"]), rownames(st$s.table))),
  coef_rew = unname(coef(g)[i]),
  se_rew = sqrt(g$Vp[i, i]),
  curve_la = unname(pa$fit[, "s(la)"]),
  curve_ll = unname(pl$fit[, "s(ll)"]),
  curve_Ls = unname(ph$fit[, "s(Ls):Ws"]),
  se_Ls = unname(ph$se.fit[, "s(Ls):Ws"])
)
write(toJSON(res, auto_unbox = TRUE, digits = 12), file.path(dir, "mgcv.json"))
