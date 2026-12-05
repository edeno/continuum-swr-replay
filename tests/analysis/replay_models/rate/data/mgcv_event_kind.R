# The kind model of one synthetic unit by mgcv (REML, binomial), for
# make_mgcv_fixtures.py kind. Usage: Rscript mgcv_event_kind.R <dir>
# <dir> holds rows.csv, Ls.csv, Ws.csv, Ln.csv, Wn.csv, setup.json; writes mgcv.json.
suppressMessages(library(mgcv))
suppressMessages(library(jsonlite))
dir <- commandArgs(TRUE)[1]
setup <- fromJSON(file.path(dir, "setup.json"))
d <- read.csv(file.path(dir, "rows.csv"))
d$session <- factor(d$session)
d$Ls <- as.matrix(read.csv(file.path(dir, "Ls.csv")))
d$Ws <- as.matrix(read.csv(file.path(dir, "Ws.csv")))
d$Ln <- as.matrix(read.csv(file.path(dir, "Ln.csv")))
d$Wn <- as.matrix(read.csv(file.path(dir, "Wn.csv")))
kn <- function(b) {
  h <- (b$hi - b$lo) / (b$k - 3)
  b$lo + h * seq(-3, b$k)
}
ba <- setup$bases$arrival
bl <- setup$bases$leaving
bh <- setup$bases$history
# the basis range as mgcv computes it from the knots (a value at hi can fall
# outside it by a rounding error)
inside <- function(x, b) {
  k <- kn(b)
  pmin(pmax(x, k[4]), k[b$k + 1])
}
d$la <- inside(d$la, ba)
d$ll <- inside(d$ll, bl)
d$Ls <- inside(d$Ls, bh)
d$Ln <- inside(d$Ln, bh)
control <- gam.control(epsilon = 1e-12, newton = list(conv.tol = 1e-10))
g <- gam(
  is_swr ~ session + s(la, bs = "ps", k = ba$k, m = c(2, 2)) + rew +
    s(ll, bs = "ps", k = bl$k, m = c(2, 2)) +
    s(Ls, by = Ws, bs = "ps", k = bh$k, m = c(2, 2), pc = bh$hi) +
    s(Ln, by = Wn, bs = "ps", k = bh$k, m = c(2, 2), pc = bh$hi),
  family = binomial, method = "REML", control = control, data = d,
  knots = list(la = kn(ba), ll = kn(bl), Ls = kn(bh), Ln = kn(bh)),
  paraPen = list(rew = list(diag(1), sp = setup$rew_sp))
)
# the REML score by mgcv's own criterion at the shared fitter's penalties
# (setup$our_log_penalties, in the order la, ll, Ls, Ln; mgcv's penalty is
# its smoothing parameter times the penalty divided by S.scale)
ours <- exp(unlist(setup$our_log_penalties)) * sapply(g$smooth, function(s) s$S.scale)
at_ours <- gam(
  is_swr ~ session + s(la, bs = "ps", k = ba$k, m = c(2, 2)) + rew +
    s(ll, bs = "ps", k = bl$k, m = c(2, 2)) +
    s(Ls, by = Ws, bs = "ps", k = bh$k, m = c(2, 2), pc = bh$hi) +
    s(Ln, by = Wn, bs = "ps", k = bh$k, m = c(2, 2), pc = bh$hi),
  family = binomial, method = "REML", control = control, data = d,
  sp = c(setup$rew_sp, ours),
  knots = list(la = kn(ba), ll = kn(bl), Ls = kn(bh), Ln = kn(bh)),
  paraPen = list(rew = list(diag(1), sp = setup$rew_sp))
)
st <- summary(g)
i <- which(names(coef(g)) == "rew")
grid <- setup$history_grid_axis
n <- length(grid)
one <- matrix(1, n, 1)
nd <- data.frame(session = factor(levels(d$session)[1], levels = levels(d$session)),
                 la = ba$lo, rew = 0, ll = bl$lo)
nd <- nd[rep(1, n), ]
nd$Ls <- matrix(inside(grid, bh), n, 1); nd$Ws <- one
nd$Ln <- matrix(inside(grid, bh), n, 1); nd$Wn <- one
pr <- predict(g, nd, type = "terms", se.fit = TRUE)
res <- list(
  r_version = R.version.string,
  mgcv_version = as.character(packageVersion("mgcv")),
  n_rows = nrow(d),
  y_sum = sum(d$is_swr),
  converged = g$converged,
  sp = as.list(setNames(unname(g$sp), names(g$sp))),
  edf = as.list(setNames(unname(st$s.table[, "edf"]), rownames(st$s.table))),
  coef_rew = unname(coef(g)[i]),
  se_rew = sqrt(g$Vp[i, i]),
  curve_Ls = unname(pr$fit[, "s(Ls):Ws"]),
  se_Ls = unname(pr$se.fit[, "s(Ls):Ws"]),
  curve_Ln = unname(pr$fit[, "s(Ln):Wn"]),
  se_Ln = unname(pr$se.fit[, "s(Ln):Wn"]),
  reml = g$gcv.ubre,
  reml_at_ours = at_ours$gcv.ubre
)
write(toJSON(res, auto_unbox = TRUE, digits = 12), file.path(dir, "mgcv.json"))
