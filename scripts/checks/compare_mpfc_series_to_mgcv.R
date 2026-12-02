# Fit the mPFC series' models of one synthetic recording day with mgcv's gam
# for compare_mpfc_series_to_mgcv.py, and write what that script compares as
# JSON.
#
# Usage: Rscript compare_mpfc_series_to_mgcv.R <dir>
#
# <dir> holds rows.csv (one row per 2 ms row of the day: session, piece,
# center, la, ll, rew, w0..w5, len, and y0, y1, ... one spike count per cell),
# events_swr.csv and events_noswr.csv (session, start) and setup.json (the
# bases, the grids, the weak penalty and the jobs); the script writes
# mgcv.json there.
#
# Every term is mgcv's own construction; nothing of the shared fitter's design
# is read:
#
# - session: one baseline per epoch (`session - 1`, unpenalized);
# - a kernel on an event set: a summation term s(L, by = W, bs = "ps", k = 13,
#   m = c(2, 2), pc = list(L = c(-0.25, 0.25))), whose L (n_rows by the most
#   events near a row) holds the lag from each event's start to the row's
#   center for the events of the row's epoch within 250 ms (W 1) and 0
#   elsewhere (W 0), built here from the events; pc with two values imposes
#   both point constraints (smooth.construct3 makes C the basis at both
#   points), so the kernel is zero at -250 and 250 ms;
# - the own history: s(Lo, by = Wo, bs = "ps", k = 10, m = c(2, 2),
#   pc = log(0.150 + c)), Lo[, k] = log(k step + c) and Wo[, k] the cell's
#   count k rows earlier when that row is in the same piece, else 0;
# - the arrival and leaving clocks: s(la) and s(ll) (bs = "ps", m = c(2, 2)),
#   mgcv's sum-to-zero constraint over the rows;
# - the reward-effect curve: s(la, by = rew) with the general linear
#   constraint of pc (a list holding the values of la on the rows with rew 1,
#   the weights 1 / n1 and 0): the curve sums to zero over the rows with rew
#   1 (with a numeric by and no pc, mgcv would impose no constraint);
# - rew and the six wells' 0/1 columns: the weak penalty by paraPen (sp fixed
#   at exp(weak log penalty) on the identity; paraPen penalties are not
#   rescaled).
#
# The knots of each "ps" smooth split [lo, hi] into k - 3 equal intervals, as
# the shared fitter's PSplineBasis. A smooth's sp multiplies mgcv's scaled
# penalty matrix: from a log penalty rho of the shared fitter, sp = exp(rho)
# tr(S) / tr(S_mgcv) (setup.json gives tr(S) of each block). The convergence
# control is tightened as in compare_regression_to_mgcv.R.
#
# The pooled choice in one fit ("pooled" jobs): the cells' rows stacked, every
# cell with its own copy of each term (its epochs' baselines, session:cell;
# each smooth with its weight matrix times the cell's 0/1 indicator), the
# copies of one term tied to one sp by id. id works with these summation
# (matrix argument) terms: the copies share the basis, the point constraints
# and the penalty scaling (S.scale is computed before the by weights, from the
# same stacked lag matrix), so one sp converts to one log penalty as above.
# No paraPen term is chosen by REML here (rew and the wells are held), so no
# block-diagonal paraPen penalty is needed.
#
# A job is one fit: a cell, a model, and either "reml" (mgcv's REML search,
# the weak penalties fixed), "fixed" (every sp given; curves, standard errors
# from Vp, coefficients, linear predictor, deviance and the REML score at
# those sp), "score" (every sp given; the REML score and edf only) or
# "pooled" (the cells stacked, each with its own copy of every term, the
# copies' smoothing parameters tied by id: mgcv's pooled REML choice).

suppressMessages(library(mgcv))
suppressMessages(library(jsonlite))
dir <- commandArgs(TRUE)[1]
setup <- fromJSON(file.path(dir, "setup.json"), simplifyVector = FALSE)
d <- read.csv(file.path(dir, "rows.csv"))
n <- nrow(d)
d$session <- factor(d$session)
control <- gam.control(epsilon = 1e-12, newton = list(conv.tol = 1e-10))

kn <- function(b) {
  h <- (b$hi - b$lo) / (b$k - 3)
  b$lo + h * seq(-3, b$k)
}
# the basis range as mgcv computes it from the knots (a value at an end can
# fall outside it by a rounding error)
inside <- function(x, b) {
  k <- kn(b)
  pmin(pmax(x, k[4]), k[b$k + 1])
}
bk <- setup$bases$kernel
bo <- setup$bases$own
ba <- setup$bases$arrival
bl <- setup$bases$leaving

# --- the kernels' matrices, from the events ------------------------------------
kernel_matrices <- function(events) {
  near <- lapply(seq_len(nrow(events)), function(e) {
    which(d$session == events$session[e] &
      abs(d$center - events$start[e]) < bk$hi)
  })
  count <- tabulate(unlist(near), nbins = n)
  m <- max(1, count)
  L <- matrix(0, n, m)
  W <- matrix(0, n, m)
  used <- integer(n)
  for (e in seq_len(nrow(events))) {
    r <- near[[e]]
    if (!length(r)) next
    used[r] <- used[r] + 1
    idx <- cbind(r, used[r])
    L[idx] <- d$center[r] - events$start[e]
    W[idx] <- 1
  }
  list(L = L, W = W, n_pairs = sum(count))
}
ks <- kernel_matrices(read.csv(file.path(dir, "events_swr.csv")))
kn_ <- kernel_matrices(read.csv(file.path(dir, "events_noswr.csv")))
d$Ls <- ks$L
d$Ws <- ks$W
d$Ln <- kn_$L
d$Wn <- kn_$W

# --- the own history's lag matrix ----------------------------------------------
n_lags <- bo$n_lags
d$Lo <- inside(matrix(log(seq_len(n_lags) * bo$step + bo$c), n, n_lags, byrow = TRUE), bo)
own_weights <- function(y) {
  W <- matrix(0, n, n_lags)
  for (k in seq_len(n_lags)) {
    if (k >= n) break
    to <- (k + 1):n
    from <- 1:(n - k)
    W[to, k] <- y[from] * (d$piece[from] == d$piece[to])
  }
  W
}

# --- the clocks and the simple terms -------------------------------------------
d$la <- inside(d$la, ba)
d$ll <- inside(d$ll, bl)
d$Wl <- as.matrix(d[, paste0("w", 0:5)])
# the constraint as the mean over the distinct values of la on the rows with
# rew 1, each weighted by its share of those rows (Predict.matrix3 returns one
# row per distinct value, so repeated values cannot be listed one by one)
la_rew <- d$la[d$rew == 1]
la_values <- unique(la_rew)
la_share <- tabulate(match(la_rew, la_values)) / length(la_rew)
pc_rew <- list(list(la = matrix(la_values, 1), matrix(la_share, 1), 0))

k_kernel <- function(v, w) {
  sprintf(
    "s(%s, by = %s, bs = \"ps\", k = bk$k, m = c(2, 2), pc = list(%s = c(bk$lo, bk$hi)))",
    v, w, v
  )
}
TERMS <- list(
  kernels = c(k_kernel("Ls", "Ws"), k_kernel("Ln", "Wn")),
  clocks = c(
    "s(la, bs = \"ps\", k = ba$k, m = c(2, 2))", "rew",
    "s(la, by = rew, bs = \"ps\", k = ba$k, m = c(2, 2), pc = pc_rew)",
    "s(ll, bs = \"ps\", k = bl$k, m = c(2, 2))", "Wl"
  ),
  own = "s(Lo, by = Wo, bs = \"ps\", k = bo$k, m = c(2, 2), pc = bo$hi)"
)
# mgcv's label of each smooth -> the block name of the shared fitter
LABELS <- unlist(setup$labels)

formula_of <- function(parts) {
  terms <- unlist(TERMS[parts])
  as.formula(paste("y ~ session - 1 +", paste(terms, collapse = " + "), "+ offset(log(len))"))
}

fit_job <- function(job) {
  parts <- unlist(job$parts)
  d$y <- d[[paste0("y", job$cell)]]
  if ("own" %in% parts) d$Wo <- own_weights(d$y)
  form <- formula_of(parts)
  knots <- list(Ls = kn(bk), Ln = kn(bk), Lo = kn(bo), la = kn(ba), ll = kn(bl))
  para <- NULL
  if ("clocks" %in% parts) {
    para <- list(rew = list(diag(1), sp = setup$weak_sp), Wl = list(diag(6), sp = setup$weak_sp))
  }
  args <- list(
    formula = form, family = poisson, method = "REML", control = control,
    data = d, knots = knots, paraPen = para
  )
  if (job$method != "reml") {
    G <- do.call(gam, c(args, list(fit = FALSE)))
    labels <- sapply(G$smooth, function(s) s$label)
    tr_mgcv <- sapply(G$smooth, function(s) sum(diag(s$S[[1]])))
    rho <- unlist(job$log_penalty[LABELS[labels]])
    stopifnot(length(rho) == length(labels))
    tr_ours <- unlist(setup$trace_S[LABELS[labels]])
    sp <- exp(rho) * tr_ours / tr_mgcv
    # the full vector: the paraPen penalties' sp first, then the smooths'
    args$sp <- c(rep(setup$weak_sp, length(G$S) - length(sp)), sp)
  }
  t0 <- proc.time()[["elapsed"]]
  g <- do.call(gam, args)
  seconds <- proc.time()[["elapsed"]] - t0
  labels <- sapply(g$smooth, function(s) s$label)
  edf <- sapply(g$smooth, function(s) sum(g$edf[s$first.para:s$last.para]))
  out <- list(
    id = job$id, cell = job$cell, model = job$model, method = job$method,
    log_penalty = job$log_penalty, converged = g$converged, seconds = seconds,
    n_rows = n, y_sum = sum(d$y),
    labels = unname(LABELS[labels]),
    sp = unname(tail(g$sp, length(labels))),
    trace_S = unname(sapply(g$smooth, function(s) sum(diag(s$S[[1]])))),
    S_scale = unname(sapply(g$smooth, function(s) s$S.scale)),
    n_coef = unname(sapply(g$smooth, function(s) s$last.para - s$first.para + 1)),
    edf = unname(edf),
    reml = g$gcv.ubre
  )
  if (job$method == "score") return(out)
  curve <- function(i, x, extra = NULL) {
    sm <- g$smooth[[i]]
    nd <- data.frame(x = x, by = 1)
    names(nd) <- c(sm$term, sm$by)
    Xp <- PredictMat(sm, nd)
    C <- matrix(0, length(x), length(coef(g)))
    C[, sm$first.para:sm$last.para] <- Xp
    if (!is.null(extra)) C[, extra] <- 1
    list(
      estimate = as.numeric(C %*% coef(g)),
      se = sqrt(rowSums((C %*% g$Vp) * C))
    )
  }
  grids <- lapply(setup$grids, unlist)
  curves <- list()
  for (i in seq_along(g$smooth)) {
    label <- labels[i]
    x <- switch(label,
      "s(Ls):Ws" = grids$kernel, "s(Ln):Wn" = grids$kernel,
      "s(Lo):Wo" = inside(grids$own_axis, bo),
      "s(la)" = inside(grids$arrival_axis, ba),
      "s(la):rew" = inside(grids$arrival_axis, ba),
      "s(ll)" = inside(grids$leaving_axis, bl)
    )
    extra <- if (label == "s(la):rew") which(names(coef(g)) == "rew") else NULL
    curves[[LABELS[[label]]]] <- curve(i, x, extra)
  }
  out$curves <- curves
  para_names <- names(coef(g))[seq_len(g$nsdf)]
  out$coef_names <- para_names
  out$coef <- unname(coef(g)[para_names])
  out$se_coef <- unname(sqrt(diag(g$Vp))[seq_along(para_names)])
  if ("clocks" %in% parts) {
    # the reward-effect curve's mean over the rows with rew 1 (zero by its
    # constraint)
    i <- which(labels == "s(la):rew")
    sm <- g$smooth[[i]]
    X <- PredictMat(sm, data.frame(la = la_rew, rew = 1))
    out$reward_curve_mean <- mean(X %*% coef(g)[sm$first.para:sm$last.para])
  }
  out$deviance <- g$deviance
  out$linear_predictor <- unname(g$linear.predictors)
  out
}

# --- the pooled choice in one fit ------------------------------------------------
# The cells' rows stacked (cell after cell); every cell has its own copy of
# each term (its epochs' baselines; each smooth by the term's weights times
# the cell's 0/1 column), and the copies of one term share one smoothing
# parameter through id (id = the term's position). The coefficients are the
# cells' own and the Hessian is block diagonal, so the REML criterion is the
# sum of the cells' criteria at the shared sp: the pooled score.
SPECS <- list(
  kernels = list(
    list(L = "Ls", W = "Ws", basis = "bk", pc = "list(Ls = c(bk$lo, bk$hi))"),
    list(L = "Ln", W = "Wn", basis = "bk", pc = "list(Ln = c(bk$lo, bk$hi))")
  ),
  own = list(list(L = "Lo", W = "Wo", basis = "bo", pc = "bo$hi"))
)
pooled_job <- function(job) {
  parts <- unlist(job$parts)
  cells <- unlist(job$cells)
  B <- length(cells)
  specs <- unlist(SPECS[parts], recursive = FALSE)
  s <- d[rep(seq_len(n), B), c("session", "len")]
  s$cell <- factor(rep(cells, each = n))
  s$sc <- interaction(s$session, s$cell)
  s$y <- unlist(lapply(cells, function(b) d[[paste0("y", b)]]))
  terms <- character(0)
  for (j in seq_along(specs)) {
    sp_ <- specs[[j]]
    s[[sp_$L]] <- d[[sp_$L]][rep(seq_len(n), B), , drop = FALSE]
    for (k in seq_len(B)) {
      w <- paste0(sp_$W, k)
      W <- if (sp_$W == "Wo") own_weights(d[[paste0("y", cells[k])]]) else d[[sp_$W]]
      s[[w]] <- matrix(0, n * B, ncol(W))
      s[[w]][(k - 1) * n + seq_len(n), ] <- W
      terms <- c(terms, sprintf(
        "s(%s, by = %s, bs = \"ps\", k = %s$k, m = c(2, 2), pc = %s, id = %d)",
        sp_$L, w, sp_$basis, sp_$pc, j
      ))
    }
  }
  form <- as.formula(paste("y ~ sc - 1 +", paste(terms, collapse = " + "), "+ offset(log(len))"))
  knots <- list(Ls = kn(bk), Ln = kn(bk), Lo = kn(bo))
  t0 <- proc.time()[["elapsed"]]
  g <- gam(form, family = poisson, method = "REML", control = control, data = s, knots = knots)
  seconds <- proc.time()[["elapsed"]] - t0
  grids <- lapply(setup$grids, unlist)
  curves <- list()
  edf <- list()
  for (i in seq_along(g$smooth)) {
    sm <- g$smooth[[i]]
    j <- ((i - 1) %/% B) + 1
    k <- ((i - 1) %% B) + 1
    stopifnot(sm$term == specs[[j]]$L, sm$by == paste0(specs[[j]]$W, k))
    x <- if (specs[[j]]$L == "Lo") inside(grids$own_axis, bo) else grids$kernel
    nd <- data.frame(x = x, by = 1)
    names(nd) <- c(sm$term, sm$by)
    C <- matrix(0, length(x), length(coef(g)))
    C[, sm$first.para:sm$last.para] <- PredictMat(sm, nd)
    name <- LABELS[[paste0("s(", specs[[j]]$L, "):", specs[[j]]$W)]]
    curves[[name]][[k]] <- list(
      estimate = as.numeric(C %*% coef(g)),
      se = sqrt(rowSums((C %*% g$Vp) * C))
    )
    edf[[name]][k] <- sum(g$edf[sm$first.para:sm$last.para])
  }
  first <- g$smooth[seq(1, length(g$smooth), by = B)]
  list(
    id = job$id, model = job$model, method = job$method, cells = cells,
    converged = g$converged, seconds = seconds, n_rows = nrow(s),
    labels = unname(sapply(specs, function(x) LABELS[[paste0("s(", x$L, "):", x$W)]])),
    sp = unname(g$sp),
    trace_S = unname(sapply(first, function(sm) sum(diag(sm$S[[1]])))),
    S_scale = unname(sapply(g$smooth, function(sm) sm$S.scale)),
    edf = edf,
    reml = g$gcv.ubre,
    curves = curves
  )
}

results <- lapply(setup$jobs, function(job) {
  if (job$method == "pooled") pooled_job(job) else fit_job(job)
})
res <- list(
  r_version = R.version.string,
  mgcv_version = as.character(packageVersion("mgcv")),
  kernel_pairs = c(ks$n_pairs, kn_$n_pairs),
  jobs = results
)
writeLines(toJSON(res, digits = NA, auto_unbox = TRUE), file.path(dir, "mgcv.json"))
