library(splines)
library(sandwich)

base_dir <- Sys.getenv("AP_PROJECT_DIR", unset = normalizePath(".", mustWork = FALSE))
data_dir <- file.path(base_dir, "data")
tab_dir  <- file.path(base_dir, "tables")
out_dir  <- file.path(base_dir, "figures")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
out_main <- file.path(out_dir, "Figure_6.pdf")

# ------------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------------
wide <- read.csv(gzfile(file.path(data_dir, "fluid_patient_wide.csv.gz")), stringsAsFactors = FALSE)
lin  <- read.csv(file.path(tab_dir, "T14_液体暴露线性模型.csv"), stringsAsFactors = FALSE)
t15  <- read.csv(file.path(tab_dir, "T15_RCS综合检验.csv"), stringsAsFactors = FALSE)
t16  <- read.csv(file.path(tab_dir, "T16_状态交互检验.csv"), stringsAsFactors = FALSE)

# Parse rcs_curves.json cleanly via python helper -> csv for Panel B (exact existing curves)
wide$male <- as.numeric(wide$sex == "Male")
for (d in 1:3) {
  wide[[paste0("s_D", d, "_S2")]] <- as.numeric(wide[[paste0("state_D", d)]] == "S2")
  wide[[paste0("s_D", d, "_S3")]] <- as.numeric(wide[[paste0("state_D", d)]] == "S3")
}
wide$age10 <- wide$age / 10.0

rcs_basis <- function(x, knots) {
  k1 <- knots[1]; k2 <- knots[2]; k3 <- knots[3]
  (pmax(x - k1, 0)^3 - (k3 - k1)/(k3 - k2) * pmax(x - k2, 0)^3 + (k2 - k1)/(k3 - k2) * pmax(x - k3, 0)^3) / (k3 - k1)^2
}

# 50-dataset log-scale PMM weight imputation (matching 08_fluid_models.py)
set.seed(20261206)
impute_weight_pmm <- function(df, m = 50, donors = 5) {
  d <- df
  h_med <- median(d$height, na.rm = TRUE)
  d$height_f <- ifelse(is.na(d$height), h_med, d$height)
  d$height_miss <- as.numeric(is.na(d$height))
  preds <- c("age", "male", "height_f", "height_miss",
             "s_D1_S2", "s_D1_S3", "s_D2_S2", "s_D2_S3", "s_D3_S2", "s_D3_S3",
             "hr_D1", "map_D1", "hct_D1", "log_bun_D1", "log_lac_D1", "log_urine_D1",
             "intake2_ml", "balance2_ml", "intake3_ml", "balance3_ml", "death")
  if (any(!is.na(d$year))) {
    ymed <- median(d$year, na.rm = TRUE)
    d$year_c <- ifelse(is.na(d$year), 0.0, d$year - ymed)
    preds <- c(preds, "year_c")
  }
  preds <- preds[preds %in% names(d)]
  Xdf <- d[, preds, drop = FALSE]
  keep_cols <- sapply(Xdf, function(col) {
    v <- suppressWarnings(as.numeric(col))
    v[!is.finite(v)] <- NA
    sum(!is.na(v)) >= 10 && length(unique(v[!is.na(v)])) >= 2
  })
  Xdf <- Xdf[, keep_cols, drop = FALSE]
  Xmat <- sapply(Xdf, function(col) {
    v <- suppressWarnings(as.numeric(col))
    v[!is.finite(v)] <- NA
    med <- median(v, na.rm = TRUE)
    if (!is.finite(med)) med <- 0.0
    ifelse(is.na(v), med, v)
  })
  Xmat <- cbind(const = 1.0, Xmat)
  y <- log(as.numeric(d$weight))
  obs <- is.finite(y)
  Xo <- Xmat[obs, , drop = FALSE]; yo <- y[obs]
  Xm <- Xmat[!obs, , drop = FALSE]
  # QR / SVD pseudoinverse for numerical stability
  sv <- svd(Xo)
  tol <- max(dim(Xo)) * .Machine$double.eps * max(sv$d)
  d_inv <- ifelse(sv$d > tol, 1 / sv$d, 0)
  XtX_inv <- sv$v %*% diag(d_inv^2, length(d_inv)) %*% t(sv$v)
  beta <- as.vector(XtX_inv %*% crossprod(Xo, yo))
  resid <- yo - as.vector(Xo %*% beta)
  sigma2 <- sum(resid^2) / max(length(yo) - ncol(Xo), 1)
  cov_b <- sigma2 * XtX_inv
  # Cholesky/eigen square root of cov_b
  eg <- eigen(cov_b, symmetric = TRUE)
  eg_vals <- pmax(eg$values, 0)
  L <- eg$vectors %*% diag(sqrt(eg_vals), length(eg_vals))

  base_w <- as.numeric(d$weight)
  W <- matrix(NA_real_, nrow = m, ncol = nrow(d))
  for (i in seq_len(m)) {
    bstar <- beta + as.vector(L %*% rnorm(ncol(Xo)))
    po <- as.vector(Xo %*% bstar)
    pm <- as.vector(Xm %*% bstar)
    ord <- order(po)
    po_s <- po[ord]; yo_s <- yo[ord]
    draw <- numeric(length(pm))
    if (length(pm) > 0) {
      for (j in seq_along(pm)) {
        pos <- findInterval(pm[j], po_s)
        lo <- max(1L, pos - floor(donors / 2) + 1L)
        hi <- min(length(po_s), lo + donors - 1L)
        lo <- max(1L, hi - donors + 1L)
        draw[j] <- sample(yo_s[lo:hi], 1)
      }
    }
    w <- base_w
    w[!obs] <- exp(draw)
    W[i, ] <- w
  }
  W
}

cohorts <- c("Local", "MIMIC")
imps <- list()
for (co in cohorts) {
  sub <- wide[wide$cohort == co, ]
  rownames(sub) <- NULL
  imps[[co]] <- list(sub = sub, W = impute_weight_pmm(sub, m = 50, donors = 5))
}

# ------------------------------------------------------------------
# 2. Fit Panel B (pooled D2/D3 RCS) & Panel C (interaction RCS: S3 vs non-S3 on D2)
# ------------------------------------------------------------------
fit_panel_b <- function(co, day, metric) {
  sub <- imps[[co]]$sub; W <- imps[[co]]$W
  prior_col <- if (day == 2) "state_D1" else "state_D2"
  vol_col   <- paste0(metric, day, "_ml")
  vol <- as.numeric(sub[[vol_col]])
  keep <- (sub[[prior_col]] %in% c("S1", "S2", "S3")) & is.finite(vol) & is.finite(sub$death) & is.finite(sub$age)
  d0 <- sub[keep, ]
  vol0 <- vol[keep]
  W0 <- W[, keep, drop = FALSE]

  knots_mat <- matrix(NA_real_, nrow = nrow(W0), ncol = 3)
  for (i in seq_len(nrow(W0))) {
    x <- vol0 / W0[i, ] / 10.0
    knots_mat[i, ] <- quantile(x, c(0.10, 0.50, 0.90), names = FALSE)
  }
  knots <- colMeans(knots_mat)
  x_ref_data <- vol0 / W0[1, ] / 10.0
  gx <- seq(quantile(x_ref_data, 0.05), quantile(x_ref_data, 0.95), length.out = 61)
  x0 <- as.numeric(quantile(x_ref_data, 0.10))
  h0 <- rcs_basis(x0, knots)
  hg <- rcs_basis(gx, knots)
  dx <- gx - x0; dh <- hg - h0

  Ls <- matrix(NA_real_, nrow = nrow(W0), ncol = length(gx))
  Vs <- matrix(NA_real_, nrow = nrow(W0), ncol = length(gx))
  for (i in seq_len(nrow(W0))) {
    x <- vol0 / W0[i, ] / 10.0
    df <- data.frame(
      death = d0$death,
      x = x,
      h = rcs_basis(x, knots),
      age10 = d0$age10,
      male = d0$male,
      s2 = as.numeric(d0[[prior_col]] == "S2"),
      s3 = as.numeric(d0[[prior_col]] == "S3"),
      pid = d0$pid
    )
    fit <- glm(death ~ x + h + age10 + male + s2 + s3, data = df, family = binomial())
    V <- vcovCL(fit, cluster = df$pid, type = "HC0")
    b <- coef(fit)[c("x", "h")]
    Vb <- V[c("x", "h"), c("x", "h")]
    Ls[i, ] <- b[1] * dx + b[2] * dh
    Vs[i, ] <- Vb[1,1] * dx^2 + 2 * Vb[1,2] * dx * dh + Vb[2,2] * dh^2
  }
  qbar <- colMeans(Ls)
  ubar <- colMeans(Vs)
  bvar <- apply(Ls, 2, var)
  se <- sqrt(ubar + (1 + 1 / nrow(W0)) * bvar)
  list(grid = gx, or = exp(qbar), lo = exp(qbar - 1.96 * se), hi = exp(qbar + 1.96 * se), ref = x0)
}

fit_panel_c <- function(co, metric) {
  sub <- imps[[co]]$sub; W <- imps[[co]]$W
  prior_col <- "state_D1"
  vol_col   <- paste0(metric, "2_ml")
  vol <- as.numeric(sub[[vol_col]])
  keep <- (sub[[prior_col]] %in% c("S1", "S2", "S3")) & is.finite(vol) & is.finite(sub$death) & is.finite(sub$age)
  d0 <- sub[keep, ]
  vol0 <- vol[keep]
  W0 <- W[, keep, drop = FALSE]

  knots_mat <- matrix(NA_real_, nrow = nrow(W0), ncol = 3)
  for (i in seq_len(nrow(W0))) {
    x <- vol0 / W0[i, ] / 10.0
    knots_mat[i, ] <- quantile(x, c(0.10, 0.50, 0.90), names = FALSE)
  }
  knots <- colMeans(knots_mat)
  x_ref_data <- vol0 / W0[1, ] / 10.0
  # Common x-grid across 5th-95th percentile
  gx <- seq(quantile(x_ref_data, 0.05), quantile(x_ref_data, 0.95), length.out = 61)
  x0 <- as.numeric(quantile(x_ref_data, 0.10))
  h0 <- rcs_basis(x0, knots)
  hg <- rcs_basis(gx, knots)
  dx <- gx - x0; dh <- hg - h0

  Ls_non <- matrix(NA_real_, nrow = nrow(W0), ncol = length(gx))
  Vs_non <- matrix(NA_real_, nrow = nrow(W0), ncol = length(gx))
  Ls_s3  <- matrix(NA_real_, nrow = nrow(W0), ncol = length(gx))
  Vs_s3  <- matrix(NA_real_, nrow = nrow(W0), ncol = length(gx))

  for (i in seq_len(nrow(W0))) {
    x <- vol0 / W0[i, ] / 10.0
    df <- data.frame(
      death = d0$death,
      x = x,
      h = rcs_basis(x, knots),
      age10 = d0$age10,
      male = d0$male,
      s2 = as.numeric(d0[[prior_col]] == "S2"),
      s3 = as.numeric(d0[[prior_col]] == "S3"),
      pid = d0$pid
    )
    df$xs3 <- df$x * df$s3
    df$hs3 <- df$h * df$s3
    fit <- glm(death ~ x + h + s3 + xs3 + hs3 + age10 + male + s2, data = df, family = binomial())
    V <- vcovCL(fit, cluster = df$pid, type = "HC0")
    cf <- coef(fit)

    # Non-S3 slope: (x, h)
    idx_non <- c("x", "h")
    b_non <- cf[idx_non]; V_non <- V[idx_non, idx_non]
    Ls_non[i, ] <- b_non[1] * dx + b_non[2] * dh
    Vs_non[i, ] <- V_non[1,1] * dx^2 + 2 * V_non[1,2] * dx * dh + V_non[2,2] * dh^2

    # S3 slope: (x + xs3, h + hs3)
    idx_s3 <- c("x", "h", "xs3", "hs3")
    b_s3 <- cf[idx_s3]; V_s3 <- V[idx_s3, idx_s3]
    # contrast matrix C (n_grid x 4): [dx, dh, dx, dh]
    Cmat <- cbind(dx, dh, dx, dh)
    Ls_s3[i, ] <- as.vector(Cmat %*% b_s3)
    Vs_s3[i, ] <- rowSums((Cmat %*% V_s3) * Cmat)
  }

  pool <- function(Ls, Vs) {
    qbar <- colMeans(Ls)
    ubar <- colMeans(Vs)
    bvar <- apply(Ls, 2, var)
    se <- sqrt(ubar + (1 + 1 / nrow(W0)) * bvar)
    list(grid = gx, or = exp(qbar), lo = exp(qbar - 1.96 * se), hi = exp(qbar + 1.96 * se))
  }

  # Pull exact interaction p and q from Table S15 (T16_状态交互检验.csv)
  row_int <- t16[t16$cohort_en == co & t16$expo_day == "D2" & t16$metric == metric & t16$scale == "per10mlkg", ]
  list(
    non_s3 = pool(Ls_non, Vs_non),
    s3     = pool(Ls_s3, Vs_s3),
    n_s3   = sum(d0[[prior_col]] == "S3"),
    n_non  = sum(d0[[prior_col]] != "S3"),
    p_int  = row_int$p[1],
    q_int  = row_int$q[1],
    or_int = row_int$OR_interaction[1]
  )
}

cat("Computing Panel B & corrected Panel C interaction RCS curves...\n")
pb <- list()
pc <- list()
for (co in cohorts) {
  for (metric in c("intake", "balance")) {
    for (day in c(2, 3)) {
      pb[[paste(co, metric, day, sep = "_")]] <- fit_panel_b(co, day, metric)
    }
    pc[[paste(co, metric, sep = "_")]] <- fit_panel_c(co, metric)
    r <- pc[[paste(co, metric, sep = "_")]]
    cat(sprintf("  %s %s (D2): n_S3=%d, n_nonS3=%d | S3 OR@p90=%.2f [%.2f-%.2f] vs non-S3 OR@p90=%.2f [%.2f-%.2f] | p_int=%.3f, q_int=%.2f\n",
                co, metric, r$n_s3, r$n_non,
                r$s3$or[55], r$s3$lo[55], r$s3$hi[55],
                r$non_s3$or[55], r$non_s3$lo[55], r$non_s3$hi[55],
                r$p_int, r$q_int))
  }
}

# ------------------------------------------------------------------
# 3. Draw publication-grade composite Figure 6 (Panels A, B, C)
# ------------------------------------------------------------------
draw_fig6 <- function(pdf_path) {
  pdf(pdf_path, width = 13.4, height = 10.6, family = "Times", useDingbats = FALSE)

  # Layout:
  # Top half (y: 0.53 to 0.98): Panel A (left: per 10 mL/kg, right: per 1 L)
  # Bottom-left (x: 0.00 to 0.50, y: 0.00 to 0.49): Panel B (2x2 grid)
  # Bottom-right (x: 0.50 to 1.00, y: 0.00 to 0.49): Panel C (2x2 grid)
  par(oma = c(0, 0, 0, 0))

  col_local <- "#3D6E8F"
  col_mimic <- "#7F9E76"
  col_d2    <- "#2A6F8E"
  col_d3    <- "#C1443C"
  col_s3    <- "#A62626"
  col_nons3 <- "#3D6E8F"

  # ---- Helper for Panel A forest ----
  draw_forest <- function(fig_box, scale_name, title_txt, show_ylabels = TRUE) {
    par(fig = fig_box, new = (fig_box[1] > 0.1), mar = c(3.2, if (show_ylabels) 5.8 else 1.2, 2.4, 13.5), mgp = c(1.8, 0.55, 0), tcl = -0.25)
    g <- lin[lin$scale == scale_name, ]
    rows_spec <- data.frame(
      co_en = c(rep("Local", 4), rep("MIMIC", 4)),
      day   = rep(c("D2", "D2", "D3", "D3"), 2),
      met   = rep(c("intake", "balance", "intake", "balance"), 2),
      lab   = rep(c("D2 intake", "D2 balance", "D3 intake", "D3 balance"), 2),
      ypos  = c(8.5, 7.5, 6.5, 5.5, 3.6, 2.6, 1.6, 0.6),
      stringsAsFactors = FALSE
    )
    xlims <- if (scale_name == "per10mlkg") c(0.84, 1.55) else c(0.84, 1.88)
    plot(NA, xlim = xlims, ylim = c(0.0, 9.6), log = "x", xaxt = "n", yaxt = "n",
         xlab = "", ylab = "", bty = "n", xaxs = "i")
    ticks <- if (scale_name == "per10mlkg") c(0.85, 1.0, 1.2, 1.5) else c(0.85, 1.0, 1.2, 1.5, 1.8)
    axis(1, at = ticks, labels = sprintf("%.2g", ticks), cex.axis = 0.88, col = "#333333")
    axis(2, at = rows_spec$ypos, labels = if (show_ylabels) rows_spec$lab else FALSE,
         las = 1, cex.axis = 0.88, col = "#333333", tick = TRUE)
    abline(v = ticks, col = "#EAEAEA", lty = 3)
    abline(v = 1.0, col = "#555555", lty = 2, lwd = 1.0)
    box(bty = "l", col = "#333333")
    title(main = title_txt, cex.main = 1.02, font.main = 1, line = 0.8)

    # Cohort headers
    text(xlims[1] * 1.03, 9.25, "Local ICU", adj = 0, font = 2, cex = 0.88, col = col_local)
    text(xlims[1] * 1.03, 4.35, "MIMIC-IV",  adj = 0, font = 2, cex = 0.88, col = col_mimic)

    # Right-side annotation table (in user coords outside plot via xpd=TRUE)
    par(xpd = TRUE)
    u <- par("usr") # log10 scale for x!
    x_or <- 10^(u[2] + (u[2] - u[1]) * 0.04)
    x_q  <- 10^(u[2] + (u[2] - u[1]) * 0.44)
    x_n  <- 10^(u[2] + (u[2] - u[1]) * 0.68)
    text(x_or, 9.6, "OR (95% CI)", adj = 0, font = 2, cex = 0.82)
    text(x_q,  9.6, expression(bolditalic(q) ~ bold("(BH)")), adj = 0, cex = 0.82)
    text(x_n,  9.6, "n",           adj = 0, font = 2, cex = 0.82)

    for (k in seq_len(nrow(rows_spec))) {
      rr <- g[g$cohort_en == rows_spec$co_en[k] & g$expo_day == rows_spec$day[k] & g$metric == rows_spec$met[k], ]
      col_k <- if (rows_spec$co_en[k] == "Local") col_local else col_mimic
      y <- rows_spec$ypos[k]
      segments(rr$lo, y, rr$hi, y, col = col_k, lwd = 1.8)
      points(rr$OR, y, pch = 19, col = col_k, cex = 1.15)
      text(x_or, y, sprintf("%.2f (%.2f-%.2f)", rr$OR, rr$lo, rr$hi), adj = 0, cex = 0.78, col = "#222222")
      qexpr <- if (rr$q < 0.001) expression(italic(q) < 0.001) else bquote(italic(q) == .(sprintf("%.3f", rr$q)))
      text(x_q, y, qexpr, adj = 0, cex = 0.76, col = "#555555")
      text(x_n, y, sprintf("%d", round(rr$n)), adj = 0, cex = 0.76, col = "#666666")
    }
    par(xpd = FALSE)
  }

  draw_forest(c(0.01, 0.53, 0.54, 0.98), "per10mlkg", "Per 10 mL/kg body weight", show_ylabels = TRUE)
  draw_forest(c(0.53, 0.99, 0.54, 0.98), "per1L",     "Per 1 L",                  show_ylabels = FALSE)

  # Panel A footnote & label
  par(fig = c(0, 1, 0, 1), new = TRUE, mar = c(0, 0, 0, 0))
  plot.new()
  text(0.015, 0.982, "A", font = 2, cex = 1.6, adj = c(0, 1))
  text(0.50, 0.532, expression(italic(q) ~ "= Benjamini-Hochberg FDR across 8 tests within each metric scale (2 cohorts" %*% "2 exposure days" %*% "2 metrics)."),
       cex = 0.76, col = "#555555")
  text(0.015, 0.495, "B", font = 2, cex = 1.6, adj = c(0, 1))
  text(0.515, 0.495, "C", font = 2, cex = 1.6, adj = c(0, 1))

  # ---- Helper for Panel B (2x2) ----
  b_specs <- list(
    list(co = "Local", met = "intake",  box = c(0.02, 0.26, 0.25, 0.48), title = "Local ICU: intake",  ylab = TRUE,  leg = TRUE),
    list(co = "MIMIC", met = "intake",  box = c(0.26, 0.49, 0.25, 0.48), title = "MIMIC-IV: intake",   ylab = FALSE, leg = FALSE),
    list(co = "Local", met = "balance", box = c(0.02, 0.26, 0.01, 0.24), title = "Local ICU: balance", ylab = TRUE,  leg = FALSE),
    list(co = "MIMIC", met = "balance", box = c(0.26, 0.49, 0.01, 0.24), title = "MIMIC-IV: balance",  ylab = FALSE, leg = FALSE)
  )
  for (sp in b_specs) {
    par(fig = sp$box, new = TRUE, mar = c(3.1, if (sp$ylab) 3.7 else 2.2, 1.8, 0.7), mgp = c(1.8, 0.45, 0), tcl = -0.22)
    c2 <- pb[[paste(sp$co, sp$met, 2, sep = "_")]]
    c3 <- pb[[paste(sp$co, sp$met, 3, sep = "_")]]
    xlim <- range(c(c2$grid, c3$grid))
    plot(NA, xlim = xlim, ylim = c(0.45, 4.3), log = "y", yaxt = "n",
         xlab = "Fluid volume (per 10 mL/kg)", ylab = if (sp$ylab) "OR relative to 10th percentile" else "",
         cex.lab = 0.80, cex.axis = 0.78, bty = "l", col.axis = "#333333")
    axis(2, at = c(0.5, 0.7, 1, 1.5, 2, 3, 4), labels = c("0.5", "0.7", "1", "1.5", "2", "3", "4"),
         las = 1, cex.axis = 0.76, col = "#333333")
    grid(col = "#EAEAEA", lty = 3)
    abline(h = 1, col = "#666666", lty = 2, lwd = 0.85)
    polygon(c(c2$grid, rev(c2$grid)), c(pmax(c2$lo, 0.45), rev(pmin(c2$hi, 4.3))),
            col = adjustcolor(col_d2, alpha.f = 0.16), border = NA)
    polygon(c(c3$grid, rev(c3$grid)), c(pmax(c3$lo, 0.45), rev(pmin(c3$hi, 4.3))),
            col = adjustcolor(col_d3, alpha.f = 0.16), border = NA)
    lines(c2$grid, c2$or, col = col_d2, lwd = 1.7)
    lines(c3$grid, c3$or, col = col_d3, lwd = 1.7)
    title(main = sp$title, cex.main = 0.88, font.main = 1, line = 0.5)
    # 2-df Wald joint RCS P and BH q values from T15 (per10mlkg)
    r2 <- t15[t15$cohort_en == sp$co & t15$expo_day == "D2" & t15$metric == sp$met & t15$scale == "per10mlkg", ]
    r3 <- t15[t15$cohort_en == sp$co & t15$expo_day == "D3" & t15$metric == sp$met & t15$scale == "per10mlkg", ]
    fmt_pq <- function(lbl, pv, qv) {
      if (pv < 0.001 && qv < 0.001) {
        bquote(.(lbl) ~ italic(p) < 0.001 ~ "(" * italic(q) < 0.001 * ")")
      } else if (pv < 0.001) {
        bquote(.(lbl) ~ italic(p) < 0.001 ~ "(" * italic(q) == .(sprintf("%.3f", qv)) * ")")
      } else {
        bquote(.(lbl) ~ italic(p) == .(sprintf("%.3f", pv)) ~ "(" * italic(q) == .(sprintf("%.3f", qv)) * ")")
      }
    }
    text(xlim[2], 0.56, fmt_pq("D2:", r2$p_joint[1], r2$q[1]), adj = c(1, 0), cex = 0.67, col = col_d2)
    text(xlim[2], 0.46, fmt_pq("D3:", r3$p_joint[1], r3$q[1]), adj = c(1, 0), cex = 0.67, col = col_d3)
    if (sp$leg) {
      legend("topleft", legend = c("D2 fluid (D1 state)", "D3 fluid (D2 state)"),
             col = c(col_d2, col_d3), lwd = 1.7, bty = "n", cex = 0.72, seg.len = 1.5)
    }
  }

  # ---- Helper for CORRECTED Panel C (2x2, true S3 x RCS interaction) ----
  c_specs <- list(
    list(co = "Local", met = "intake",  box = c(0.52, 0.76, 0.25, 0.48), title = "Local ICU: intake (D2)",  ylab = TRUE,  leg = TRUE),
    list(co = "MIMIC", met = "intake",  box = c(0.76, 0.99, 0.25, 0.48), title = "MIMIC-IV: intake (D2)",   ylab = FALSE, leg = FALSE),
    list(co = "Local", met = "balance", box = c(0.52, 0.76, 0.01, 0.24), title = "Local ICU: balance (D2)", ylab = TRUE,  leg = FALSE),
    list(co = "MIMIC", met = "balance", box = c(0.76, 0.99, 0.01, 0.24), title = "MIMIC-IV: balance (D2)",  ylab = FALSE, leg = FALSE)
  )
  for (sp in c_specs) {
    par(fig = sp$box, new = TRUE, mar = c(3.1, if (sp$ylab) 3.7 else 2.2, 1.8, 0.7), mgp = c(1.8, 0.45, 0), tcl = -0.22)
    res <- pc[[paste(sp$co, sp$met, sep = "_")]]
    c_non <- res$non_s3
    c_s3  <- res$s3
    xlim <- range(c_non$grid)
    ylim <- c(0.40, 6.5)
    plot(NA, xlim = xlim, ylim = ylim, log = "y", yaxt = "n",
         xlab = "Fluid volume (per 10 mL/kg)", ylab = if (sp$ylab) "OR relative to 10th percentile" else "",
         cex.lab = 0.80, cex.axis = 0.78, bty = "l", col.axis = "#333333")
    axis(2, at = c(0.5, 0.7, 1, 1.5, 2, 3, 5), labels = c("0.5", "0.7", "1", "1.5", "2", "3", "5"),
         las = 1, cex.axis = 0.76, col = "#333333")
    grid(col = "#EAEAEA", lty = 3)
    abline(h = 1, col = "#666666", lty = 2, lwd = 0.85)
    # Draw non-S3 first (narrower CI), then S3 (wider CI, dashed/solid distinct)
    polygon(c(c_non$grid, rev(c_non$grid)), c(pmax(c_non$lo, ylim[1]), rev(pmin(c_non$hi, ylim[2]))),
            col = adjustcolor(col_nons3, alpha.f = 0.16), border = NA)
    polygon(c(c_s3$grid, rev(c_s3$grid)), c(pmax(c_s3$lo, ylim[1]), rev(pmin(c_s3$hi, ylim[2]))),
            col = adjustcolor(col_s3, alpha.f = 0.15), border = NA)
    lines(c_non$grid, c_non$or, col = col_nons3, lwd = 1.8, lty = 1)
    lines(c_s3$grid,  c_s3$or,  col = col_s3,    lwd = 1.8, lty = 1)
    title(main = sp$title, cex.main = 0.88, font.main = 1, line = 0.5)
    # Interaction annotation in bottom-right
    text(xlim[2], ylim[1] * 1.12, bquote(italic(p)[int] == .(sprintf("%.2f", res$p_int)) ~ "(" * italic(q) == .(sprintf("%.2f", res$q_int)) * ")"), adj = c(1, 0), cex = 0.72, col = "#444444")
    if (sp$leg) {
      legend("topleft",
             legend = c("Previous day S3", "Previous day non-S3"),
             col = c(col_s3, col_nons3), lwd = 1.8, bty = "n", cex = 0.72, seg.len = 1.5)
    }
  }

  dev.off()
  cat("Saved:", pdf_path, "size:", file.info(pdf_path)$size, "bytes\n")
}

draw_fig6(out_main)
