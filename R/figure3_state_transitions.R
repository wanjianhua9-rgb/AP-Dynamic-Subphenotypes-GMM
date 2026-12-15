library(grid)

base_dir <- Sys.getenv("AP_PROJECT_DIR", unset = normalizePath(".", mustWork = FALSE))
data_dir <- file.path(base_dir, "data")
out_dir  <- file.path(base_dir, "figures")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
out_main <- file.path(out_dir, "Figure_3.pdf")

df <- read.csv(gzfile(file.path(data_dir, "patient_day_classified.csv.gz")), stringsAsFactors = FALSE)
names(df)[1] <- "pid"
cats <- c("S1", "S2", "S3", "U")
st_cols <- c(S1 = "#2A8C82", S2 = "#E09A3E", S3 = "#C04238", U = "#AAB4BE")
c_navy <- "#1F3A52"

# Helper: build D1/D2/D3 wide table per cohort for ALL patients (Panel A Sankey)
get_sankey_data <- function(co) {
  sub <- df[df$cohort == co, ]
  d1 <- sub[sub$day == 1, c("pid", "state")]; names(d1)[2] <- "D1"
  d2 <- sub[sub$day == 2, c("pid", "state")]; names(d2)[2] <- "D2"
  d3 <- sub[sub$day == 3, c("pid", "state")]; names(d3)[2] <- "D3"
  w <- merge(merge(d1, d2, by = "pid"), d3, by = "pid")
  w
}

# Helper: build pairwise in_icu_window transition matrix (Panel B)
get_trans_mat <- function(co, d0, d1) {
  sub <- df[df$cohort == co & (df$in_icu_window == TRUE | df$in_icu_window == "True" | df$in_icu_window == 1), ]
  a <- sub[sub$day == d0, c("pid", "state")]; names(a)[2] <- "s0"
  b <- sub[sub$day == d1, c("pid", "state")]; names(b)[2] <- "s1"
  m <- merge(a, b, by = "pid")
  m <- m[m$s0 %in% cats & m$s1 %in% cats, ]
  ct <- table(factor(m$s0, levels = cats), factor(m$s1, levels = cats))
  rs <- rowSums(ct)
  pct <- sweep(as.matrix(ct), 1, ifelse(rs == 0, 1, rs), "/") * 100
  list(pct = pct, n = sum(ct))
}

# Verify pairwise n matches manuscript!
for (co in c("Local", "MIMIC")) {
  t12 <- get_trans_mat(co, 1, 2)
  t23 <- get_trans_mat(co, 2, 3)
  cat(sprintf("%s: D1->D2 n=%d (S3->S3=%.1f%%) | D2->D3 n=%d (S3->S3=%.1f%%)\n",
              co, t12$n, t12$pct["S3", "S3"], t23$n, t23$pct["S3", "S3"]))
}

# Draw cubic Bezier alluvial ribbon between (x0, y0_bot..y0_top) and (x1, y1_bot..y1_top)
draw_ribbon <- function(x0, y0_bot, y0_top, x1, y1_bot, y1_top, col, alpha = 0.34) {
  t <- seq(0, 1, length.out = 36)
  cx0 <- x0 + (x1 - x0) * 0.42
  cx1 <- x0 + (x1 - x0) * 0.58
  bez <- function(p0, p1, p2, p3, tt) {
    (1 - tt)^3 * p0 + 3 * (1 - tt)^2 * tt * p1 + 3 * (1 - tt) * tt^2 * p2 + tt^3 * p3
  }
  xt  <- bez(x0, cx0, cx1, x1, t)
  yt_top <- bez(y0_top, y0_top, y1_top, y1_top, t)
  yt_bot <- bez(y0_bot, y0_bot, y1_bot, y1_bot, t)
  grid.polygon(x = c(xt, rev(xt)), y = c(yt_top, rev(yt_bot)),
               gp = gpar(fill = adjustcolor(col, alpha.f = alpha), col = NA))
}

# Draw one Sankey panel inside current viewport [0..1, 0..1]
draw_sankey <- function(co, title_txt) {
  w <- get_sankey_data(co)
  N <- nrow(w)
  bar_w <- 0.095
  xs <- c(0.18, 0.50 - bar_w/2, 0.82 - bar_w)
  gap_y <- 0.022
  y_top_max <- 0.86
  y_bot_min <- 0.11
  avail_h <- y_top_max - y_bot_min - 3 * gap_y

  # Compute stacked bar coordinates for D1, D2, D3 (top to bottom: S1, S2, S3, U)
  day_cols <- c("D1", "D2", "D3")
  coords <- list()
  for (di in 1:3) {
    cnts <- as.numeric(table(factor(w[[day_cols[di]]], levels = cats)))
    props <- cnts / N
    hs <- props * avail_h
    cur_top <- y_top_max
    mat <- matrix(0, nrow = 4, ncol = 3, dimnames = list(cats, c("bot", "top", "pct")))
    for (ci in 1:4) {
      h_i <- hs[ci]
      mat[ci, ] <- c(cur_top - h_i, cur_top, props[ci] * 100)
      cur_top <- cur_top - h_i - gap_y
    }
    coords[[di]] <- mat
  }

  # Draw flows D1->D2 and D2->D3
  for (step in 1:2) {
    c0 <- coords[[step]]; c1 <- coords[[step + 1]]
    ct <- table(factor(w[[day_cols[step]]], levels = cats),
                factor(w[[day_cols[step + 1]]], levels = cats))
    off0 <- c0[, "top"]
    off1 <- c1[, "top"]
    for (i in 1:4) {
      for (j in 1:4) {
        n_ij <- ct[i, j]
        if (n_ij == 0) next
        dh <- (n_ij / N) * avail_h
        y0_top <- off0[i]; y0_bot <- y0_top - dh; off0[i] <- y0_bot
        y1_top <- off1[j]; y1_bot <- y1_top - dh; off1[j] <- y1_bot
        draw_ribbon(xs[step] + bar_w, y0_bot, y0_top, xs[step + 1], y1_bot, y1_top,
                    col = st_cols[cats[i]], alpha = 0.30)
      }
    }
  }

  # Draw bars & crisp labels
  for (di in 1:3) {
    mat <- coords[[di]]
    for (ci in 1:4) {
      st <- cats[ci]
      yb <- mat[ci, "bot"]; yt <- mat[ci, "top"]; ym <- (yb + yt) / 2
      pct <- mat[ci, "pct"]
      grid.rect(x = xs[di], y = yb, width = bar_w, height = max(yt - yb, 0.004),
                just = c("left", "bottom"),
                gp = gpar(fill = st_cols[st], col = "white", lwd = 1.0))
      if (di == 1) {
        # Label to the left of D1
        lbl <- if (pct >= 1.5) sprintf("%s  %.1f%%", st, pct) else sprintf("%s  %.1f%%", st, pct)
        y_lbl <- if (st == "U") yb - 0.006 else ym
        grid.text(lbl, x = xs[di] - 0.016, y = y_lbl, just = c("right", "center"),
                  gp = gpar(fontsize = 9.0, fontface = "bold", col = "#222222"))
      } else if (di == 2) {
        # Crisp percentage inside D2 bar
        txt_col <- if (st == "U") "#222222" else "white"
        grid.text(sprintf("%.0f%%", pct), x = xs[di] + bar_w/2, y = ym,
                  gp = gpar(fontsize = 8.8, fontface = "bold", col = txt_col))
      } else {
        # Label to the right of D3
        grid.text(sprintf("%s  %.1f%%", st, pct), x = xs[di] + bar_w + 0.016, y = ym,
                  just = c("left", "center"),
                  gp = gpar(fontsize = 9.0, fontface = "bold", col = "#222222"))
      }
    }
    grid.text(day_cols[di], x = xs[di] + bar_w/2, y = 0.035,
              gp = gpar(fontsize = 10.5, fontface = "bold", col = c_navy))
  }

  grid.text(title_txt, x = 0.50, y = 0.945,
            gp = gpar(fontsize = 11.2, fontface = "bold", col = c_navy))
}

# Blue sequential palette (clean, high-contrast medical heatmap)
blue_pal <- colorRampPalette(c("#F7FBFF", "#DEEBF7", "#C6DBEF", "#9ECAE1", "#6BAED6", "#3182BD", "#08519C", "#08306B"))(101)

draw_heatmap <- function(pct, title_txt, show_ylab = TRUE, show_xlab = TRUE) {
  pushViewport(viewport(x = 0.02, y = 0.02, width = 0.96, height = 0.96, just = c("left", "bottom")))
  # Title
  grid.text(title_txt, x = 0.54, y = 0.955, gp = gpar(fontsize = 10.2, fontface = "bold", col = c_navy))

  x0 <- 0.14; x1 <- 0.96
  y0 <- 0.14; y1 <- 0.87
  cw <- (x1 - x0) / 4
  ch <- (y1 - y0) / 4

  for (r in 1:4) {
    for (c in 1:4) {
      v <- pct[r, c]
      col_idx <- min(101, max(1, round(v) + 1))
      cx <- x0 + (c - 1) * cw
      cy <- y1 - r * ch
      grid.rect(x = cx, y = cy, width = cw, height = ch, just = c("left", "bottom"),
                gp = gpar(fill = blue_pal[col_idx], col = "white", lwd = 1.6))
      txt_col <- if (v >= 52) "white" else "#1E2A36"
      ff <- if (r == c) "bold" else "plain"
      grid.text(sprintf("%.1f%%", v), x = cx + cw/2, y = cy + ch/2,
                gp = gpar(fontsize = 10.2, fontface = ff, col = txt_col))
      if (r == c) {
        grid.rect(x = cx + 0.002, y = cy + 0.003, width = cw - 0.004, height = ch - 0.006,
                  just = c("left", "bottom"),
                  gp = gpar(fill = NA, col = "#C0392B", lwd = 2.0))
      }
    }
  }
  # Row labels (left)
  for (r in 1:4) {
    cy <- y1 - (r - 0.5) * ch
    grid.text(cats[r], x = x0 - 0.022, y = cy, just = c("right", "center"),
              gp = gpar(fontsize = 10.0, fontface = "bold", col = "#222222"))
  }
  # Col labels (bottom)
  for (c in 1:4) {
    cx <- x0 + (c - 0.5) * cw
    grid.text(cats[c], x = cx, y = y0 - 0.032, just = c("center", "top"),
              gp = gpar(fontsize = 10.0, fontface = "bold", col = "#222222"))
  }
  if (show_ylab) {
    grid.text("Earlier day state", x = 0.030, y = (y0 + y1)/2, rot = 90,
              gp = gpar(fontsize = 9.5, col = "#333333"))
  }
  if (show_xlab) {
    grid.text("Later day state", x = (x0 + x1)/2, y = 0.015,
              gp = gpar(fontsize = 9.5, col = "#333333"))
  }
  popViewport()
}

draw_fig3 <- function(pdf_path) {
  pdf(pdf_path, width = 12.6, height = 10.6, family = "Helvetica", useDingbats = FALSE)
  grid.newpage()

  # Panel labels A and B
  grid.text("A", x = 0.014, y = 0.985, just = c("left", "top"),
            gp = gpar(fontsize = 17, fontface = "bold", col = "#111111"))
  grid.text("B", x = 0.014, y = 0.535, just = c("left", "top"),
            gp = gpar(fontsize = 17, fontface = "bold", col = "#111111"))

  # Shared horizontal legend for Panel A (top center)
  leg_items <- list(
    list(lbl = "S1: Preserved perfusion", col = st_cols["S1"]),
    list(lbl = "S2: Low Hct / preserved urine", col = st_cols["S2"]),
    list(lbl = "S3: Hypoperfusion", col = st_cols["S3"]),
    list(lbl = "U: Unclassifiable", col = st_cols["U"])
  )
  lx <- c(0.14, 0.36, 0.62, 0.79)
  for (i in 1:4) {
    grid.roundrect(x = lx[i], y = 0.962, width = 0.016, height = 0.016, just = c("left", "center"),
                   r = unit(0.003, "snpc"), gp = gpar(fill = leg_items[[i]]$col, col = NA))
    grid.text(leg_items[[i]]$lbl, x = lx[i] + 0.022, y = 0.962, just = c("left", "center"),
              gp = gpar(fontsize = 9.0, fontface = "bold", col = "#222222"))
  }

  # Panel A: Left Sankey (Local ICU) & Right Sankey (MIMIC-IV)
  pushViewport(viewport(x = 0.02, y = 0.555, width = 0.46, height = 0.385, just = c("left", "bottom")))
  draw_sankey("Local", "Local ICU (n = 3,472)")
  popViewport()

  pushViewport(viewport(x = 0.52, y = 0.555, width = 0.46, height = 0.385, just = c("left", "bottom")))
  draw_sankey("MIMIC", "MIMIC-IV (n = 1,111)")
  popViewport()

  # Subtle divider line between Panel A and Panel B
  grid.lines(x = c(0.03, 0.97), y = c(0.542, 0.542), gp = gpar(col = "#E2E8EE", lwd = 1.0))

  # Panel B: Full-width balanced 2x2 heatmaps
  t_loc_12 <- get_trans_mat("Local", 1, 2)
  t_mim_12 <- get_trans_mat("MIMIC", 1, 2)
  t_loc_23 <- get_trans_mat("Local", 2, 3)
  t_mim_23 <- get_trans_mat("MIMIC", 2, 3)

  pushViewport(viewport(x = 0.03, y = 0.305, width = 0.45, height = 0.225, just = c("left", "bottom")))
  draw_heatmap(t_loc_12$pct, sprintf("Local ICU: D1 to D2 (pairwise n = %s)", format(t_loc_12$n, big.mark = ",")),
               show_ylab = TRUE, show_xlab = FALSE)
  popViewport()

  pushViewport(viewport(x = 0.51, y = 0.305, width = 0.45, height = 0.225, just = c("left", "bottom")))
  draw_heatmap(t_mim_12$pct, sprintf("MIMIC-IV: D1 to D2 (pairwise n = %s)", format(t_mim_12$n, big.mark = ",")),
               show_ylab = FALSE, show_xlab = FALSE)
  popViewport()

  pushViewport(viewport(x = 0.03, y = 0.072, width = 0.45, height = 0.225, just = c("left", "bottom")))
  draw_heatmap(t_loc_23$pct, sprintf("Local ICU: D2 to D3 (pairwise n = %s)", format(t_loc_23$n, big.mark = ",")),
               show_ylab = TRUE, show_xlab = TRUE)
  popViewport()

  pushViewport(viewport(x = 0.51, y = 0.072, width = 0.45, height = 0.225, just = c("left", "bottom")))
  draw_heatmap(t_mim_23$pct, sprintf("MIMIC-IV: D2 to D3 (pairwise n = %s)", format(t_mim_23$n, big.mark = ",")),
               show_ylab = FALSE, show_xlab = TRUE)
  popViewport()

  # Sleek centered horizontal colorbar at bottom
  cb_x0 <- 0.28; cb_w <- 0.44; cb_y <- 0.036; cb_h <- 0.015
  n_seg <- 100
  for (k in 1:n_seg) {
    grid.rect(x = cb_x0 + (k - 1) * (cb_w / n_seg), y = cb_y, width = cb_w / n_seg + 0.0005, height = cb_h,
              just = c("left", "bottom"), gp = gpar(fill = blue_pal[k + 1], col = NA))
  }
  grid.rect(x = cb_x0, y = cb_y, width = cb_w, height = cb_h, just = c("left", "bottom"),
            gp = gpar(fill = NA, col = "#444444", lwd = 0.8))
  for (tk in seq(0, 100, 20)) {
    tx <- cb_x0 + (tk / 100) * cb_w
    grid.lines(x = c(tx, tx), y = c(cb_y - 0.004, cb_y), gp = gpar(col = "#444444", lwd = 0.8))
    grid.text(sprintf("%d%%", tk), x = tx, y = cb_y - 0.008, just = c("center", "top"),
              gp = gpar(fontsize = 8.6, col = "#333333"))
  }
  grid.text("Row-wise transition proportion (%)   [Red border = state retention]",
            x = 0.50, y = 0.008, gp = gpar(fontsize = 9.0, fontface = "bold", col = c_navy))

  dev.off()
  cat("Saved Figure 3:", pdf_path, "size:", file.info(pdf_path)$size, "bytes\n")
}

draw_fig3(out_main)
