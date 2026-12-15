library(grid)

base_dir <- Sys.getenv("AP_PROJECT_DIR", unset = normalizePath(".", mustWork = FALSE))
out_dir  <- file.path(base_dir, "figures")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
out_main <- file.path(out_dir, "Figure_1.pdf")

K_vals <- 1:6
bic_v  <- c(49885.1, 48329.8, 48185.9, 48208.9, 48260.0, 48384.8)
icl_v  <- c(49885.1, 49725.1, 51588.2, 52607.7, 52922.5, 53457.7)

stab_labs <- c("Bootstrap\n(20x, median)", "Pooled\nrefit", "K = 2\nrefit", "K = 4\nrefit", "Complete-case\nrefit")
stab_vals <- c(0.750, 0.541, 0.489, 0.423, 0.240)
stab_cols <- c("#2A8C82", "#5D829E", "#D4944C", "#C97A4A", "#9E5A5A")

c_navy   <- "#1F3A52"
c_blue   <- "#2B5B84"
c_green  <- "#5E8B62"
c_teal   <- "#2A8C82"
c_indigo <- "#3C4F76"
c_amber  <- "#D9913B"
c_red    <- "#B83B33"
c_slate  <- "#5A6B7C"
c_border <- "#D5DEE6"

draw_card <- function(x, y, w, h, header_col, header_txt, fill = "#FFFFFF") {
  grid.roundrect(x = x, y = y, width = w, height = h, just = c("left", "bottom"),
                 r = unit(0.012, "snpc"), gp = gpar(fill = fill, col = c_border, lwd = 1.0))
  hh <- 0.135 * h
  grid.roundrect(x = x, y = y + h - hh, width = w, height = hh, just = c("left", "bottom"),
                 r = unit(0.012, "snpc"), gp = gpar(fill = header_col, col = header_col, lwd = 0.8))
  grid.rect(x = x, y = y + h - hh, width = w, height = hh * 0.45, just = c("left", "bottom"),
            gp = gpar(fill = header_col, col = NA))
  grid.text(header_txt, x = x + w/2, y = y + h - hh/2,
            gp = gpar(col = "white", fontface = "bold", fontsize = 9.0, fontfamily = "Helvetica"))
}

draw_bullet <- function(x, y, txt, dot_col = c_indigo, txt_col = "#2C3E50", fsize = 6.9, fface = "plain") {
  grid.circle(x = x + 0.004, y = y, r = unit(1.7, "pt"), gp = gpar(fill = dot_col, col = NA))
  grid.text(txt, x = x + 0.012, y = y, just = c("left", "center"),
            gp = gpar(fontsize = fsize, col = txt_col, fontface = fface))
}

draw_arrow_h <- function(x1, x2, y) {
  grid.lines(x = c(x1, x2), y = c(y, y),
             arrow = arrow(type = "closed", length = unit(0.11, "inches"), angle = 24),
             gp = gpar(col = "#7C8E9E", fill = "#7C8E9E", lwd = 1.4))
}

draw_fig1 <- function(pdf_path) {
  pdf(pdf_path, width = 12.6, height = 8.9, family = "Helvetica", useDingbats = FALSE)

  # ================================================================
  # 1. DRAW PANEL B FIRST (initializes single PDF page cleanly!)
  # ================================================================
  par(fig = c(0.02, 0.50, 0.01, 0.45), mar = c(4.0, 4.8, 2.5, 1.4), mgp = c(2.6, 0.6, 0), tcl = -0.25, family = "Helvetica")
  plot(K_vals, bic_v, type = "n", ylim = c(47800, 53800), xlim = c(0.8, 6.2),
       xaxt = "n", yaxt = "n", xlab = "Number of components (K)", ylab = "Information criterion",
       bty = "l", cex.lab = 0.94, col.lab = "#111111")
  axis(1, at = 1:6, cex.axis = 0.86, col = "#333333")
  axis(2, at = seq(48000, 53000, by = 1000), labels = format(seq(48000, 53000, by = 1000), big.mark = ","),
       las = 1, cex.axis = 0.84, col = "#333333")
  grid(col = "#EAEAEA", lty = 3)
  abline(v = 3, col = c_teal, lty = 2, lwd = 1.2)
  lines(K_vals, icl_v, col = "#C77B30", lty = 2, lwd = 1.9)
  points(K_vals, icl_v, pch = 15, col = "#C77B30", cex = 1.15)
  lines(K_vals, bic_v, col = c_blue, lty = 1, lwd = 2.0)
  points(K_vals, bic_v, pch = 19, col = c_blue, cex = 1.2)
  points(3, bic_v[3], pch = 21, bg = c_teal, col = c_navy, cex = 1.45, lwd = 1.3)
  arrows(3.85, 49500, 3.08, bic_v[3] + 180, length = 0.07, col = c_teal, lwd = 1.2)
  text(3.90, 49700, "BIC minimum: K = 3\n(BIC = 48,185.9; entropy = 0.490)",
       adj = c(0, 0.5), cex = 0.78, font = 2, col = c_teal)
  legend("topleft", legend = c("BIC (primary criterion)", "ICL (entropy-penalized)"),
         col = c(c_blue, "#C77B30"), pch = c(19, 15), lty = c(1, 2), lwd = 1.9, bty = "n", cex = 0.82)
  title(main = "Model selection (Local ICU D1, n = 3,472)", cex.main = 0.96, font.main = 2, col.main = c_navy, line = 0.8)

  par(fig = c(0.51, 0.985, 0.01, 0.45), new = TRUE, mar = c(4.0, 4.4, 2.5, 1.0), mgp = c(2.5, 0.6, 0), tcl = -0.25, family = "Helvetica")
  bp <- barplot(stab_vals, names.arg = stab_labs, col = stab_cols, border = NA,
                ylim = c(0, 1.02), ylab = "Agreement with primary model (ARI)",
                cex.names = 0.80, cex.axis = 0.86, cex.lab = 0.94, las = 1, space = 0.42, axes = FALSE)
  axis(2, at = seq(0, 1, 0.2), labels = sprintf("%.1f", seq(0, 1, 0.2)), las = 1, cex.axis = 0.86, col = "#333333")
  abline(h = seq(0.2, 1.0, 0.2), col = "#EAEAEA", lty = 3)
  abline(h = 0.5, col = "#999999", lty = 2, lwd = 0.8)
  barplot(stab_vals, col = stab_cols, border = NA, add = TRUE, space = 0.42, axes = FALSE, names.arg = rep("", 5))
  box(bty = "l", col = "#333333")
  segments(bp[1], 0.596, bp[1], 0.785, col = c_navy, lwd = 1.6)
  segments(bp[1] - 0.12, 0.596, bp[1] + 0.12, 0.596, col = c_navy, lwd = 1.4)
  segments(bp[1] - 0.12, 0.785, bp[1] + 0.12, 0.785, col = c_navy, lwd = 1.4)
  y_txt <- c(0.82, stab_vals[-1] + 0.035)
  text(bp, y_txt, sprintf("%.2f", stab_vals), cex = 0.85, font = 2, col = "#222222")
  text(bp[1], 0.885, "(IQR 0.60-0.79)", cex = 0.68, col = c_slate)
  title(main = "Classification stability & refit sensitivity", cex.main = 0.96, font.main = 2, col.main = c_navy, line = 0.8)

  # ================================================================
  # 2. OVERLAY PANEL A ON TOP HALF (same single page, NO grid.newpage!)
  # ================================================================
  pushViewport(viewport(x = 0, y = 0, width = 1, height = 1, just = c("left", "bottom")))
  grid.text("A", x = 0.015, y = 0.980, just = c("left", "top"),
            gp = gpar(fontsize = 16, fontface = "bold", col = "#111111"))
  grid.text("B", x = 0.015, y = 0.460, just = c("left", "top"),
            gp = gpar(fontsize = 16, fontface = "bold", col = "#111111"))
  popViewport()

  pushViewport(viewport(x = 0, y = 0.47, width = 1, height = 0.53, just = c("left", "bottom")))

  cy <- 0.14; ch <- 0.77
  w1 <- 0.215; w2 <- 0.225; w3 <- 0.225; w4 <- 0.225
  gap <- 0.023
  x1 <- 0.025
  x2 <- x1 + w1 + gap
  x3 <- x2 + w2 + gap
  x4 <- x3 + w3 + gap

  # ---- Card 1: Two ICU Cohorts ----
  draw_card(x1, cy, w1, ch, c_blue, "1. Two ICU Cohorts (N = 4,583)")
  sub_h <- 0.258; sub_w <- w1 - 0.024
  sx <- x1 + 0.012
  y1a <- cy + 0.370
  grid.roundrect(x = sx, y = y1a, width = sub_w, height = sub_h, just = c("left", "bottom"),
                 r = unit(0.01, "snpc"), gp = gpar(fill = "#F0F5FA", col = "#C4D6E6", lwd = 0.8))
  grid.rect(x = sx, y = y1a, width = 0.006, height = sub_h, just = c("left", "bottom"),
            gp = gpar(fill = c_blue, col = NA))
  grid.text("Derivation: Local ICU", x = sx + 0.013, y = y1a + sub_h - 0.042, just = c("left", "center"),
            gp = gpar(fontsize = 8.4, fontface = "bold", col = c_navy))
  grid.text("n = 3,472 (2012-2025)", x = sx + 0.013, y = y1a + sub_h - 0.105, just = c("left", "center"),
            gp = gpar(fontsize = 8.2, fontface = "bold", col = c_blue))
  grid.text("10,416 patient-days", x = sx + 0.013, y = y1a + sub_h - 0.160, just = c("left", "center"),
            gp = gpar(fontsize = 7.6, col = c_slate))
  grid.text("All parameters frozen on D1", x = sx + 0.013, y = y1a + 0.040, just = c("left", "center"),
            gp = gpar(fontsize = 7.2, fontface = "italic", col = c_slate))

  y1b <- cy + 0.065
  grid.roundrect(x = sx, y = y1b, width = sub_w, height = sub_h, just = c("left", "bottom"),
                 r = unit(0.01, "snpc"), gp = gpar(fill = "#F1F7F1", col = "#C3DAC4", lwd = 0.8))
  grid.rect(x = sx, y = y1b, width = 0.006, height = sub_h, just = c("left", "bottom"),
            gp = gpar(fill = c_green, col = NA))
  grid.text("External: MIMIC-IV", x = sx + 0.013, y = y1b + sub_h - 0.042, just = c("left", "center"),
            gp = gpar(fontsize = 8.4, fontface = "bold", col = "#244A28"))
  grid.text("n = 1,111 ICU stays", x = sx + 0.013, y = y1b + sub_h - 0.105, just = c("left", "center"),
            gp = gpar(fontsize = 8.2, fontface = "bold", col = c_green))
  grid.text("3,333 patient-days", x = sx + 0.013, y = y1b + sub_h - 0.160, just = c("left", "center"),
            gp = gpar(fontsize = 7.6, col = c_slate))
  grid.text("Out-of-sample projection", x = sx + 0.013, y = y1b + 0.040, just = c("left", "center"),
            gp = gpar(fontsize = 7.2, fontface = "italic", col = c_slate))

  # ---- Card 2: Daily Windows & 6 Core Variables ----
  draw_card(x2, cy, w2, ch, c_teal, "2. 72-h Windows & 6 Variables")
  s2x <- x2 + 0.012; s2w <- w2 - 0.024
  grid.text("ICU admission (t = 0); left-closed, right-open:", x = s2x + s2w/2, y = cy + 0.612,
            gp = gpar(fontsize = 7.4, col = c_slate, fontface = "bold"))
  tw <- (s2w - 0.016) / 3
  tcols <- c("#2A8C82", "#3A9B90", "#54ADA3")
  tlabs <- c("D1\n0-24 h", "D2\n24-48 h", "D3\n48-72 h")
  for (k in 1:3) {
    tx <- s2x + (k - 1) * (tw + 0.008)
    grid.roundrect(x = tx, y = cy + 0.460, width = tw, height = 0.115, just = c("left", "bottom"),
                   r = unit(0.008, "snpc"), gp = gpar(fill = tcols[k], col = NA))
    grid.text(tlabs[k], x = tx + tw/2, y = cy + 0.517,
              gp = gpar(fontsize = 7.4, fontface = "bold", col = "white", lineheight = 1.05))
  }
  grid.text("13,749 total patient-days", x = s2x + s2w/2, y = cy + 0.418,
            gp = gpar(fontsize = 7.6, fontface = "bold", col = c_navy))

  grid.text("Six routine clinical variables:", x = s2x + s2w/2, y = cy + 0.358,
            gp = gpar(fontsize = 7.4, col = c_slate, fontface = "bold"))
  vchips <- c("Heart rate\n(mean, bpm)", "MAP\n(mean, mmHg)",
              "Hematocrit\n(min, %)", "Blood urea\n(max, ln)",
              "Urine output\n(24 h, ln[1+x])", "Lactate\n(max, ln)")
  cw <- (s2w - 0.008) / 2; ch_v <- 0.088
  for (idx in 1:6) {
    rr <- (idx - 1) %/% 2
    cc <- (idx - 1) %% 2
    vx <- s2x + cc * (cw + 0.008)
    vy <- cy + 0.242 - rr * (ch_v + 0.014)
    grid.roundrect(x = vx, y = vy, width = cw, height = ch_v, just = c("left", "bottom"),
                   r = unit(0.008, "snpc"), gp = gpar(fill = "#EDF6F5", col = "#B7DAD6", lwd = 0.7))
    grid.text(vchips[idx], x = vx + cw/2, y = vy + ch_v/2,
              gp = gpar(fontsize = 6.9, col = c_navy, lineheight = 1.02))
  }

  # ---- Card 3: Missing-Aware GMM ----
  draw_card(x3, cy, w3, ch, c_indigo, "3. Missing-Aware GMM (EM)")
  s3x <- x3 + 0.012; s3w <- w3 - 0.024
  grid.text("Data retention advantage (N = 13,749):", x = s3x, y = cy + 0.608, just = c("left", "center"),
            gp = gpar(fontsize = 7.5, fontface = "bold", col = c_navy))

  grid.text("All 6 variables observed (complete-case)", x = s3x, y = cy + 0.542, just = c("left", "center"),
            gp = gpar(fontsize = 7.1, col = c_slate))
  grid.roundrect(x = s3x, y = cy + 0.466, width = s3w, height = 0.048, just = c("left", "bottom"),
                 r = unit(0.005, "snpc"), gp = gpar(fill = "#E9EEF2", col = NA))
  grid.roundrect(x = s3x, y = cy + 0.466, width = s3w * 0.231, height = 0.048, just = c("left", "bottom"),
                 r = unit(0.005, "snpc"), gp = gpar(fill = "#8E9AA6", col = NA))
  grid.text("3,171 (23.1%)", x = s3x + s3w * 0.231 + 0.006, y = cy + 0.490, just = c("left", "center"),
            gp = gpar(fontsize = 7.4, fontface = "bold", col = "#5C6873"))

  grid.text("At least 3 variables observed (eligible)", x = s3x, y = cy + 0.412, just = c("left", "center"),
            gp = gpar(fontsize = 7.1, col = c_navy, fontface = "bold"))
  grid.roundrect(x = s3x, y = cy + 0.336, width = s3w, height = 0.048, just = c("left", "bottom"),
                 r = unit(0.005, "snpc"), gp = gpar(fill = "#E9EEF2", col = NA))
  grid.roundrect(x = s3x, y = cy + 0.336, width = s3w * 0.889, height = 0.048, just = c("left", "bottom"),
                 r = unit(0.005, "snpc"), gp = gpar(fill = c_teal, col = NA))
  grid.text("12,218 (88.9%)", x = s3x + s3w * 0.44, y = cy + 0.360, just = c("center", "center"),
            gp = gpar(fontsize = 7.4, fontface = "bold", col = "white"))

  grid.roundrect(x = s3x, y = cy + 0.045, width = s3w, height = 0.248, just = c("left", "bottom"),
                 r = unit(0.008, "snpc"), gp = gpar(fill = "#F3F5FA", col = "#CBD3E3", lwd = 0.7))
  draw_bullet(s3x + 0.007, cy + 0.258, "Full-covariance multivariate GMM")
  draw_bullet(s3x + 0.007, cy + 0.208, "Exact marginal likelihood (no imputation)")
  draw_bullet(s3x + 0.007, cy + 0.158, "Local D1 mean/SD frozen for validation")
  draw_bullet(s3x + 0.007, cy + 0.100, "BIC selects K = 3 (entropy = 0.490)", dot_col = c_teal, txt_col = c_indigo, fface = "bold")

  # ---- Card 4: Daily States & Classification ----
  draw_card(x4, cy, w4, ch, "#B8503A", "4. Daily States & Outcomes")
  s4x <- x4 + 0.012; s4w <- w4 - 0.024
  grid.text("Classification yield (13,749 patient-days):", x = s4x, y = cy + 0.608, just = c("left", "center"),
            gp = gpar(fontsize = 7.5, fontface = "bold", col = c_navy))

  bar_y <- cy + 0.496; bar_h <- 0.068
  grid.rect(x = s4x, y = bar_y, width = s4w * 0.861, height = bar_h, just = c("left", "bottom"),
            gp = gpar(fill = c_blue, col = "white", lwd = 0.8))
  grid.rect(x = s4x + s4w * 0.861, y = bar_y, width = s4w * 0.139, height = bar_h, just = c("left", "bottom"),
            gp = gpar(fill = "#B0BAC2", col = "white", lwd = 0.8))
  grid.text("Classifiable: 11,834 (86.1%)", x = s4x + s4w * 0.43, y = bar_y + bar_h/2,
            gp = gpar(fontsize = 7.2, fontface = "bold", col = "white"))
  grid.text("U", x = s4x + s4w * 0.93, y = bar_y + bar_h/2,
            gp = gpar(fontsize = 7.2, fontface = "bold", col = "white"))

  draw_bullet(s4x + 0.003, cy + 0.445, "Posterior >= 0.70: 6,880 (50.0%)", dot_col = c_blue, txt_col = c_navy, fsize = 7.0)
  draw_bullet(s4x + 0.003, cy + 0.395, "Unclassifiable (U): 1,915 (13.9%, <3 vars)", dot_col = "#8E9AA6", txt_col = c_slate, fsize = 6.8)

  grid.text("Three reproducible physiological states:", x = s4x, y = cy + 0.330, just = c("left", "center"),
            gp = gpar(fontsize = 7.3, fontface = "bold", col = c_navy))
  st_info <- list(
    list(lbl = "S1", desc = "Preserved perfusion & renal function", col = c_teal,  bg = "#EAF6F4"),
    list(lbl = "S2", desc = "Low Hct, preserved urine, mid urea",  col = c_amber, bg = "#FDF5EA"),
    list(lbl = "S3", desc = "Cardiorenal-metabolic hypoperfusion", col = c_red,   bg = "#FCEEEE")
  )
  for (si in 1:3) {
    sy <- cy + 0.230 - (si - 1) * 0.090
    grid.roundrect(x = s4x, y = sy, width = s4w, height = 0.074, just = c("left", "bottom"),
                   r = unit(0.008, "snpc"), gp = gpar(fill = st_info[[si]]$bg, col = st_info[[si]]$col, lwd = 0.7))
    grid.roundrect(x = s4x + 0.005, y = sy + 0.011, width = 0.030, height = 0.052, just = c("left", "bottom"),
                   r = unit(0.006, "snpc"), gp = gpar(fill = st_info[[si]]$col, col = NA))
    grid.text(st_info[[si]]$lbl, x = s4x + 0.020, y = sy + 0.037,
              gp = gpar(fontsize = 7.6, fontface = "bold", col = "white"))
    grid.text(st_info[[si]]$desc, x = s4x + 0.042, y = sy + 0.037, just = c("left", "center"),
              gp = gpar(fontsize = 6.8, col = "#222222"))
  }

  ay <- cy + ch * 0.46
  draw_arrow_h(x1 + w1 + 0.003, x2 - 0.003, ay)
  draw_arrow_h(x2 + w2 + 0.003, x3 - 0.003, ay)
  draw_arrow_h(x3 + w3 + 0.003, x4 - 0.003, ay)

  grid.roundrect(x = x1, y = 0.018, width = (x4 + w4) - x1, height = 0.085, just = c("left", "bottom"),
                 r = unit(0.008, "snpc"), gp = gpar(fill = "#F2F5F8", col = c_border, lwd = 0.8))
  grid.text("Downstream Evaluation:   72-h State Transitions   |   Severity-Adjusted Mortality & 27 Trajectories   |   Next-Day Fluid Exposure & RCS   |   Reverse Pairing, Urine Masking & 50-MI Audits",
            x = (x1 + x4 + w4) / 2, y = 0.060,
            gp = gpar(fontsize = 7.7, fontface = "bold", col = c_navy))

  popViewport()
  dev.off()
  cat("Saved single-page Figure 1:", pdf_path, "size:", file.info(pdf_path)$size, "bytes\n")
}

draw_fig1(out_main)
