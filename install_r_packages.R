# Install required R packages for reproducing publication Figures 1, 3, and 6
required_pkgs <- c("sandwich")
missing_pkgs <- required_pkgs[!(required_pkgs %in% rownames(installed.packages()))]
if (length(missing_pkgs) > 0) {
  install.packages(missing_pkgs, repos = "https://cloud.r-project.org")
}
message("All required R packages (base grid, splines, and sandwich) are ready.")
