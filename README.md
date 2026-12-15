# Dynamic Physiological Subphenotypes and Fluid Exposure in Acute Pancreatitis

Reproducible analysis and figure-generation code for the manuscript:

> **Dynamic physiological subphenotypes and fluid exposure in acute pancreatitis: a two-cohort missing-aware Gaussian mixture modeling study** *(submitted to Critical Care)*

## Overview

We analyzed **4,583 adult ICU hospitalizations** for acute pancreatitis (**13,749 patient-days** across ICU Day 1 [0–24 h], Day 2 [24–48 h], and Day 3 [48–72 h]) from an institutional derivation cohort (Local ICU, *n* = 3,472) and the external MIMIC-IV cohort (*n* = 1,111). Using six routinely available bedside variables—heart rate, mean arterial pressure (MAP), hematocrit, blood urea, 24-hour urine output, and lactate—we developed and externally validated a **parameter-frozen, full-covariance, missing-aware Gaussian mixture model (GMM)** via exact marginal likelihood without primary imputation.

Key methodological components implemented in this repository:
- **Exact marginal-likelihood EM-GMM** retaining 88.9% of patient-days ($\ge 3$ observed variables) versus 23.1% complete-case availability, with Local ICU Day 1 transformation and standardization parameters strictly frozen for external validation.
- **72-hour state transition & mortality analysis** across three reproducible states (S1 preserved perfusion/renal function; S2 low hematocrit with preserved urine output and intermediate azotemia; S3 cardiorenal-metabolic hypoperfusion) and unclassifiable (`U`) windows.
- **Next-day fluid exposure modeling** using 50-dataset log-scale predictive mean matching (PMM) weight imputation pooled via Rubin's rules, patient-level cluster-robust logistic regression, 3-knot restricted cubic splines (RCS), and explicit `S3 × rcs(fluid)` state-by-spline interaction modeling.
- **Comprehensive bias & sensitivity audits**: symmetric reverse-pairing analysis (confounding by indication), Day 3 urine-output masking (structural urine–balance circularity audit), Little's MCAR test, and 50 converged outcome-guided chained-equation multiple-imputation datasets ($\hat{R} \le 1.020$, ESS $\ge 149$).

## Repository Structure

```text
AP-Dynamic-Subphenotypes-GMM/
├── python/
│   ├── 01_prepare.py                  # Cohort harmonization, physiological bounds, D1–D3 windowing
│   ├── 02_gmm.py                      # Missing-aware EM-GMM, parameter freezing, BIC/ICL & bootstrap stability
│   ├── 03_tables.py                   # Baseline, physiological profiles, transitions, KM & adjusted mortality ORs
│   ├── 04_figures_en.py               # Publication Figures 2 & 4
│   ├── 07_fluid_exposure.py           # Daily fluid intake & balance extraction and harmonization
│   ├── 08_fluid_models.py             # 50-MI PMM weight models, linear ORs, RCS, and interaction tests
│   ├── 09_fluid_tables.py             # Fluid exposure summary tables & Benjamini–Hochberg FDR control
│   ├── 10_fluid_figures_en.py         # Supplemental fluid distribution figures
│   ├── 11_fluid_to_state.py           # Reverse-pairing analysis & Day 3 urine-masking circularity audit
│   ├── 12_reverse_figures_en.py       # Supplementary Figure S1 (reverse pairing, urine masking, MI comparison)
│   ├── 13_mi_sensitivity.py           # 50-dataset outcome-guided chained-equation MI & MCMC diagnostics
│   └── 14_mi_figures_en.py            # Supplementary missingness & MCMC convergence figures
├── R/
│   ├── figure1_study_workflow.R       # Final Figure 1 (4-stage workflow + BIC/ICL & bootstrap ARI stability)
│   ├── figure3_state_transitions.R    # Final Figure 3 (full-width Sankey + 2×2 pairwise transition matrices)
│   └── figure6_fluid_interaction_rcs.R # Final Figure 6 (forest plots + 2-df Wald RCS + S3×RCS interaction)
├── data/
│   └── README.md                      # Data access & PhysioNet MIMIC-IV instructions (no patient data stored)
├── requirements.txt                   # Python dependencies
├── install_r_packages.R               # R dependencies
├── .gitignore                         # Excludes all patient-level data and derived binaries
└── LICENSE                            # MIT License
```

## Environment Setup

### Python (≥ 3.9)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### R (≥ 4.2)
```bash
Rscript install_r_packages.R
```

## Reproducing the Analysis

```bash
export AP_RAW_DATA_DIR="/path/to/your/raw_cohorts"
export AP_PROJECT_DIR="$(pwd)"

# 1. Core subphenotyping, validation, and mortality models
python3 python/01_prepare.py
python3 python/02_gmm.py
python3 python/03_tables.py
python3 python/04_figures_en.py

# 2. Fluid exposure, RCS dose-response, and interaction models
python3 python/07_fluid_exposure.py
python3 python/08_fluid_models.py
python3 python/09_fluid_tables.py

# 3. Reverse pairing, urine-masking circularity audit, and 50-MI sensitivity
python3 python/11_fluid_to_state.py
python3 python/12_reverse_figures_en.py
python3 python/13_mi_sensitivity.py
python3 python/14_mi_figures_en.py

# 4. Publication vector figures (Figures 1, 3, and 6 with S3×RCS interaction)
Rscript R/figure1_study_workflow.R
Rscript R/figure3_state_transitions.R
Rscript R/figure6_fluid_interaction_rcs.R
```

## Data Availability & Privacy

No patient-level clinical data are stored in this repository. MIMIC-IV is available to credentialed investigators via [PhysioNet](https://doi.org/10.13026/kpb9-mt58). Please see `data/README.md` for details.

## License

Released under the [MIT License](LICENSE).
