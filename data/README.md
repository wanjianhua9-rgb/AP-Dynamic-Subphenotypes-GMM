# Data Access and Directory Layout

To comply with institutional ethics approvals (IRB) and the PhysioNet Credentialed Health Data Use Agreement, **no patient-level clinical data are included in this repository**.

## Required Data Sources
1. **MIMIC-IV (External Validation Cohort, n = 1,111):** Publicly available to credentialed researchers via PhysioNet (https://doi.org/10.13026/kpb9-mt58).
2. **Institutional Local ICU Cohort (Derivation Cohort, n = 3,472):** De-identified cohort data are available from the corresponding author upon reasonable request and institutional data-use agreement.

## Expected Local Setup
Set the environment variable `AP_RAW_DATA_DIR` to the directory containing your extracted cohort files (or place them under `data/raw/`, which is git-ignored), and optionally set `AP_PROJECT_DIR` to the repository root before running the pipeline.
