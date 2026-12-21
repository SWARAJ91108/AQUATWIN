# AquaTwin Database Info

| Table | Simple Explanation | Example |
|---|---|---|
| **1. users** | Stores information about registered users. | Name, email, phone number, password, role. |
| **2. facilities** | Stores information about wastewater treatment facilities or organisations. | Plant name, location, facility type. |
| **3. samples** | Stores basic details of each water sample collected. | Sample ID, sample name, collection date, location. |
| **4. sample_measurements** | Stores the actual water-quality readings of a sample. | pH, BOD, COD, TDS, turbidity, temperature. |
| **5. treatment_scenarios** | Stores different wastewater treatment methods available in AquaTwin. | Primary, secondary, tertiary and advanced treatment. |
| **6. scenario_results** | Stores the results after analysing or comparing a treatment scenario. | Predicted treated BOD, COD, cost, energy consumption. |
| **7. reuse_assessments** | Stores whether treated water meets the requirements for a particular reuse purpose. | Irrigation, gardening, industrial reuse. |
| **8. reports** | Stores generated reports for users. | PDF report, analysis summary, report date. |

---

## ML Model Results Log

### Run 1 — Baseline (Random Forest, 6 raw + 3 categorical features, 4,000 rows)

| Target / Model | MAE | RMSE | R² / Score | Notes |
|---|---|---|---|---|
| **Treated_BOD_mg_L** | 18.29 | 47.34 | 0.9220 | Random Forest (n_estimators=200) |
| **Treated_COD_mg_L** | 62.51 | 149.17 | 0.8923 | Random Forest (n_estimators=200) |
| **Treated_TSS_mg_L** | 11.53 | 30.60 | 0.8051 | Random Forest (n_estimators=200) |
| **K-Means Clustering** | — | — | Silhouette: 0.4996 | 4 groups |
| **Isolation Forest** | — | — | 200 / 4,000 flagged | 5.0% flagged for review |

### Run 2 — Expanded Features & Algorithm Comparison (17 numeric + 4 categorical features, 4,000 rows)

| Target | Algorithm | MAE | RMSE | R² | Best |
|---|---|---|---|---|---|
| **Treated_BOD_mg_L** | Random Forest | 17.41 | 45.22 | 0.9288 | |
| **Treated_BOD_mg_L** | Extra Trees | 17.80 | 45.49 | 0.9279 | |
| **Treated_BOD_mg_L** | Gradient Boosting | 17.77 | 43.25 | 0.9349 | ✅ Best |
| **Treated_COD_mg_L** | Random Forest | 59.83 | 139.35 | 0.9060 | |
| **Treated_COD_mg_L** | Extra Trees | 61.78 | 152.00 | 0.8882 | |
| **Treated_COD_mg_L** | Gradient Boosting | 60.94 | 133.71 | 0.9135 | ✅ Best |
| **Treated_TSS_mg_L** | Random Forest | 11.21 | 29.79 | 0.8153 | ✅ Best |
| **Treated_TSS_mg_L** | Extra Trees | 11.60 | 31.29 | 0.7962 | |
| **Treated_TSS_mg_L** | Gradient Boosting | 12.57 | 33.90 | 0.7608 | |

| Other Model | Metric | Value |
|---|---|---|
| **K-Means Clustering (4 groups)** | Silhouette Score | 0.3455 |
| **Isolation Forest** | Flagged for review | 200 / 4,000 (5.0%) |

### Run 1 → Run 2 Improvement (Best Model)

| Target | RMSE Change | R² Change | Winner |
|---|---|---|---|
| **Treated_BOD_mg_L** | 47.34 → 43.25 (−4.09) | 0.9220 → 0.9349 | Gradient Boosting |
| **Treated_COD_mg_L** | 149.17 → 133.71 (−15.46) | 0.8923 → 0.9135 | Gradient Boosting |
| **Treated_TSS_mg_L** | 30.60 → 29.79 (−0.81) | 0.8051 → 0.8153 | Random Forest |


