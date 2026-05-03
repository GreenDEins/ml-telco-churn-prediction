# Predicting Customer Churn for a Telecom Operator

A supervised-learning project that predicts customer churn from the IBM
Telco Customer Churn dataset (7,043 customers × 21 features).

> **Course:** Data Engineering / Machine Learning (UE Germany)  
> **Submission:** Supervised-Learning Assignment, Submission 1  
> **Task:** Binary Classification  
> **Target variable:** `Churn` (Yes / No)

---

## Dataset

* **Name:** Telco Customer Churn (IBM sample)
* **Source:** <https://www.kaggle.com/datasets/blastchar/telco-customer-churn>
* **Size:** 7,043 rows × 21 columns (~955 KB)
* **Columns:** `customerID, gender, SeniorCitizen, Partner, Dependents,
  tenure, PhoneService, MultipleLines, InternetService, OnlineSecurity,
  OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies,
  Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges,
  Churn`
* **Class balance:** ~26.5% Churn = Yes (real Kaggle data)

The dataset CSV is included in the `data/` folder for reproducibility.
You can also download it directly from Kaggle:
<https://www.kaggle.com/datasets/blastchar/telco-customer-churn>

---

## Repository layout

```
.
├── proposal.docx                  # Submitted proposal
├── proposal.pdf                   # PDF version
├── README.md
├── requirements.txt
├── .gitignore
│
├── src/                           # SHARED utility module — extend here
│   ├── __init__.py
│   └── churn_utils.py             # Loading, preprocessing, model zoo, evaluator
│
├── data/                          # Dataset CSV included for reproducibility
│   ├── WA_Fn-UseC_-Telco-Customer-Churn.csv
│   ├── README.md
│   └── _generate_demo_data.py
│
├── notebooks/                     # SUBMISSION 1 — seven executed notebooks
│   ├── RQ1_model_comparison.ipynb
│   ├── RQ2_feature_importance.ipynb
│   ├── RQ3_contract_effect.ipynb
│   ├── RQ4_tenure_charges_effect.ipynb
│   ├── RQ5_hyperparameter_tuning.ipynb
│   ├── RQ6_cross_validation.ipynb
│   └── RQ7_class_imbalance.ipynb
│
├── results/                       # Auto-generated outputs (committed)
│   ├── figures/                   # 7 PDFs
│   └── tables/                    # 8 CSVs (RQ7 produces 2)
│
├── scripts/                       # Build/execution helpers
│   ├── build_notebooks.py
│   ├── execute_notebooks.py
│   └── build_proposal.py
│
└── proposal.docx, proposal.pdf    # Submitted proposal
```

---

## Research questions (Submission 1)

| # | Question                                                                                            | Notebook                                  |
|---|------------------------------------------------------------------------------------------------------|--------------------------------------------|
| 1 | Which of five classifiers best predicts churn (F1 / ROC-AUC)?                                       | `RQ1_model_comparison.ipynb`              |
| 2 | Which features are the strongest churn drivers (impurity vs permutation importance)?                | `RQ2_feature_importance.ipynb`            |
| 3 | How does contract type affect empirical churn rate and predicted probability?                       | `RQ3_contract_effect.ipynb`               |
| 4 | Are the effects of `tenure` and `MonthlyCharges` on churn linear or non-linear (PDP)?               | `RQ4_tenure_charges_effect.ipynb`         |
| 5 | How much do GridSearchCV tuning + threshold tuning improve F1?                                      | `RQ5_hyperparameter_tuning.ipynb`         |
| 6 | Is the model robust under stratified 5-fold CV, and what does the learning curve look like?         | `RQ6_cross_validation.ipynb`              |
| 7 | Where does the model err (confusion matrix, ROC, PR), and what is the business cost (FN = 5 × FP)?  | `RQ7_class_imbalance.ipynb`               |

Each notebook saves at least one figure (PDF) to `results/figures/` and one
summary table (CSV) to `results/tables/`.

---

## How to run

### Option A — on Kaggle (this is what the assignment expects)

1. Push this repository to a public GitHub repo.
2. On Kaggle, create a new notebook for each `.ipynb` file (or upload them
   in one project).
3. Click **+ Add Data** → search **"Telco Customer Churn"** by `blastchar`
   → **Add**.
4. **Important — also add the `src/` package as a Kaggle dataset** so the
   notebooks can import `churn_utils`:
   * Easiest: push `src/` to a tiny separate Kaggle dataset called
     `telco-churn-src` and add it as input alongside the data.
   * Alternative: paste the contents of `churn_utils.py` directly into
     each notebook's first cell.
5. Click **Run All** in each notebook. Outputs appear inline; figure PDFs
   and table CSVs go to `/kaggle/working/figures/` and
   `/kaggle/working/tables/`.
6. Commit each executed notebook from Kaggle back to this repository.

### Option B — locally

```bash
git clone <this-repo-url>
cd ml-telco-churn-prediction

# Create virtual env (recommended)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Download the CSV from Kaggle and place it in data/ —
# OR, for a quick local preview, generate a synthetic CSV:
python data/_generate_demo_data.py

# Run the notebooks
jupyter lab notebooks/
```

---

## Methodology summary

1. **Loading** — `src.load_telco_data()` auto-detects Kaggle vs local path.
2. **Preprocessing** — `src.preprocess_telco()` drops `customerID`, fixes
   `TotalCharges` (object → numeric, drops 11 rows with empty strings),
   binary-encodes `Churn`, one-hot encodes 16 categorical columns. The
   cleaned original DataFrame is preserved on `meta.df_clean` so
   notebooks can recover any column for the test rows by index.
3. **Train/test** — stratified 80/20 split (`random_state=42`).
4. **Models** — Logistic Regression, KNN, Decision Tree, Random Forest,
   Gradient Boosting (defined once in `src.get_model_zoo()`).
5. **Evaluation** — Accuracy, Precision, Recall, F1, ROC-AUC; plus PR-AUC
   and a business-cost number (FN = 5 × FP) in RQ7.
6. **Partial Dependence (RQ4)** — Computed using `decision_function` output,
   which represents log-odds rather than probabilities. Negative values indicate
   lower churn likelihood, positive values indicate higher churn likelihood.
7. **Reproducibility** — single global `RANDOM_STATE = 42`.

---

## Submission flow

1. Push to a **public** GitHub repo.
2. All notebooks have been executed on the **real Telco Customer Churn dataset** 
   (7,043 rows × 21 columns) from Kaggle and are committed with full visible outputs.
3. Submit on Microsoft Teams:
   * `proposal.docx` (or `proposal.pdf`)
   * Public GitHub repository link
   * Dataset link: <https://www.kaggle.com/datasets/blastchar/telco-customer-churn>
