# Loan Eligibility Prediction

Predicts whether a loan application to Dream Housing Finance should be approved (`Y` / `N`), to help automate eligibility checks.

## Workflow

![Project workflow](flowchart.png)

## Dataset

| Feature | Description |
|---|---|
| Loan_ID | Application identifier (not used for training) |
| Gender, Married, Dependents | Applicant details |
| Education, Self_Employed | Education and employment type |
| ApplicantIncome, CoapplicantIncome | Incomes |
| LoanAmount, Loan_Amount_Term | Amount requested and term in months |
| Credit_History | 1 = good, 0 = not |
| Property_Area | Urban / Semiurban / Rural |
| Loan_Status | Target (train file only) |

The CSV files are not included in this repository. Place `loan_sanction_train.csv` and `loan_sanction_test.csv` in a `data/` folder.

## Project structure

```
loan-eligibility-prediction/
├── data/                  # CSV files (not committed)
├── outputs/               # plots, metrics, predictions (created on run)
├── loan_prediction.py
├── predict.py             # check one applicant
├── requirements.txt
├── .gitignore
└── README.md
```

## How to run

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
python loan_prediction.py
```

To check a single applicant:

```bash
python predict.py
```

## Outputs

`outputs/` contains EDA plots, `model_results.csv`, `model_comparison.png`, `confusion_matrix.png`, `feature_importance.csv` and `test_predictions.csv`.

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn
