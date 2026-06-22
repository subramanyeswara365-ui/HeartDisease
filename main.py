"""
Myocardial Infarction Complication Prediction

Trains SVM, Logistic Regression, Random Forest, and XGBoost on the full
dataset (1,700 patients) and reports classification metrics via stratified
cross-validation.

Dataset: UCI Myocardial Infarction Complications (id=579)
DOI: 10.25392/leicester.data.12045261.v3
"""

from train import run_full_evaluation


def main() -> None:
    run_full_evaluation()


if __name__ == "__main__":
    main()
