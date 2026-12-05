# Loan Approval Prediction

A machine learning classification project that predicts historical loan approval status using applicant details, credit scores, loan information and financial assets. The project compares 11 classification algorithms and saves a tuned Random Forest pipeline for future predictions.

## Project Overview

- **Problem:** Binary classification (Approved or Rejected)
- **Dataset:** 4,269 loan applications
- **Training / testing split:** 80:20 (3,415 / 854 records)
- **Validation:** 5-fold stratified cross-validation
- **Selected model:** Random Forest Classifier
- **Primary selection metric:** ROC-AUC

## Dataset

The dataset is stored in `data/loan_approval_dataset.csv`.

| Column | Description |
|---|---|
| `loan_id` | Unique application identifier |
| `no_of_dependents` | Number of dependents |
| `education` | Education status |
| `self_employed` | Self-employment status |
| `income_annum` | Annual income |
| `loan_amount` | Requested loan amount |
| `loan_term` | Loan duration |
| `cibil_score` | Credit score |
| `residential_assets_value` | Residential asset value |
| `commercial_assets_value` | Commercial asset value |
| `luxury_assets_value` | Luxury asset value |
| `bank_asset_value` | Bank asset value |
| `loan_status` | Target: Approved or Rejected |

## Machine Learning Workflow

1. Data loading, understanding and quality assessment.
2. Stratified train-test split and exploratory data analysis on training data.
3. Statistical analysis, correlation analysis and feature selection.
4. Feature engineering and preprocessing using a scikit-learn pipeline.
5. Model comparison using five-fold cross-validation.
6. Model stability and generalization gap analysis.
7. Random Forest hyperparameter tuning using RandomizedSearchCV.
8. Saving the trained preprocessing and classification pipeline using Joblib.

## Feature Engineering and Preprocessing

- Removed `loan_id` and `income_annum` from model inputs; annual income was removed to reduce multicollinearity.
- Treated negative asset values as invalid, assuming the fields represent gross asset values, and applied median imputation.
- Created three financial ratios: loan-to-asset ratio, bank asset ratio and property asset ratio.
- Used luxury and bank asset values to calculate ratios before dropping them as standalone predictors.
- Applied StandardScaler to numerical features and OneHotEncoder to categorical features.
- Encoded Approved as `1` and Rejected as `0`.
- Reduced maximum numerical VIF from 17.580 to 4.771.

The pipeline accepts 10 raw input features and produces 11 transformed model features.

## Model Performance

The following results are mean five-fold cross-validation scores on the training dataset, before hyperparameter tuning. They are not independent test-set results.

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.9854 | 0.9865 | 0.9901 | 0.9883 | 0.9984 |
| Gradient Boosting | 0.9842 | 0.9855 | 0.9892 | 0.9873 | 0.9978 |
| LightGBM | 0.9836 | 0.9860 | 0.9878 | 0.9868 | 0.9984 |
| CatBoost | 0.9833 | 0.9855 | 0.9878 | 0.9866 | 0.9984 |
| XGBoost | 0.9816 | 0.9841 | 0.9864 | 0.9852 | 0.9981 |
| AdaBoost | 0.9775 | 0.9799 | 0.9840 | 0.9819 | 0.9977 |
| Decision Tree | 0.9742 | 0.9789 | 0.9798 | 0.9793 | 0.9724 |
| SVM | 0.9385 | 0.9549 | 0.9459 | 0.9504 | 0.9852 |
| Naive Bayes | 0.9250 | 0.9431 | 0.9360 | 0.9395 | 0.9670 |
| Logistic Regression | 0.9095 | 0.9255 | 0.9294 | 0.9275 | 0.9646 |
| KNN | 0.8878 | 0.9087 | 0.9115 | 0.9100 | 0.9527 |

Random Forest was selected because it achieved the highest mean validation accuracy and F1-score, joint-highest rounded ROC-AUC, and a small training-validation accuracy gap of 1.46 percentage points.

### Hyperparameter Tuning

| Configuration | Cross-validation ROC-AUC |
|---|---:|
| Before tuning | 0.998400 |
| After tuning | 0.998721 |

The improvement is marginal and does not establish statistically reliable superiority.

## Project Structure

```text
01_Loan_Approval_Prediction/
├── data/
│   └── loan_approval_dataset.csv
├── notebooks/
│   └── loan_approval_prediction.ipynb
├── models/
│   └── loan_approval_model.pkl
├── .gitignore
└── README.md
```

The structure includes `preprocessing.py` for portable custom preprocessing functions, if maintained separately from the notebook.

## Technologies Used

Python, NumPy, Pandas, Matplotlib, Seaborn, SciPy, Statsmodels, Scikit-learn, XGBoost, LightGBM, CatBoost, Joblib and Jupyter Notebook.

## Getting Started

From the project directory, install the dependencies and launch Jupyter:

```bash
pip install -r requirements.txt
jupyter notebook
```

Open `notebooks/loan_approval_prediction.ipynb` and execute the cells in order. Ensure the dataset is available in the `data` directory. To load the saved pipeline in a fresh session, its custom preprocessing functions must be importable from the same module used when saving it. Only load trusted serialized models.

## Limitations and Future Work

- Independent test-set evaluation, detailed error analysis and model explainability were skipped and remain future work.
- The very high validation scores require further checks for leakage, duplicate applicants and dataset-specific approval rules.
- Feature selection used the training set before cross-validation, which may make validation estimates optimistic.
- Dataset representativeness and real-world generalization have not been established.
- The model predicts historical approval labels, not repayment ability or default risk. It is an educational portfolio project, not a production lending system.

## Conclusion

This project demonstrates a complete training workflow from data analysis and preprocessing to model comparison, hyperparameter tuning and serialization. The tuned Random Forest achieved a cross-validation ROC-AUC of 0.998721. Independent testing is still required before making claims about final predictive performance.
