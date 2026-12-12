# Customer Churn Prediction

**Live Demo:** https://muskan-churn-predictor.streamlit.app

A machine learning project that predicts whether a telecom customer is likely to leave (churn), so a company can reach out to at-risk customers before they go.

## Problem Statement
Getting a new customer costs more than keeping an existing one. This project uses customer data (tenure, contract type, monthly charges, services used, etc.) to classify each customer as **Churned** or **Stayed**.

## Dataset
IBM Telco Customer Churn dataset (7,043 customers, 30 features after cleaning).
Source: [Kaggle - Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Tech Stack
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn

## Project Workflow
1. Loaded the dataset and removed duplicates
2. Cleaned data (converted Total Charges to numeric, handled missing values)
3. Explored churn patterns with graphs (EDA)
4. Dropped ID, location and leakage columns (Churn Value, Churn Score, CLTV, Churn Reason)
5. Encoded categorical features with one-hot encoding
6. Split data 80% train / 20% test (stratified)
7. Trained Logistic Regression and Random Forest (with class balancing)
8. Evaluated with accuracy, precision, recall, F1-score and confusion matrix
9. Analysed feature importance and saved the best model

## Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Logistic Regression | 0.743 | 0.510 | 0.781 | 0.617 |
| Random Forest | 0.796 | 0.646 | 0.508 | 0.569 |

**Best model:** Logistic Regression (chosen by F1 score). It catches about 78% of customers who actually churn, while Random Forest catches only about 51% despite its higher accuracy.

> Only about 26.5% of customers churn, so accuracy alone is misleading. Recall (how many churners the model catches) is the key metric here.

## Key Insights
- About **26.5%** of customers churn, so the data is imbalanced and accuracy alone is misleading.
- The most important features were **Total Charges, Tenure Months and Monthly Charges**, followed by having a **two-year contract**.
- Customers with short tenure and no long-term contract are the most at risk, so offering them yearly-plan discounts could reduce churn.

## Graphs
![Churn Distribution](eda_churn_distribution.png)
![Churn by Contract](eda_churn_by_contract.png)
![Churn by Gender](eda_churn_by_gender.png)
![Confusion Matrices](confusion_matrices.png)
![Feature Importance](feature_importance.png)

## How to Run
```bash
pip install -r requirements.txt
python churn_prediction.py
```

## Future Improvements
- Flask or Streamlit web app for real-time churn prediction
- Cross-validation and hyperparameter tuning (GridSearchCV)
- Threshold tuning to improve recall

## Author
Muskan Kumari | [LinkedIn](https://linkedin.com/in/muskan-singh-56142b3b5) | [GitHub](https://github.com/muskan-singh17)
