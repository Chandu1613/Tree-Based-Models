# Loan Default Prediction – Decision Trees & Random Forest

This project builds and evaluates predictive models to classify loan applications as **Default** or **Not Default**, based on borrower demographics, credit history, and loan details.

## 📌 Overview
The pipeline includes:
- **Data Cleaning & Preprocessing**  
  - Handled missing values, duplicates, skewness, and outliers  
  - Encoded categorical variables, scaled numeric features  
  - Addressed class imbalance with **SMOTE**  
- **Exploratory Data Analysis (EDA)**  
  - Distribution plots, correlation heatmaps, outlier detection
- **Model Training & Evaluation**  
  - **Baseline Decision Tree** (observed overfitting)  
  - **Tuned Decision Tree** using GridSearchCV for max depth, min samples per leaf, and pruning  
  - **Random Forest Classifier** for improved generalization  
- **Model Comparison & Cross-Validation**  
  - Accuracy, ROC AUC, confusion matrices, learning curves  
  - Feature importance ranking & interpretation

## 🚀 Key Results
| Model             | Train Accuracy | Test Accuracy | Test ROC AUC |
|-------------------|---------------:|--------------:|-------------:|
| Baseline DT       | 1.000          | 0.890         | High Overfit |
| Tuned DT          | 1.000          | 0.890         | High Overfit |
| Random Forest     | 1.000          | ~0.92–0.93    | Best Overall |

✅ **Random Forest** delivered the best test performance and stability across folds, making it the chosen production model.

## 📊 Feature Insights
Top predictors included:
- **previous_loan_defaults_on_file**
- **credit_score**
- **loan_percent_income**
- **person_income**
- **loan_int_rate**
- **person_emp_exp**

These variables have strong predictive power for loan default risk.

## 📂 Outputs
- **Cleaned dataset** → `../data/cleaned_loan_data.csv`
- **Final model** → `../models/random_forest.pkl` (saved with `joblib`)
- **Visualizations** → Decision tree diagrams