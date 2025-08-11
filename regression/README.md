# Housing Price Prediction – Decision Tree & Random Forest Regression

## 📌 Project Overview
This project builds and evaluates regression models to predict **housing prices** using features such as area, bedrooms, bathrooms, stories, parking, and other categorical attributes.  
Two machine learning models are implemented:
- **Decision Tree Regressor** (baseline and tuned)
- **Random Forest Regressor** (baseline and tuned)

The target variable (`price`) is **log-transformed** during training to reduce skewness and improve model performance.



---

## 📊 Dataset

- **Source**: `Housing.csv`
- **Target Variable**: `price`
- **Features**:
  - Numerical: `area`, `bedrooms`, `bathrooms`, `stories`, `parking`
  - Categorical: Various binary/nominal features
- **Transformations**:
  - Log transformation of `area` → `area_log`
  - Dropped original `area`
  - Outlier capping using IQR method

---

## 🔄 Data Preprocessing

1. **Handle Missing Values** – Verified none were present.
2. **Outlier Capping** – Used IQR method to cap extreme values.
3. **Feature Scaling** – Standardized numerical features.
4. **Encoding** – One-hot encoded categorical variables.
5. **Train-Test Split** – 80% train, 20% test.

---

## 🧠 Models Used

### 1. Decision Tree Regressor
- Baseline model
- Tuned with **GridSearchCV**
- Parameters tuned: `max_depth`, `min_samples_leaf`, `ccp_alpha`

### 2. Random Forest Regressor
- Baseline model
- Tuned with **RandomizedSearchCV**
- Parameters tuned:  
  - `n_estimators`  
  - `max_depth`  
  - `min_samples_split`  
  - `min_samples_leaf`  
  - `max_features`  
  - `bootstrap`

---

## 📈 Evaluation Metrics

Models were evaluated on:
- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error)
- **R² Score**
- **5-fold Cross Validation** for robustness

---

## 🖼 Visualizations

- **Feature Distributions** (Histograms with KDE)
- **Decision Tree Plot** (max depth 3 for readability)
- **Feature Importance Plots** for both models

---

## 🏆 Results Summary

| Model          | Train R² | Test R² | CV R² Mean |
|----------------|----------|---------|------------|
| Tuned DT       | ~0.62    | ~0.58   | ~0.47      |
| Tuned RF       | ~0.82    | ~0.61   | ~0.62      |

Random Forest performed better in terms of accuracy and stability.
