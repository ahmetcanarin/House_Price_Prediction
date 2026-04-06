# 🏡 House Price Prediction | End-to-End Machine Learning Project

A comprehensive machine learning project that predicts house prices using advanced feature engineering, robust preprocessing techniques, and state-of-the-art regression models.

---

## 🧩 Business Problem

Accurately estimating house prices is a critical problem in real estate, impacting:

- Buyers → fair pricing decisions  
- Sellers → optimal listing strategies  
- Investors → risk and return optimization  

The objective of this project is to:

> Predict house prices based on structural, locational, and quality-related features.

---

## 🎯 Project Objectives

- Perform **end-to-end exploratory data analysis (EDA)**  
- Apply **advanced feature engineering techniques**  
- Handle **missing values using domain knowledge**  
- Build and compare multiple regression models  
- Optimize the best-performing model  
- Generate predictions for unseen data (Kaggle-ready)  

---

## 📊 Dataset Overview

- Dataset: Ames Housing Dataset (Kaggle Competition)  
- Observations: ~1460 training samples  
- Features: 79 explanatory variables  

Includes:

- Structural attributes (e.g., square footage, number of rooms)  
- Quality metrics (e.g., material and finish quality)  
- Location-based variables  
- Temporal variables  

> The test dataset does not include target values and is used for prediction.

---

## 🔍 Exploratory Data Analysis (EDA)

The analysis includes:

- Data structure inspection  
- Categorical vs numerical feature separation  
- Distribution analysis  
- Target-variable relationships  
- Outlier detection (IQR-based)  
- Missing value analysis  

Key insight:

> Missing values in this dataset are **not random** —  
> they often indicate the **absence of a feature** (e.g., no garage, no basement).

---

## 🛠️ Feature Engineering

### 🔧 Missing Value Strategy

Different strategies were applied based on domain knowledge:

- `"None"` → for non-existing categorical features  
- `0` → for numerical absence (e.g., no garage area)  
- Median by group → `LotFrontage` (neighborhood-based)  
- Mode → fallback strategy  

---

### ⚠️ Outlier Handling

- Outliers were capped using **IQR-based thresholds**  
- Prevents loss of data while reducing extreme skew  

---

### 🧠 Rare Encoding

- Low-frequency categories grouped into `"Rare"`  
- Reduces noise and improves model generalization  

---

### ✨ Feature Creation (Key Highlights)

New variables were created to capture real-world meaning:

- `NEW_HouseAge` → property age  
- `NEW_YearsSinceRemod` → renovation recency  
- `NEW_TotalSqFeet` → total usable area  
- `NEW_TotalBath` → weighted bathroom count  
- `NEW_TotalPorchSqFeet` → outdoor living space  
- Binary features:
  - Garage  
  - Basement  
  - Pool  
  - Fireplace  

> These features significantly improve model performance by injecting **domain knowledge**.

---

## 🔄 Encoding Strategy

A hybrid encoding approach was used:

### 🔹 Label Encoding
- Binary categorical variables  

### 🔹 Ordinal Encoding
- Quality-related variables mapped based on hierarchy  
  (e.g., Ex > Gd > TA > Fa > Po)

### 🔹 One-Hot Encoding
- Remaining nominal categorical variables  

---

## 🤖 Modeling

### 📌 Models Evaluated

- Linear Regression  
- Decision Tree  
- Random Forest  
- Gradient Boosting  
- XGBoost  
- LightGBM  
- CatBoost  

---

### 📊 Model Performance (RMSE)

| Model       | RMSE |
|------------|------|
| Linear Regression | ~56K |
| Decision Tree     | ~39K |
| Random Forest     | ~28K |
| Gradient Boosting | ~25K |
| XGBoost           | ~28K |
| LightGBM          | ~27K |
| **CatBoost**      | **~24K** |

---

### 🏆 Final Model

**CatBoost Regressor** was selected because:

- Handles categorical-like patterns effectively  
- Robust to overfitting  
- Strong performance without heavy preprocessing  

---

## ⚙️ Hyperparameter Optimization

GridSearchCV was applied on:

- iterations  
- learning_rate  
- depth  
- l2_leaf_reg  

This step ensures:

- Better generalization  
- Improved predictive accuracy  

---

## 📈 Model Interpretation

Feature importance analysis was performed to understand:

- Which variables drive predictions  
- Model decision behavior  

Key drivers typically include:

- Overall quality  
- Living area  
- Location (Neighborhood)  
- Garage capacity  

---

## 🚀 Prediction & Submission

- Final model trained on full dataset  
- Predictions generated for test set  
- Submission file created in Kaggle format:

```text
Id, SalePrice
