# Housing Price Prediction using Linear Regression

A machine learning project that predicts housing prices in Washington State (USA) using **Linear Regression**. The model is trained on a real-world housing dataset containing 4,600 records with 18 features including property characteristics, location, and condition details.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Results](#results)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Future Improvements](#future-improvements)

---

## Overview

This project demonstrates an end-to-end machine learning pipeline for predicting house prices. It covers:

- **Data Loading & Exploration** — Understanding the structure and quality of the dataset.
- **Data Preprocessing** — Handling missing values using imputation strategies.
- **Feature Engineering** — Encoding categorical variables via one-hot encoding.
- **Feature Scaling** — Standardizing features for optimal model performance.
- **Model Training** — Fitting a Linear Regression model on the training data.
- **Model Evaluation** — Measuring performance using MAE, MSE, and R² Score.

---

## Dataset

| Property | Detail |
|---|---|
| **File** | `modified_housing_dataset.csv` |
| **Records** | 4,600 |
| **Features** | 18 |
| **Target Variable** | `price` |
| **Region** | Washington State, USA |

Features

| Feature | Type | Description |
|---|---|---|
| `date` | object | Date of the house sale |
| `price` | float64 | Sale price of the house **(Target)** |
| `bedrooms` | float64 | Number of bedrooms |
| `bathrooms` | float64 | Number of bathrooms |
| `sqft_living` | float64 | Square footage of living space |
| `floors` | float64 | Number of floors |
| `waterfront` | int64 | Whether the property has a waterfront view (0/1) |
| `condition` | int64 | Overall condition of the house (1–5) |
| `yr_renovated` | int64 | Year the house was last renovated |
| `city` | object | City name |
| `statezip` | object | State and zip code |
| `country` | object | Country |

### Missing Values

The dataset contains a small number of missing values across several columns:

| Column | Missing Count |
|---|---|
| `bedrooms` | 2 |
| `bathrooms` | 4 |
| `sqft_living` | 8 |
| `sqft_lot` | 1 |
| `city` | 6 |
| `statezip` | 5 |
| `country` | 2 |

---

## Project Workflow

### 1. Data Loading & Exploration

```python
import pandas as pd
import numpy as np

d = pd.read_csv("modified_housing_dataset.csv")
```

- Inspected dataset shape, data types, and null counts using `d.info()`, `d.isnull().sum()`, and `d.head()`.

### 2. Feature Selection

Selected the following features for model training:

```python
x = d[['bedrooms', 'bathrooms', 'sqft_living', 'floors',
        'waterfront', 'condition',
        'yr_built', 'city', 'statezip', 'country']]
y = d['price']
```

### 3. Handling Missing Values

- **Numerical columns** (`bedrooms`, `bathrooms`, `sqft_living`) — Imputed with **mean** strategy.
- **Categorical columns** (`city`, `statezip`, `country`) — Imputed with **most frequent** strategy.

```python
from sklearn.impute import SimpleImputer

s = SimpleImputer(strategy='mean')
f = SimpleImputer(strategy='most_frequent')
```

### 4. Encoding Categorical Variables

Applied **one-hot encoding** using `pd.get_dummies()` with `drop_first=True` to avoid multicollinearity, expanding the feature set to **126 columns**.

```python
x = pd.get_dummies(x, columns=['city', 'statezip', 'country'], drop_first=True)
```

### 5. Train-Test Split

Split the data into **80% training** and **20% testing** sets.

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)
```

### 6. Feature Scaling

Standardized features using `StandardScaler` for improved model convergence.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

### 7. Model Training & Prediction

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
```

---

## Results

| Metric | Value |
|---|---|
| **Mean Absolute Error (MAE)** | $119,526.73 |
| **Mean Squared Error (MSE)** | 43,083,932,316.16 |
| **R² Score** | **0.7088** (70.88%) |

> The model explains approximately **70.88%** of the variance in housing prices, which is a reasonable baseline for a linear model on this dataset.

---

##Tech Stack

| Library | Purpose |
|---|---|
| **Python 3.10** | Programming language |
| **Pandas** | Data loading and manipulation |
| **NumPy** | Numerical operations |
| **Scikit-learn** | ML model, preprocessing, and evaluation |
| **Jupyter Notebook** | Interactive development environment |

---

## 📁 Project Structure

```
ML program/
├── Linear regression.ipynb       # Main Jupyter Notebook with the ML pipeline
├── modified_housing_dataset.csv  # Housing dataset (4,600 records)
└── README.md                     # Project documentation (this file)
```

