# House Price Prediction: End-to-End ML Pipeline with Feature Engineering, Model Experimentation & Stacked Learning

Predicting house prices sounds simple until you realize that missing values, feature interactions, skewed targets, multicollinearity, data leakage, and encoding mistakes can quietly destroy an entire pipeline.

This project goes beyond fitting a model on a dataset. It documents the full machine learning workflow: exploration, preprocessing, experimentation, debugging, model comparison, feature studies, and ensemble learning.

Built on Kaggle's **House Prices: Advanced Regression Techniques** dataset.

Final stacked model achieved:

🏆 Kaggle RMSLE: **0.14362**  
📈 Validation R²: **0.913**  
📉 RMSE: **21,789**  
📉 MAE: **14,586**

---

## Project Goal

Predict:

```text
SalePrice
```

using residential property features such as:

- Overall quality
- Living area
- Garage information
- Basement details
- Construction year
- Neighborhood information
- Lot characteristics
- Structural attributes

---

# Project Structure

```text
1_EDA.ipynb
2_Preprocessing_and_Modelling.ipynb
3_Feature_Ablation.ipynb
4_Stacking.ipynb
5_Prediction.ipynb

data/
requirements.txt
README.md
```

The project was intentionally split into multiple notebooks to separate:

- Exploration
- Pipeline development
- Experimental studies
- Ensemble methods
- Final prediction generation

This structure mirrors a real ML workflow rather than a single oversized notebook.

---

# Exploratory Data Analysis

The project began with detailed EDA to understand the dataset before any modeling.

Performed:

✔ Distribution analysis  
✔ Correlation studies  
✔ Missing value exploration  
✔ Outlier investigation  
✔ Feature relationship analysis  

Key observations:

- SalePrice exhibited strong right skew
- Several variables had high predictive correlation
- Strong multicollinearity existed between feature groups
- Some apparent outliers were legitimate high-value properties and were retained

---

# Preprocessing Pipeline

A leakage-free preprocessing pipeline was developed.

Implemented:

### Missing Value Handling

Different strategies were used depending on feature meaning:

- Median imputation
- Mode imputation
- Zero filling
- "None" category handling

Training statistics only were used to prevent leakage.

---

### Ordinal Feature Mapping

Quality-related features:

```text
Ex
Gd
TA
Fa
Po
```

were converted into ordered numerical scales.

Examples:

- Kitchen Quality
- Basement Quality
- Exterior Condition
- Garage Quality

---

### One Hot Encoding

Categorical variables were encoded while preventing train-validation leakage.

During development, a subtle bug was discovered:

Separate calls to:

```python
pd.get_dummies(..., drop_first=True)
```

created inconsistent feature spaces across datasets.

This initially caused model performance to collapse:

```text
RMSE ≈ 760k
R² << 0
```

The issue was traced to different dropped categories and later corrected.

---

### Feature Scaling

Only numerical and ordinal variables were scaled.

Binary one-hot encoded variables were intentionally left unchanged.

---

# Models Implemented

Multiple regression approaches were trained and evaluated:

### Linear Regression

Baseline model.

---

### Log-Transformed Linear Regression

Applied:

```text
log(1 + SalePrice)
```

to reduce target skewness.

This became the strongest individual model.

---

### Decision Tree Regressor

Explored nonlinear decision boundaries.

---

### Random Forest Regressor

Implemented ensemble tree learning.

---

### XGBoost Regressor

Tested gradient boosted decision trees.

---

# Experimental Studies

Beyond standard modeling, several experiments were conducted.

---

## Correlation-Based Feature Removal

Investigated highly correlated features:

```text
YearBuilt ↔ GarageYrBlt
GarageCars ↔ GarageArea
GrLivArea ↔ TotRmsAbvGrd
```

Hypothesis:

Removing redundant information may improve generalization.

Result:

Minor improvement observed.

Conclusion:

Correlation alone is not sufficient justification for feature removal.

---

## Decision Tree + Local Linear Models

A custom hybrid architecture was explored.

Pipeline:

```text
Decision Tree
        ↓
Data segmentation
        ↓
Local Ridge regressors
```

Idea:

Different house categories may exhibit different local relationships.

Result:

Underperformed the global linear model.

Conclusion:

The dataset favored a shared global relationship.

---

## Feature Ablation Study

Low-correlation variables were removed and tested separately.

Goal:

Evaluate whether weakly correlated variables contribute meaningful signal.

---

# Stacked Learning

Final model combined predictions from multiple regressors.

Models used:

- Log Linear Regression
- Random Forest
- Ridge meta-model

This stacked architecture improved leaderboard performance:

```text
0.14956
↓
0.14362
```

Leaderboard rank improved by more than **500 positions**.

---

# Results

| Model | Performance |
|---|---:|
| Linear Regression | RMSE: 26,914 |
| Linear Regression (logY) | RMSE: 21,904 |
| Random Forest | RMSE: 25,884 |
| XGBoost | RMSE: 29,667 |
| Decision Tree | RMSE: 38,043 |
| Stacked Model | Kaggle RMSLE: 0.14362 |

Best validation metrics:

```text
R²    : 0.913
RMSE : 21,789
MAE  : 14,586
```

---

# Major Takeaways

This project reinforced several practical machine learning lessons:

- Simpler models can outperform more complex architectures
- Data leakage can silently invalidate results
- Encoding mistakes can completely break a pipeline
- Correlation does not imply feature redundancy
- Validation metrics and leaderboard metrics may differ
- Stacking can improve generalization

---

# Tech Stack

Python

Libraries:

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- xgboost

---

# Future Work

Potential improvements:

- CatBoost / LightGBM
- K-fold cross validation
- Automated hyperparameter tuning
- Advanced feature synthesis
- Larger ensemble architectures

---

Built as an end-to-end machine learning experimentation project.
