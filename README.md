# House Price Prediction using Feature Engineering, Regression Models and Stacked Learning

Machine learning project for predicting residential house prices using the Kaggle House Prices dataset.

The project implements a complete end-to-end workflow including exploratory analysis, leakage-free preprocessing, feature engineering, model comparison, feature studies, hybrid architectures, and stacked learning.

Final Results:

Validation:

- RMSE: **21,701**
- MAE: **14,346**
- R²: **0.9137**

Kaggle:

- RMSLE: **0.14362**
- Leaderboard Rank: **2885**

---

## Objective

Predict:

```text
SalePrice
```

using residential property features including:

- Property quality
- Living area
- Garage information
- Basement characteristics
- Construction year
- Lot information
- Neighborhood information

---

## Project Structure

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

Notebook separation:

- EDA
- Preprocessing and model development
- Feature ablation experiments
- Stacked learning
- Final prediction generation

---

# Exploratory Data Analysis

Performed:

- Distribution analysis
- Correlation analysis
- Missing-value analysis
- Outlier investigation
- Feature relationship analysis

Observations:

- SalePrice exhibited strong right skew
- Several features showed strong correlation with SalePrice
- High multicollinearity existed among feature groups
- Identified outliers were investigated manually and retained if justified by other feature relationships

Examples:

```text
GarageCars ↔ GarageArea
YearBuilt ↔ GarageYrBlt
GrLivArea ↔ TotRmsAbvGrd
```

---

# Preprocessing Pipeline

Implemented a leakage-free preprocessing workflow.

### Missing Value Handling

Different imputation strategies were used depending on feature semantics:

Median:

```text
LotFrontage
```

Mode:

```text
MSZoning
KitchenQual
SaleType
...
```

Zero-fill:

```text
GarageArea
BsmtFinSF1
TotalBsmtSF
...
```

Category insertion:

```text
None
```

Training statistics only were used during preprocessing.

---

### Ordinal Mapping

Quality-related features were converted into ordered numerical scales.

Examples:

```text
Ex > Gd > TA > Fa > Po
```

Applied to:

- KitchenQual
- FireplaceQu
- GarageQual
- Basement quality features
- Exterior quality features

---

### One-Hot Encoding

Categorical variables were encoded using:

```python
pd.get_dummies()
```

Examples of encoded categorical features:

- Neighborhood
- HouseStyle
- Exterior1st
- Exterior2nd
- GarageType
- GarageFinish
- SaleType
- MSZoning
- MasVnrType

A feature-space inconsistency issue was identified during development:

Separate calls using:

```python
drop_first=True
```

generated mismatched encoded columns across train and validation datasets.

Observed impact:

```text
RMSE ≈ 760k
R² << 0
```

Resolution:

- Removed inconsistent encoding behavior
- Rebuilt encoding pipeline using aligned feature spaces

---

### Feature Scaling

Applied:

```text
StandardScaler
```

Scaled:

- Numerical features
- Ordinally mapped features

Excluded:

- One-hot encoded binary variables

---

# Models Implemented

Evaluated models:

1. Linear Regression
2. Log-Transformed Linear Regression
3. Decision Tree Regressor
4. Random Forest Regressor
5. XGBoost Regressor

Validation results:

| Model                    |   RMSE |    MAE |    R² |
| ------------------------ | -----: | -----: | ----: |
| Linear Regression        | 26,914 | 17,746 | 0.867 |
| Linear Regression (logY) | 21,904 | 14,597 | 0.912 |
| Random Forest            | 25,884 | 16,563 | 0.877 |
| XGBoost                  | 29,667 | 17,279 | 0.839 |
| Decision Tree            | 38,043 | 25,888 | 0.735 |

Best individual model:

```text
Linear Regression + log-transformed target
```

Best overall model:

```text
Stacked Ensemble
```

---

# Experimental Studies

## Decision Tree + Local Ridge Models

Architecture:

```text
Decision Tree
        ↓
Quantile segmentation
        ↓
Local Ridge regressors
```

Objective:

Determine whether local feature relationships outperform a single global model.

Result:

```text
RMSE: 28,279
R²: 0.853
```

Conclusion:

Global relationships generalized better than segmented local models.

---

## Correlation-Based Feature Removal

Objective:

Evaluate whether removing highly correlated features improves generalization and reduces redundancy.

Strong correlations identified:

```text
GarageCars ↔ GarageArea
YearBuilt ↔ GarageYrBlt
GrLivArea ↔ TotRmsAbvGrd
TotalBsmtSF ↔ 1stFlrSF
```

Candidate features:

```text
GarageCars
GarageYrBlt
TotRmsAbvGrd
1stFlrSF
```

Multiple combinations were tested.

Best result obtained after removing:

```text
GarageCars
GarageYrBlt
```

Result:

Before:

```text
RMSE: 21,904
R²: 0.9121
```

After:

```text
RMSE: 21,789
R²: 0.9130
```

Observation:

A minor but measurable improvement was observed.

Conclusion:

Removing selected redundant variables slightly improved generalization. However, correlation alone was not sufficient justification for feature removal and required empirical validation.

---

## Low-Correlation Feature Removal Study

Objective:

Evaluate whether features with weak correlation to SalePrice contribute meaningful predictive information.

Features with:

```text
|correlation| < 0.2
```

were removed and tested separately.

Examples:

```text
KitchenAbvGr
BedroomAbvGr
ScreenPorch
PoolArea
MoSold
OverallCond
```

Result:

Model performance degraded after removing low-correlation variables.

Observation:

Features with weak individual correlation may still contribute through interactions and nonlinear relationships.

Conclusion:

Low correlation alone was not sufficient evidence for feature removal.

---

# Stacked Learning

Implemented stacked learning using:

Base models:

- Log Linear Regression
- Random Forest

Meta model:

- Ridge Regression

Validation performance:

```text
RMSE : 21,701
MAE  : 14,346
R²   : 0.9137
```

Kaggle performance:

```text
0.14956
↓
0.14362
```

Leaderboard:

```text
3406
↓
2885
```

Improvement:

```text
+521 positions
```

Observation:

The ensemble improved both validation metrics and Kaggle performance over the best standalone model.

Conclusion:

Combining linear and nonlinear predictors improved generalization.

---

# Key Findings

- Log transformation significantly improved prediction performance
- Linear Regression outperformed standalone tree-based models
- Encoding inconsistencies can severely degrade performance
- Correlation alone was insufficient for feature removal decisions
- Combining linear and nonlinear predictors through stacking achieved the strongest overall performance

---

# Libraries

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- xgboost

---

# Dataset

Kaggle House Prices: Advanced Regression Techniques
