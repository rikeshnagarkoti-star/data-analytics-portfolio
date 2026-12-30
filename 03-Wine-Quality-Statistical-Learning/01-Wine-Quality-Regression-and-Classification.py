import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import statsmodels.api as sm
import scipy.stats as stats

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    mean_squared_error,
    r2_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier

from statsmodels.stats.outliers_influence import variance_inflation_factor

# -------------------------------------------------
# SET WORKING DIRECTORY
# -------------------------------------------------

os.chdir(r"D:\Stats Project")

# -------------------------------------------------
# LOAD DATASETS
# -------------------------------------------------

red = pd.read_csv(
    "winequality-red.csv",
    sep=';'
)

white = pd.read_csv(
    "winequality-white.csv",
    sep=';'
)

# Add wine type indicator
red['wine_type'] = 'red'
white['wine_type'] = 'white'

# Combine datasets
wine_data = pd.concat(
    [red, white],
    ignore_index=True
)

# -------------------------------------------------
# DATA INSPECTION & CLEANING
# -------------------------------------------------

print("Original shape:", wine_data.shape)

print("\nMissing values:")
print(wine_data.isnull().sum())

print("\nNumber of duplicate rows:")
print(wine_data.duplicated().sum())

# Remove duplicates
wine_data = wine_data.drop_duplicates()

print("\nShape after removing duplicates:")
print(wine_data.shape)

print("\nData types:")
print(wine_data.dtypes)

print("\nSummary statistics:")
print(wine_data.describe())

print("\nFirst 5 rows:")
print(wine_data.head())

print("\nWine type counts:")
print(wine_data['wine_type'].value_counts())

# Save cleaned dataset
wine_data.to_csv(
    "wine_combined_clean.csv",
    index=False
)

print("\nCleaned combined dataset saved successfully!")

# -------------------------------------------------
# CONVERT WINE TYPE TO NUMERIC
# -------------------------------------------------

wine_data['wine_type'] = wine_data['wine_type'].map({
    'red': 0,
    'white': 1
})

# -------------------------------------------------
# EXPLORATORY DATA ANALYSIS
# -------------------------------------------------

# Distribution of wine quality

plt.figure(figsize=(10,6))

sns.countplot(
    x='quality',
    hue='wine_type',
    data=wine_data,
    palette={
        0: 'red',
        1: '#fffdd0'
    },
    edgecolor='black',
    linewidth=0.5
)

plt.title('Distribution of Wine Quality by Wine Type')
plt.xlabel('Quality')
plt.ylabel('Count')

plt.legend(
    title='Wine Type',
    labels=['Red', 'White']
)

plt.savefig(
    "quality_distribution.svg",
    format='svg',
    bbox_inches='tight'
)

plt.show()

# -------------------------------------------------
# CORRELATION MATRIX
# -------------------------------------------------

plt.figure(figsize=(12,8))

correlation_matrix = wine_data.corr(
    numeric_only=True
)

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)

plt.title('Correlation Matrix')

plt.savefig(
    "correlation_matrix.svg",
    format='svg',
    bbox_inches='tight'
)

plt.show()

# -------------------------------------------------
# MULTIPLE LINEAR REGRESSION
# -------------------------------------------------

# Define predictors and response
X = wine_data.drop('quality', axis=1)
y = wine_data['quality']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=42
)

# Fit model
lm = LinearRegression()

lm.fit(X_train, y_train)

# Predictions
y_pred = lm.predict(X_test)

# Evaluation
r2 = r2_score(
    y_test,
    y_pred
)

rmse = mean_squared_error(
    y_test,
    y_pred
) ** 0.5

print("\nMultiple Linear Regression")
print("R-squared:", r2)
print("RMSE:", rmse)

# -------------------------------------------------
# REGRESSION COEFFICIENTS
# -------------------------------------------------

coefficients = pd.DataFrame({
    'Predictor': X.columns,
    'Coefficient': lm.coef_
})

print("\nRegression Coefficients:")
print(
    coefficients.sort_values(
        by='Coefficient',
        ascending=False
    )
)

# Export coefficients
coefficients.to_csv(
    "regression_coefficients.csv",
    index=False
)

# -------------------------------------------------
# OLS SUMMARY (P-VALUES)
# -------------------------------------------------

X_train_sm = sm.add_constant(X_train)

sm_model = sm.OLS(
    y_train,
    X_train_sm
).fit()

print("\nOLS Regression Summary")
print(sm_model.summary())

# -------------------------------------------------
# MULTICOLLINEARITY CHECK (VIF)
# -------------------------------------------------

vif_data = pd.DataFrame()

vif_data["Feature"] = X.columns

vif_data["VIF"] = [
    variance_inflation_factor(
        X.values,
        i
    )
    for i in range(len(X.columns))
]

print("\nVariance Inflation Factor (VIF):")
print(vif_data)

# -------------------------------------------------
# RESIDUAL PLOT
# -------------------------------------------------

residuals = y_test - y_pred

plt.figure(figsize=(8,5))

plt.scatter(
    y_pred,
    residuals,
    edgecolor='black'
)

plt.axhline(
    y=0,
    color='red',
    linestyle='--'
)

plt.xlabel('Predicted Values')
plt.ylabel('Residuals')
plt.title('Residual Plot')

plt.savefig(
    "residual_plot.svg",
    format='svg',
    bbox_inches='tight'
)

plt.show()

# -------------------------------------------------
# Q-Q PLOT
# -------------------------------------------------

plt.figure(figsize=(8,5))

stats.probplot(
    sm_model.resid,
    dist="norm",
    plot=plt
)

plt.title("Normal Q-Q Plot")

plt.savefig(
    "qq_plot.svg",
    format='svg',
    bbox_inches='tight'
)

plt.show()

# -------------------------------------------------
# CHECKING FOR NON-LINEARITY
# -------------------------------------------------

plt.figure(figsize=(8,5))

sns.regplot(
    x='alcohol',
    y='quality',
    data=wine_data,
    lowess=True,
    line_kws={'color': 'red'}
)

plt.title('Alcohol vs Quality with LOWESS Curve')
plt.xlabel('Alcohol')
plt.ylabel('Quality')

plt.savefig(
    "lowess_alcohol_quality.svg",
    format='svg',
    bbox_inches='tight'
)

plt.show()

# -------------------------------------------------
# SIMPLE LINEAR VS POLYNOMIAL REGRESSION
# -------------------------------------------------

# Use alcohol only
X_simple = wine_data[['alcohol']]
y_simple = wine_data['quality']

# Train-test split
X_train_simple, X_test_simple, y_train_simple, y_test_simple = train_test_split(
    X_simple,
    y_simple,
    test_size=0.3,
    random_state=42
)

# -------------------------------------------------
# SIMPLE LINEAR REGRESSION
# -------------------------------------------------

simple_lm = LinearRegression()

simple_lm.fit(
    X_train_simple,
    y_train_simple
)

y_pred_simple = simple_lm.predict(
    X_test_simple
)

simple_r2 = r2_score(
    y_test_simple,
    y_pred_simple
)

simple_rmse = mean_squared_error(
    y_test_simple,
    y_pred_simple
) ** 0.5

# -------------------------------------------------
# POLYNOMIAL REGRESSION
# -------------------------------------------------

poly_model = make_pipeline(
    PolynomialFeatures(degree=2),
    LinearRegression()
)

poly_model.fit(
    X_train_simple,
    y_train_simple
)

y_pred_poly = poly_model.predict(
    X_test_simple
)

poly_r2 = r2_score(
    y_test_simple,
    y_pred_poly
)

poly_rmse = mean_squared_error(
    y_test_simple,
    y_pred_poly
) ** 0.5

print("\nSimple Linear Regression Results")
print("R-squared:", simple_r2)
print("RMSE:", simple_rmse)

print("\nPolynomial Regression Results")
print("R-squared:", poly_r2)
print("RMSE:", poly_rmse)

# -------------------------------------------------
# POLYNOMIAL REGRESSION PLOT
# -------------------------------------------------

plt.figure(figsize=(8,5))

plt.scatter(
    X_test_simple,
    y_test_simple,
    alpha=0.4,
    edgecolor='black'
)

sorted_idx = X_test_simple['alcohol'].argsort()

plt.plot(
    X_test_simple.iloc[sorted_idx],
    y_pred_poly[sorted_idx],
    color='red',
    linewidth=2
)

plt.xlabel('Alcohol')
plt.ylabel('Quality')
plt.title('Polynomial Regression: Alcohol vs Quality')

plt.savefig(
    "polynomial_regression.svg",
    format='svg',
    bbox_inches='tight'
)

plt.show()

# -------------------------------------------------
# NON-LINEAR MODEL COMPARISON
# -------------------------------------------------

comparison = pd.DataFrame({
    'Model': [
        'Simple Linear Regression',
        'Polynomial Regression'
    ],
    'R-squared': [
        simple_r2,
        poly_r2
    ],
    'RMSE': [
        simple_rmse,
        poly_rmse
    ]
})

print("\nModel Comparison")
print(comparison)

# Export comparison table
comparison.to_csv(
    "model_comparison.csv",
    index=False
)

# -------------------------------------------------
# CLASSIFICATION
# -------------------------------------------------

# Create binary response variable
wine_data['high_quality'] = (
    wine_data['quality'] >= 7
).astype(int)

print("\nHigh Quality Class Distribution:")
print(
    wine_data['high_quality'].value_counts()
)

# Define predictors and response
X_class = wine_data.drop(
    ['quality', 'high_quality'],
    axis=1
)

y_class = wine_data['high_quality']

# Train-test split
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_class,
    y_class,
    test_size=0.3,
    random_state=42
)

# -------------------------------------------------
# LOGISTIC REGRESSION
# -------------------------------------------------

log_model = LogisticRegression(
    max_iter=1000
)

log_model.fit(
    X_train_c,
    y_train_c
)

# Predictions
y_pred_log = log_model.predict(
    X_test_c
)

# Accuracy
log_accuracy = accuracy_score(
    y_test_c,
    y_pred_log
)

print("\nLogistic Regression Accuracy:")
print(log_accuracy)

# Confusion matrix
log_cm = confusion_matrix(
    y_test_c,
    y_pred_log
)

print("\nLogistic Regression Confusion Matrix:")
print(log_cm)

# Classification report
print("\nLogistic Regression Classification Report:")
print(
    classification_report(
        y_test_c,
        y_pred_log
    )
)

# -------------------------------------------------
# KNN CLASSIFICATION
# -------------------------------------------------

# Scale data for KNN
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train_c
)

X_test_scaled = scaler.transform(
    X_test_c
)

# Fit KNN
knn_model = KNeighborsClassifier(
    n_neighbors=5
)

knn_model.fit(
    X_train_scaled,
    y_train_c
)

# Predictions
y_pred_knn = knn_model.predict(
    X_test_scaled
)

# Accuracy
knn_accuracy = accuracy_score(
    y_test_c,
    y_pred_knn
)

print("\nKNN Accuracy:")
print(knn_accuracy)

# Confusion matrix
knn_cm = confusion_matrix(
    y_test_c,
    y_pred_knn
)

print("\nKNN Confusion Matrix:")
print(knn_cm)

# Classification report
print("\nKNN Classification Report:")
print(
    classification_report(
        y_test_c,
        y_pred_knn
    )
)

# -------------------------------------------------
# CLASSIFICATION MODEL COMPARISON
# -------------------------------------------------

classification_comparison = pd.DataFrame({
    'Model': [
        'Logistic Regression',
        'KNN'
    ],
    'Accuracy': [
        log_accuracy,
        knn_accuracy
    ]
})

print("\nClassification Model Comparison")
print(classification_comparison)

# Export comparison table
classification_comparison.to_csv(
    "classification_model_comparison.csv",
    index=False
)

# -------------------------------------------------
# CROSS-VALIDATION
# -------------------------------------------------

cv_scores = cross_val_score(
    lm,
    X,
    y,
    cv=5,
    scoring='r2'
)

print("\nCross-Validation R-squared Scores:")
print(cv_scores)

print("\nAverage CV R-squared:")
print(np.mean(cv_scores))

print("\nStandard Deviation of CV Scores:")
print(np.std(cv_scores))

print(
    "\nRange of CV Scores:",
    cv_scores.max() - cv_scores.min()
)