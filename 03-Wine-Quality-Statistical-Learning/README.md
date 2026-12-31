# Wine Quality Prediction and Exploration Using Statistical Learning

**Tools:** Python, Pandas, Scikit-learn, Statistical Learning  
**Project type:** Academic assignment – Two parts

## Overview

A two-part statistical learning project using physicochemical measurements of red and white wines to investigate wine quality prediction and explore patterns within the dataset.

The project applied regression, classification and unsupervised learning methods to understand relationships between wine characteristics and quality.

## Part 1 – Regression and Classification

- Combined and cleaned red and white wine datasets.
- Conducted exploratory data analysis and correlation analysis.
- Applied multiple linear regression and polynomial regression.
- Used logistic regression and K-Nearest Neighbours (KNN) for classification.
- Evaluated model performance using five-fold cross-validation and diagnostic measures.

## Part 2 – Advanced Supervised and Unsupervised Learning

- Developed Decision Tree and Random Forest classifiers.
- Investigated tree complexity and cost-complexity pruning.
- Compared linear and radial basis function (RBF) Support Vector Machines.
- Applied class weighting and hyperparameter tuning to address class imbalance.
- Used Principal Component Analysis (PCA) to explore the main sources of variation.
- Applied K-Means and Hierarchical Clustering to identify groups of wines.

## Key Findings

- Multiple linear regression achieved an R² of approximately 0.30.
- KNN slightly outperformed logistic regression in classification accuracy and recall in Part 1.
- The tuned Random Forest achieved an F1-score of 0.482 in Part 2.
- The tuned RBF SVM achieved the strongest classification performance, with an F1-score of 0.544.
- Alcohol content consistently emerged as an important predictor of wine quality.
- The first two principal components explained approximately 49.7% of the total variance.
- Clustering revealed differences in wine characteristics, although the groups showed only moderate separation.

## Data

The project uses the red and white wine quality datasets provided by the university course. Both files are included in this folder:

- `winequality-red.csv`: 1,599 red wines
- `winequality-white.csv`: 4,898 white wines

Each wine has 11 physicochemical measurements and a quality score. The files are semicolon-separated.

## Skills Demonstrated

- Python and data analysis
- Data cleaning and exploratory data analysis
- Regression and classification
- Decision Trees and Random Forest
- Support Vector Machines
- Principal Component Analysis
- K-Means and Hierarchical Clustering
- Cross-validation and model evaluation
- Statistical interpretation and visualisation

## Project Materials

### Part 1 – Regression and Classification

- `01-Wine-Quality-Regression-and-Classification.pdf` – Final assignment report
- `01-Wine-Quality-Regression-and-Classification.py` – Python analysis script

### Part 2 – Advanced Statistical Learning

- `02-Wine-Quality-Advanced-Statistical-Learning.pdf` – Final assignment report
- `02-Wine-Quality-Advanced-Statistical-Learning.py` – Python analysis script

### Data

- `winequality-red.csv` – Red wine dataset
- `winequality-white.csv` – White wine dataset
