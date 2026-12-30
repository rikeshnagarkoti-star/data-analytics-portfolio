# Spotify Song Success Analysis and Prediction

**Tools:** Python, Pandas, Scikit-learn, XGBoost  
**Project type:** Group academic research project  
**Team:** Group 16

## Overview

Investigated the audio characteristics and potential hit-song success of movie soundtrack tracks on Spotify using statistical analysis and machine learning.

The study analysed 87,327 cleaned tracks across 114 music genres to compare soundtrack and non-soundtrack songs and identify factors associated with song success.

## My Contribution

Contributed to the research and analytical workflow, including data preprocessing, feature engineering, statistical analysis, machine learning, model evaluation and interpretation of results.

## Methodology

- Cleaned and prepared the Spotify dataset, including duplicate and outlier removal.
- Created soundtrack and hit-song classification variables.
- Conducted exploratory data analysis and correlation analysis.
- Used the Mann–Whitney U test to compare soundtrack and non-soundtrack audio characteristics.
- Developed Logistic Regression, Decision Tree, Random Forest and XGBoost classification models.
- Applied SMOTE and class weighting to address class imbalance.
- Used feature selection, cross-validation and hyperparameter tuning.
- Evaluated models using accuracy, precision, recall, F1-score and ROC-AUC.

## Key Findings

- Soundtrack and non-soundtrack songs showed statistically significant differences across several audio features, although the effect sizes were generally small.
- Acousticness, instrumentalness, energy and loudness were among the influential features in the analysis.
- Logistic Regression achieved a baseline ROC-AUC of 0.7928.
- Hyperparameter-tuned XGBoost achieved a ROC-AUC of 0.8232.
- Threshold optimisation improved the Logistic Regression F1-score from 0.1717 to 0.2885.

## Skills Demonstrated

- Python and data preprocessing
- Exploratory data analysis
- Statistical hypothesis testing
- Feature engineering and selection
- Machine learning classification
- SMOTE and class imbalance handling
- Model tuning and cross-validation
- Model evaluation and interpretation

## Project Materials

- `Spotify_Song_Success_Analysis.pdf` – Final research report
- `Spotify-Song-Success-Machine-Learning.ipynb` – Jupyter Notebook containing data analysis and machine learning workflows
- `Spotify-Song-Success-Analysis-Presentation.pptx` – Presentation slides
- `Spotify-Song-Success-Analysis-Presentation.pdf` – PDF version of the presentation
