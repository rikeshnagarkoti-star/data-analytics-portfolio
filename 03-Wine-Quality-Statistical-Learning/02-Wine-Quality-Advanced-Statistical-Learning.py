# =====================================================
# Statistical Learning - Home Exercise 2
# Wine Quality Dataset
# =====================================================

# =====================================================
# Import Libraries
# =====================================================

import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    cross_val_score
)


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import pdist
from sklearn.model_selection import StratifiedKFold

from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# =====================================================
# Figure Output Directory
# =====================================================

FIG_PATH = r"D:\Stats Project\assignment figure 2"

# =====================================================
# Data Loading and Preparation
# =====================================================

# Load datasets
red = pd.read_csv("winequality-red.csv", sep=";")
white = pd.read_csv("winequality-white.csv", sep=";")

# Add wine type indicator
red["wine_type"] = 1
white["wine_type"] = 0

# Combine datasets
wine = pd.concat([red, white], ignore_index=True)

# Remove duplicate observations
wine = wine.drop_duplicates()

# Create binary target variable
wine["high_quality"] = (wine["quality"] >= 7).astype(int)

# Dataset summary
print("Dataset Shape:")
print(wine.shape)

print("\nClass Counts:")
print(wine["high_quality"].value_counts())

print("\nClass Proportions:")
print(wine["high_quality"].value_counts(normalize=True))

# =====================================================
# Class Imbalance Assessment
# =====================================================

class_proportions = wine["high_quality"].value_counts(normalize=True)

print("\nClass Imbalance Assessment")
print("-" * 40)
print(f"Low Quality Wines : {class_proportions[0]:.3f}")
print(f"High Quality Wines: {class_proportions[1]:.3f}")

imbalance_ratio = class_proportions[0] / class_proportions[1]

print(f"Imbalance Ratio: {imbalance_ratio:.2f}:1")

# =====================================================
# Train-Test Split
# =====================================================

X = wine.drop(columns=["quality", "high_quality"])
y = wine["high_quality"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Set Shape:")
print(X_train.shape)

print("\nTesting Set Shape:")
print(X_test.shape)

print("\nTraining Class Proportions:")
print(y_train.value_counts(normalize=True))

print("\nTesting Class Proportions:")
print(y_test.value_counts(normalize=True))


# =====================================================
# Part 1 - Decision Tree Classification
# Baseline Decision Tree
# =====================================================

tree = DecisionTreeClassifier(
    random_state=42
)

tree.fit(X_train, y_train)

y_pred_tree = tree.predict(X_test)

print("\nBaseline Decision Tree Results")
print("-" * 40)

print("Accuracy :", accuracy_score(y_test, y_pred_tree))
print("Precision:", precision_score(y_test, y_pred_tree))
print("Recall   :", recall_score(y_test, y_pred_tree))
print("F1 Score :", f1_score(y_test, y_pred_tree))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred_tree))


# =====================================================
# Tree Structure Information
# =====================================================

print("\nTree Depth:", tree.get_depth())
print("Number of Leaves:", tree.get_n_leaves())


# =====================================================
# Decision Tree Visualization
# First Three Levels
# =====================================================

plt.figure(figsize=(20, 10))

plot_tree(
    tree,
    feature_names=X.columns,
    class_names=["Low", "High"],
    filled=True,
    rounded=True,
    max_depth=3
)

plt.title("Decision Tree (First Three Levels)")

plt.savefig(
    f"{FIG_PATH}\\decision_tree_first3levels.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# =====================================================
# Decision Tree Complexity Investigation
# Using 5-Fold Stratified Cross Validation
# =====================================================


cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

depth_results = []

for depth in range(2, 16):

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    depth_results.append({
        "Depth": depth,
        "Mean_F1": cv_scores.mean(),
        "Std_F1": cv_scores.std()
    })

depth_results = pd.DataFrame(depth_results)

print("\nDecision Tree Complexity Results")
print(depth_results)


# =====================================================
# Plot: Effect of Tree Complexity
# =====================================================

plt.figure(figsize=(8,5))

plt.plot(
    depth_results["Depth"],
    depth_results["Mean_F1"],
    marker="o",
    linewidth=2
)

plt.xlabel("Maximum Tree Depth")
plt.ylabel("Cross-Validated F1 Score")
plt.title("Decision Tree Complexity (5-Fold CV)")

plt.grid(True)

plt.savefig(
    f"{FIG_PATH}\\tree_complexity_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    depth_results.loc[
        depth_results["Mean_F1"].idxmax()
    ]
)

# =====================================================
# Selection of Optimal Tree Depth
# =====================================================

best_depth = depth_results.loc[
    depth_results["Mean_F1"].idxmax(),
    "Depth"
]

best_f1 = depth_results["Mean_F1"].max()

print("\nOptimal Depth Based on F1 Score")
print("Selected Depth:", best_depth)
print("Best F1 Score:", best_f1)

print(
    f"\nModel Selection Criterion:"
    f"\nThe depth-{best_depth} tree was selected using the highest "
    f"cross-validated F1-score. Because the dataset is imbalanced "
    f"(81% low-quality and 19% high-quality wines), F1-score was "
    f"preferred over accuracy when selecting tree complexity."
)

# =====================================================
# Tree A - Best Accuracy Model
# Max Depth = 3
# =====================================================

tree_a = DecisionTreeClassifier(
    max_depth=3,
    random_state=42
)

tree_a.fit(X_train, y_train)

y_pred_a = tree_a.predict(X_test)

print("\nTree A (Depth 3)")
print("-" * 40)

print("Accuracy :", accuracy_score(y_test, y_pred_a))
print("Precision:", precision_score(y_test, y_pred_a))
print("Recall   :", recall_score(y_test, y_pred_a))
print("F1 Score :", f1_score(y_test, y_pred_a))

# =====================================================
# Tree B - Best F1 Model
# =====================================================

tree_b = DecisionTreeClassifier(
    max_depth=best_depth,
    random_state=42
)

tree_b.fit(X_train, y_train)

y_pred_b = tree_b.predict(X_test)

print(f"\nTree B (Depth {best_depth})")
print("-" * 40)

print("Accuracy :", accuracy_score(y_test, y_pred_b))
print("Precision:", precision_score(y_test, y_pred_b))
print("Recall   :", recall_score(y_test, y_pred_b))
print("F1 Score :", f1_score(y_test, y_pred_b))

# =====================================================
# Tree A Visualization
# =====================================================

plt.figure(figsize=(20,10))

plot_tree(
    tree_a,
    feature_names=X.columns,
    class_names=["Low", "High"],
    filled=True,
    rounded=True
)

plt.title("Tree A (Depth = 3)")

plt.savefig(
    f"{FIG_PATH}\\tree_A_depth3.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Tree B Depth:", tree_b.get_depth())
print("Tree B Leaves:", tree_b.get_n_leaves())

# =====================================================
# Cost-Complexity Pruning
# =====================================================

path = tree.cost_complexity_pruning_path(
    X_train,
    y_train
)

ccp_alphas = path.ccp_alphas

pruning_results = []

for alpha in ccp_alphas:

    pruned_tree = DecisionTreeClassifier(
        random_state=42,
        ccp_alpha=alpha
    )

    cv_scores = cross_val_score(
        pruned_tree,
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    pruning_results.append({
        "Alpha": alpha,
        "Mean_F1": cv_scores.mean(),
        "Std_F1": cv_scores.std()
    })

pruning_results = pd.DataFrame(pruning_results)

print("\nPruning Results (first rows)")
print(pruning_results.head())

print("\nPruning Results (last rows)")
print(pruning_results.tail())

# =====================================================
# Cost-Complexity Pruning Plot
# =====================================================

plt.figure(figsize=(8,5))

plt.plot(
    pruning_results["Alpha"],
    pruning_results["Mean_F1"],
    label="Mean CV F1"
)

plt.xlabel("ccp_alpha")
plt.ylabel("Score")
plt.title("Effect of Cost-Complexity Pruning")

plt.legend()
plt.grid(True)

plt.savefig(
    f"{FIG_PATH}\\cost_complexity_pruning.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

best_pruned = pruning_results.loc[
    pruning_results["Mean_F1"].idxmax()
]

print("\nBest Pruned Tree")
print(best_pruned)

print(
    "\nPruning Selection Criterion:"
    "\nThe optimal pruning parameter was selected using the highest "
    "\nF1-score because the dataset is imbalanced. This approach "
    "\nfavours a balance between precision and recall rather than "
    "\nmaximising accuracy alone."
)
best_alpha = best_pruned["Alpha"]

pruned_tree = DecisionTreeClassifier(
    random_state=42,
    ccp_alpha=best_alpha
)

pruned_tree.fit(X_train, y_train)

pred_pruned = pruned_tree.predict(X_test)

print("\nOptimal Pruned Tree")
print("-" * 40)

print("Accuracy :", accuracy_score(y_test, pred_pruned))
print("Precision:", precision_score(y_test, pred_pruned))
print("Recall   :", recall_score(y_test, pred_pruned))
print("F1 Score :", f1_score(y_test, pred_pruned))

print("Depth :", pruned_tree.get_depth())
print("Leaves:", pruned_tree.get_n_leaves())

print(
    "\nEffect of Pruning:"
    f"\nLeaves reduced from {tree.get_n_leaves()} to {pruned_tree.get_n_leaves()}."
    f"\nF1-score improved from {f1_score(y_test, y_pred_tree):.3f} "
    f"to {f1_score(y_test, pred_pruned):.3f}."
)
# =====================================================
# Cross-Validation of Final Pruned Tree
# =====================================================

cv_scores = cross_val_score(
    pruned_tree,
    X_train,
    y_train,
    cv=cv,
    scoring="f1"
)

print("\n5-Fold Stratified Cross-Validation F1 Scores")
print(cv_scores)

print("\nMean F1:")
print(cv_scores.mean())

print("\nStandard Deviation:")
print(cv_scores.std())


# =====================================================
# Cross-Validation Boxplot
# =====================================================

plt.figure(figsize=(6,4))

plt.boxplot(cv_scores)

plt.ylabel("F1 Score")
plt.title("5-Fold Stratified Cross-Validation of Pruned Tree")

plt.savefig(
    f"{FIG_PATH}\\pruned_tree_stratified_cv.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# =====================================================
# Decision Tree Feature Importance
# =====================================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": pruned_tree.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nDecision Tree Feature Importance")
print(importance)

# =====================================================
# Decision Tree Feature Importance Plot
# =====================================================

plt.figure(figsize=(8,6))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)
plt.title("Decision Tree Feature Importance")

plt.savefig(
    f"{FIG_PATH}\\decision_tree_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# =====================================================
# Random Forest - Baseline Model
# =====================================================

rf = RandomForestClassifier(
    random_state=42,
    n_estimators=100
)

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

print("\nBaseline Random Forest")
print("-" * 40)

print("Accuracy :", accuracy_score(y_test, y_pred_rf))
print("Precision:", precision_score(y_test, y_pred_rf))
print("Recall   :", recall_score(y_test, y_pred_rf))
print("F1 Score :", f1_score(y_test, y_pred_rf))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred_rf))

cm_rf = confusion_matrix(y_test, y_pred_rf)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm_rf,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig(
    f"{FIG_PATH}\\random_forest_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# =====================================================
# Random Forest Hyperparameter Tuning
# =====================================================

param_grid = {
    "n_estimators": [100, 200, 300],
    "max_features": ["sqrt", "log2"],
    "max_depth": [None, 10, 20]
}

rf_grid = GridSearchCV(
    RandomForestClassifier(
        random_state=42
    ),
    param_grid=param_grid,
    scoring="f1",
    cv=5,
    n_jobs=-1
)

rf_grid.fit(X_train, y_train)

print("\nBest Random Forest Parameters")
print(rf_grid.best_params_)

print("\nBest Cross-Validated F1")
print(rf_grid.best_score_)

# =====================================================
# Tuned Random Forest
# =====================================================

best_rf = rf_grid.best_estimator_

y_pred_rf_tuned = best_rf.predict(X_test)

print("\nTuned Random Forest")
print("-" * 40)

print("Accuracy :", accuracy_score(y_test, y_pred_rf_tuned))
print("Precision:", precision_score(y_test, y_pred_rf_tuned))
print("Recall   :", recall_score(y_test, y_pred_rf_tuned))
print("F1 Score :", f1_score(y_test, y_pred_rf_tuned))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, y_pred_rf_tuned))

comparison = pd.DataFrame({
    "Model": [
        "Baseline Tree",
        "Tree B",
        "Pruned Tree",
        "Tuned Random Forest"
    ],
    "Accuracy": [
        accuracy_score(y_test, y_pred_tree),
        accuracy_score(y_test, y_pred_b),
        accuracy_score(y_test, pred_pruned),
        accuracy_score(y_test, y_pred_rf_tuned)
    ],
    "F1": [
        f1_score(y_test, y_pred_tree),
        f1_score(y_test, y_pred_b),
        f1_score(y_test, pred_pruned),
        f1_score(y_test, y_pred_rf_tuned)
    ]
})

print("\nModel Comparison")
print(comparison.round(3))

rf_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": best_rf.feature_importances_
})

rf_importance = rf_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nRandom Forest Feature Importance")
print(rf_importance)

# =====================================================
# Random Forest Feature Importance Plot
# =====================================================

plt.figure(figsize=(8,6))

sns.barplot(
    data=rf_importance,
    x="Importance",
    y="Feature"
)

plt.title("Random Forest Feature Importance")

plt.savefig(
    f"{FIG_PATH}\\random_forest_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

best_model = comparison.loc[
    comparison["F1"].idxmax()
]

print("\nBest Overall Model")
print(best_model)

print(
    "\nModel Comparison Interpretation:"
    "\nThe tuned Random Forest achieved the highest F1-score "
    "and accuracy among all tree-based models. Although the "
    "improvement in F1-score relative to the pruned decision tree "
    "was modest, Random Forest produced the strongest overall "
    "predictive performance and was selected as the final tree-based model."
)

print(
    "\nFeature Importance Interpretation:"
    "\nAlcohol was the most influential predictor in both the "
    "decision tree and random forest models. Wine type had very "
    "low importance, suggesting that wine quality is primarily "
    "determined by physicochemical characteristics rather than "
    "whether the wine is red or white."
)
# =====================================================
# PART 2: SUPPORT VECTOR MACHINES (SVM)
# =====================================================
# =====================================================
# Standardise Data for SVM
# =====================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n")
print("=" * 60)
print("PART 2: SUPPORT VECTOR MACHINES (SVM)")
print("=" * 60)

# =====================================================
# Baseline Linear SVM
# =====================================================
svm_linear = SVC(
    kernel="linear",
    random_state=42
)

svm_linear.fit(
    X_train_scaled,
    y_train
)

y_pred_linear = svm_linear.predict(
    X_test_scaled
)

print("\nBaseline Linear SVM")
print("-" * 40)

print("Accuracy :", accuracy_score(y_test, y_pred_linear))
print("Precision:", precision_score(y_test, y_pred_linear, zero_division=0))
print("Recall   :", recall_score(y_test, y_pred_linear, zero_division=0))
print("F1 Score :", f1_score(y_test, y_pred_linear, zero_division=0))

# =====================================================
# Linear SVM Confusion Matrix
# =====================================================

cm_linear = confusion_matrix(
    y_test,
    y_pred_linear
)

print("\nConfusion Matrix")
print(cm_linear)

# =====================================================
# Linear SVM (Balanced Classes)
# =====================================================

svm_linear_balanced = SVC(
    kernel="linear",
    class_weight="balanced",
    random_state=42
)

svm_linear_balanced.fit(
    X_train_scaled,
    y_train
)

y_pred_linear_balanced = svm_linear_balanced.predict(
    X_test_scaled
)

print("\nLinear SVM (Balanced Classes)")
print("-" * 40)

print("Accuracy :", accuracy_score(y_test, y_pred_linear_balanced))
print("Precision:", precision_score(y_test, y_pred_linear_balanced))
print("Recall   :", recall_score(y_test, y_pred_linear_balanced))
print("F1 Score :", f1_score(y_test, y_pred_linear_balanced))

cm_linear_balanced = confusion_matrix(
    y_test,
    y_pred_linear_balanced
)

print("\nConfusion Matrix")
print(cm_linear_balanced)

# =====================================================
# Baseline RBF SVM
# =====================================================

svm_rbf = SVC(
    kernel="rbf",
    random_state=42
)

svm_rbf.fit(
    X_train_scaled,
    y_train
)

y_pred_rbf = svm_rbf.predict(
    X_test_scaled
)

print("\nBaseline RBF SVM")
print("-" * 40)

print("Accuracy :", accuracy_score(y_test, y_pred_rbf))
print("Precision:", precision_score(y_test, y_pred_rbf))
print("Recall   :", recall_score(y_test, y_pred_rbf))
print("F1 Score :", f1_score(y_test, y_pred_rbf))

cm_rbf = confusion_matrix(
    y_test,
    y_pred_rbf
)

print("\nConfusion Matrix")
print(cm_rbf)

# =====================================================
# RBF SVM (Balanced Classes)
# =====================================================

svm_rbf_balanced = SVC(
    kernel="rbf",
    class_weight="balanced",
    random_state=42
)

svm_rbf_balanced.fit(
    X_train_scaled,
    y_train
)

y_pred_rbf_balanced = svm_rbf_balanced.predict(
    X_test_scaled
)

print("\nRBF SVM (Balanced Classes)")
print("-" * 40)

print("Accuracy :", accuracy_score(y_test, y_pred_rbf_balanced))
print("Precision:", precision_score(y_test, y_pred_rbf_balanced))
print("Recall   :", recall_score(y_test, y_pred_rbf_balanced))
print("F1 Score :", f1_score(y_test, y_pred_rbf_balanced))

cm_rbf_balanced = confusion_matrix(
    y_test,
    y_pred_rbf_balanced
)

print("\nConfusion Matrix")
print(cm_rbf_balanced)

# =====================================================
# Hyperparameter Tuning - Linear SVM
# =====================================================

param_grid_linear = {
    "C": [0.1, 1, 10, 100]
}

grid_linear = GridSearchCV(
    SVC(
        kernel="linear",
        class_weight="balanced"
    ),
    param_grid=param_grid_linear,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

grid_linear.fit(
    X_train_scaled,
    y_train
)

print("\nBest Linear SVM Parameters")
print(grid_linear.best_params_)

print("\nBest Linear SVM Cross-Validated F1")
print(grid_linear.best_score_)

# =====================================================
# Hyperparameter Tuning - RBF SVM
# =====================================================

param_grid = {
    "C": [0.1, 1, 10, 100],
    "gamma": ["scale", 0.001, 0.01, 0.1, 1]
}

grid_svm = GridSearchCV(
    SVC(
        kernel="rbf",
        class_weight="balanced"
    ),
    param_grid=param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

grid_svm.fit(
    X_train_scaled,
    y_train
)
print("\nBest SVM Parameters")
print(grid_svm.best_params_)

print("\nBest Cross-Validated F1")
print(grid_svm.best_score_)

# =====================================================
# RBF SVM Grid Search Results
# =====================================================

svm_grid_results = pd.DataFrame(
    grid_svm.cv_results_
)

print("\nTop 10 RBF SVM Parameter Combinations")

print(
    svm_grid_results[
        [
            "param_C",
            "param_gamma",
            "mean_test_score"
        ]
    ]
    .sort_values(
        "mean_test_score",
        ascending=False
    )
    .head(10)
)

# =====================================================
# Tuned Linear SVM
# =====================================================

best_linear_svm = grid_linear.best_estimator_

y_pred_best_linear = best_linear_svm.predict(
    X_test_scaled
)

print("\nTuned Linear SVM")
print("-" * 40)

print("Accuracy :", accuracy_score(y_test, y_pred_best_linear))
print("Precision:", precision_score(y_test, y_pred_best_linear))
print("Recall   :", recall_score(y_test, y_pred_best_linear))
print("F1 Score :", f1_score(y_test, y_pred_best_linear))

cm_best_linear = confusion_matrix(
    y_test,
    y_pred_best_linear
)

print("\nConfusion Matrix")
print(cm_best_linear)
# =====================================================
# Tuned RBF SVM
# =====================================================

best_svm = grid_svm.best_estimator_

y_pred_best_svm = best_svm.predict(
    X_test_scaled
)

print("\nTuned RBF SVM")
print("-" * 40)

print("Accuracy :", accuracy_score(y_test, y_pred_best_svm))
print("Precision:", precision_score(y_test, y_pred_best_svm))
print("Recall   :", recall_score(y_test, y_pred_best_svm))
print("F1 Score :", f1_score(y_test, y_pred_best_svm))

cm_best_svm = confusion_matrix(
    y_test,
    y_pred_best_svm
)

print("\nConfusion Matrix")
print(cm_best_svm)

# =====================================================
# SVM Model Comparison
# =====================================================

svm_comparison = pd.DataFrame({
    "Model": [
        "Linear SVM",
        "Linear SVM (Balanced)",
        "Tuned Linear SVM",
        "RBF SVM",
        "RBF SVM (Balanced)",
        "Tuned RBF SVM"
    ],

    "Accuracy": [
        round(accuracy_score(y_test, y_pred_linear), 3),
        round(accuracy_score(y_test, y_pred_linear_balanced), 3),
        round(accuracy_score(y_test, y_pred_best_linear), 3),
        round(accuracy_score(y_test, y_pred_rbf), 3),
        round(accuracy_score(y_test, y_pred_rbf_balanced), 3),
        round(accuracy_score(y_test, y_pred_best_svm), 3)
    ],

    "F1": [
        round(f1_score(y_test, y_pred_linear), 3),
        round(f1_score(y_test, y_pred_linear_balanced), 3),
        round(f1_score(y_test, y_pred_best_linear), 3),
        round(f1_score(y_test, y_pred_rbf), 3),
        round(f1_score(y_test, y_pred_rbf_balanced), 3),
        round(f1_score(y_test, y_pred_best_svm), 3)
    ]
})

print("\nSVM Model Comparison")
print(svm_comparison)
best_svm_model = svm_comparison.loc[
    svm_comparison["F1"].idxmax()
]

print("\nBest SVM Model")
print(best_svm_model)

print(
    "\nModel Evaluation Note:"
    "\nHyperparameters for the tuned SVM models were selected "
    "using cross-validation on the training data. Final model "
    "performance was then evaluated on the independent test "
    "set for all SVM models to ensure a fair comparison."
)

print(
    "\nCross-Validation Stability Assessment:"
    "\nAlthough GridSearchCV already provides cross-validated "
    "performance estimates, an additional summary of fold "
    "scores is reported to assess the stability of the final "
    "selected SVM model."
)

# =====================================================
# Cross-Validation of Final SVM
# =====================================================

svm_cv_scores = cross_val_score(
    best_svm,
    X_train_scaled,
    y_train,
    cv=cv,
    scoring="f1"
)

print("\n5-Fold Stratified Cross-Validation F1 Scores")
print(svm_cv_scores)

print("\nMean F1:")
print(svm_cv_scores.mean())

print("\nStandard Deviation:")
print(svm_cv_scores.std())

# =====================================================
# Tuned SVM Confusion Matrix Plot
# =====================================================

plt.figure(figsize=(6,5))

sns.heatmap(
    cm_best_svm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Tuned RBF SVM Confusion Matrix")

plt.savefig(
    f"{FIG_PATH}\\svm_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()
print(
    "\nSVM Interpretation:"
    f"\nApplying balanced class weights produced a substantial "
    f"improvement in SVM performance. The baseline linear SVM "
    f"achieved an F1-score of {f1_score(y_test, y_pred_linear):.3f}, "
    f"whereas the balanced linear SVM increased this to "
    f"{f1_score(y_test, y_pred_linear_balanced):.3f}. "
    f"The baseline RBF SVM achieved an F1-score of "
    f"{f1_score(y_test, y_pred_rbf):.3f}, while the balanced "
    f"RBF SVM achieved {f1_score(y_test, y_pred_rbf_balanced):.3f}. "
    f"Hyperparameter tuning produced only modest additional "
    f"changes, suggesting that class balancing was the most "
    f"important factor in improving predictive performance."
)

print(
    "\nParameter Investigation:"
    "\nThe best RBF SVM performance was achieved with "
    "C=1 and gamma=0.1. Performance differences among "
    "the strongest parameter combinations were relatively "
    "small, suggesting that the model is robust to modest "
    "changes in tuning parameters."
)

# =====================================================
# PART 3: PCA AND CLUSTERING
# =====================================================

print("\n")
print("=" * 60)
print("PART 3: PCA AND CLUSTERING")
print("=" * 60)

# =====================================================
# Load Combined Wine Dataset
# =====================================================

wine_df = pd.read_csv(
    "wine_combined_clean.csv"
)

# =====================================================
# Create PCA Dataset
# =====================================================

X_pca = wine_df.drop(
    columns=["quality", "wine_type"]
).copy()

print("\nPCA Dataset Shape")
print(X_pca.shape)

# =====================================================
# Standardise Variables
# =====================================================

scaler_pca = StandardScaler()

X_scaled_pca = scaler_pca.fit_transform(
    X_pca
)

print("\nPCA Standardisation Complete")

# =====================================================
# Principal Component Analysis
# =====================================================

from sklearn.decomposition import PCA

pca = PCA()

pca_scores = pca.fit_transform(
    X_scaled_pca
)

explained_variance = (
    pca.explained_variance_ratio_
)

# =====================================================
# PCA Variance Table
# =====================================================

pca_variance = pd.DataFrame({
    "Principal Component":
        [f"PC{i+1}" for i in range(len(explained_variance))],

    "Explained Variance":
        explained_variance,

    "Cumulative Variance":
        explained_variance.cumsum()
})

print("\nPCA Variance Summary")
print(pca_variance)

print(
    "\nPCA Interpretation:"
    "\nThe first two principal components explained "
    f"{pca_variance['Cumulative Variance'][1]*100:.1f}% "
    "of total variance."
)

# =====================================================
# PCA Loadings
# =====================================================

pca_loadings = pd.DataFrame(
    pca.components_.T,
    columns=[
        f"PC{i+1}"
        for i in range(X_pca.shape[1])
    ],
    index=X_pca.columns
)

print("\nPC1 Loadings")
print(
    pca_loadings["PC1"]
    .sort_values(
        key=abs,
        ascending=False
    )
)

print("\nPC2 Loadings")
print(
    pca_loadings["PC2"]
    .sort_values(
        key=abs,
        ascending=False
    )
)

# =====================================================
# PCA Scatter Plot
# =====================================================

pca_plot_df = pd.DataFrame({
    "PC1": pca_scores[:, 0],
    "PC2": pca_scores[:, 1],
    "wine_type": wine_df["wine_type"]
})

plt.figure(figsize=(8,6))

sns.scatterplot(
    data=pca_plot_df,
    x="PC1",
    y="PC2",
    hue="wine_type",
    alpha=0.6
)

plt.title("PCA: First Two Principal Components")

plt.savefig(
    f"{FIG_PATH}\\pca_scatterplot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# =====================================================
# Scree Plot
# =====================================================

plt.figure(figsize=(8,5))

plt.plot(
    range(1, len(explained_variance)+1),
    explained_variance,
    marker="o"
)

plt.xlabel("Principal Component")
plt.ylabel("Explained Variance Ratio")
plt.title("PCA Scree Plot")

plt.savefig(
    f"{FIG_PATH}\\pca_scree_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# =====================================================
# K-Means Clustering
# =====================================================

from sklearn.cluster import KMeans

inertia = []

for k in range(1, 11):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    kmeans.fit(X_scaled_pca)

    inertia.append(
        kmeans.inertia_
    )

# =====================================================
# Elbow Plot
# =====================================================

plt.figure(figsize=(8,5))

plt.plot(
    range(1,11),
    inertia,
    marker="o"
)

plt.xlabel("Number of Clusters (k)")
plt.ylabel("Within Cluster Sum of Squares")
plt.title("K-Means Elbow Plot")

plt.savefig(
    f"{FIG_PATH}\\kmeans_elbow_plot.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nK-Means Inertia Values")

for k, value in enumerate(inertia, start=1):
    print(k, value)
    
# =====================================================
# Final K-Means Clustering
# =====================================================

kmeans = KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(
    X_scaled_pca
)

print("\nCluster Counts")
print(
    pd.Series(clusters)
    .value_counts()
    .sort_index()
)

# =====================================================
# Cluster Membership
# =====================================================

wine_df["cluster"] = clusters

print("\nCluster Means")
print(
    wine_df
    .groupby("cluster")
    .mean(numeric_only=True)
)

# =====================================================
# Silhouette Analysis
# =====================================================

from sklearn.metrics import silhouette_score

silhouette_results = []

for k in range(2, 11):

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    clusters = kmeans.fit_predict(
        X_scaled_pca
    )

    score = silhouette_score(
        X_scaled_pca,
        clusters
    )

    silhouette_results.append({
        "k": k,
        "Silhouette Score": score
    })

silhouette_results = pd.DataFrame(
    silhouette_results
)

print("\nSilhouette Analysis")
print(silhouette_results)

best_k = silhouette_results.loc[
    silhouette_results["Silhouette Score"].idxmax()
]

print("\nBest k Based on Silhouette Score")
print(best_k)

# =====================================================
# Cluster Quality Comparison
# =====================================================

cluster_quality = (
    wine_df
    .groupby("cluster")["quality"]
    .agg(["mean", "std", "count"])
)

print("\nCluster Quality Summary")
print(cluster_quality)
cluster_summary = (
    wine_df
    .groupby("cluster")
    .mean(numeric_only=True)
    .round(2)
)

print("\nRounded Cluster Means")
print(cluster_summary)

# =====================================================
# PCA Cluster Visualisation
# =====================================================

cluster_plot = pd.DataFrame({
    "PC1": pca_scores[:, 0],
    "PC2": pca_scores[:, 1],
    "Cluster": clusters
})

plt.figure(figsize=(8,6))

sns.scatterplot(
    data=cluster_plot,
    x="PC1",
    y="PC2",
    hue="Cluster",
    palette="tab10",
    alpha=0.6
)

plt.title("K-Means Clusters in PCA Space")

plt.savefig(
    f"{FIG_PATH}\\kmeans_clusters_pca.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(
    "\nCluster Selection Interpretation:"
    "\nThe elbow method suggested approximately four clusters, "
    "while silhouette analysis favoured two clusters. Because "
    "silhouette scores were relatively low for all values of k, "
    "the clustering structure appears to be weak rather than "
    "strongly separated. The four-cluster solution was retained "
    "because it provided more informative segmentation of wine "
    "characteristics while remaining close to the elbow point."
)

print(
    "\nCluster Quality Interpretation:"
    "\nCluster 1 achieved the highest mean wine quality and "
    "also exhibited the highest average alcohol content. "
    "This is consistent with the supervised learning models, "
    "which identified alcohol as one of the most important "
    "predictors of wine quality."
)

# =====================================================
# HIERARCHICAL CLUSTERING
# =====================================================

from scipy.cluster.hierarchy import (
    linkage,
    dendrogram,
    fcluster
)

print("\n")
print("=" * 60)
print("HIERARCHICAL CLUSTERING")
print("=" * 60)

# =====================================================
# Linkage Matrix
# =====================================================

linkage_matrix = linkage(
    X_scaled_pca,
    method="ward"
)

print("\nLinkage Matrix Shape")
print(linkage_matrix.shape)

# =====================================================
# Dendrogram
# =====================================================

plt.figure(figsize=(10,6))

dendrogram(
    linkage_matrix,
    truncate_mode="level",
    p=5
)

plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Observations")
plt.ylabel("Distance")

plt.savefig(
    f"{FIG_PATH}\\hierarchical_dendrogram.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nDendrogram Saved")

# =====================================================
# Hierarchical Cluster Extraction
# =====================================================

hier_clusters = fcluster(
    linkage_matrix,
    t=4,
    criterion="maxclust"
)

print("\nNumber of Hierarchical Clusters")
print(len(np.unique(hier_clusters)))

# =====================================================
# Cluster Counts
# =====================================================

hier_cluster_counts = pd.Series(
    hier_clusters
).value_counts().sort_index()

print("\nHierarchical Cluster Counts")
print(hier_cluster_counts)

# =====================================================
# Add Clusters to Dataset
# =====================================================

wine_df["hier_cluster"] = hier_clusters

# =====================================================
# Cluster Means
# =====================================================

hier_cluster_means = (
    wine_df
    .drop(columns=["cluster"])
    .groupby("hier_cluster")
    .mean(numeric_only=True)
    .round(2)
)

print("\nHierarchical Cluster Means")
print(hier_cluster_means)

# =====================================================
# Quality Summary
# =====================================================

hier_quality = (
    wine_df
    .groupby("hier_cluster")["quality"]
    .agg(["mean", "std", "count"])
)

print("\nHierarchical Cluster Quality Summary")
print(hier_quality)

# =====================================================
# Hierarchical Silhouette Score
# =====================================================

hier_silhouette = silhouette_score(
    X_scaled_pca,
    hier_clusters
)

print("\nHierarchical Clustering Silhouette Score")
print(hier_silhouette)

# =====================================================
# Clustering Method Comparison
# =====================================================

clustering_comparison = pd.DataFrame({
    "Method": [
        "K-Means",
        "Hierarchical"
    ],
    "Clusters": [
        4,
        4
    ],
    "Silhouette Score": [
        round(0.242775, 3),
        round(hier_silhouette, 3)
    ]
})

print("\nClustering Method Comparison")
print(clustering_comparison)

print(
    "\nClustering Interpretation:"
    "\nBoth clustering methods identified similar wine "
    "segments. K-Means achieved a slightly higher silhouette "
    "score than hierarchical clustering, suggesting marginally "
    "better cluster separation. However, silhouette scores were "
    "relatively low for both methods, indicating that wine "
    "characteristics vary along continuous gradients rather than "
    "forming strongly separated groups."
)

print(
    "\nQuality Interpretation:"
    "\nThe highest-quality clusters were characterised by "
    "higher alcohol content and lower volatile acidity. This "
    "finding is consistent with the decision tree, random forest, "
    "SVM and PCA analyses, which all identified alcohol as an "
    "important characteristic associated with wine quality."
)