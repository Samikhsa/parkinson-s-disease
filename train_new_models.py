"""
Train Logistic Regression and KNN models on the Parkinson's dataset
and save them to the model/ directory alongside existing models.
"""
import os
import joblib
import numpy as np
from ucimlrepo import fetch_ucirepo
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve
)
from sklearn.pipeline import Pipeline

# ─────────────────────────────────────────────────────────────────────────────
# 1. Load Dataset
# ─────────────────────────────────────────────────────────────────────────────
print("Loading Parkinson's dataset (UCI id=174)…")
parkinsons = fetch_ucirepo(id=174)
X = parkinsons.data.features
y = parkinsons.data.targets.values.ravel()
print(f"  Samples: {X.shape[0]}, Features: {X.shape[1]}")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Train / Test Split
# ─────────────────────────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

os.makedirs("model", exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 3. Logistic Regression (wrapped in a Pipeline with StandardScaler)
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== Logistic Regression ===")

lr_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("lr", LogisticRegression(max_iter=5000, random_state=42))
])

param_grid_lr = {
    "lr__C": [0.01, 0.1, 1, 10, 100],
    "lr__solver": ["lbfgs", "liblinear"],
    "lr__penalty": ["l2"],
}

gs_lr = GridSearchCV(
    lr_pipeline, param_grid_lr, cv=5, scoring="accuracy", verbose=1
)
gs_lr.fit(X_train, y_train)

best_lr = gs_lr.best_estimator_
print(f"Best params: {gs_lr.best_params_}")

y_pred_lr = best_lr.predict(X_test)
y_prob_lr = best_lr.predict_proba(X_test)[:, 1]

print(f"Accuracy  : {accuracy_score(y_test, y_pred_lr):.4f}")
print(f"ROC-AUC   : {roc_auc_score(y_test, y_prob_lr):.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred_lr))

joblib.dump(best_lr, "model/parkinsons_lr_model.pkl")
print("Saved -> model/parkinsons_lr_model.pkl")

# ─────────────────────────────────────────────────────────────────────────────
# 4. K-Nearest Neighbors (wrapped in a Pipeline with StandardScaler)
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== K-Nearest Neighbors ===")

knn_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier())
])

param_grid_knn = {
    "knn__n_neighbors": [3, 5, 7, 9, 11],
    "knn__weights": ["uniform", "distance"],
    "knn__metric": ["euclidean", "manhattan"],
}

gs_knn = GridSearchCV(
    knn_pipeline, param_grid_knn, cv=5, scoring="accuracy", verbose=1
)
gs_knn.fit(X_train, y_train)

best_knn = gs_knn.best_estimator_
print(f"Best params: {gs_knn.best_params_}")

y_pred_knn = best_knn.predict(X_test)
y_prob_knn = best_knn.predict_proba(X_test)[:, 1]

print(f"Accuracy  : {accuracy_score(y_test, y_pred_knn):.4f}")
print(f"ROC-AUC   : {roc_auc_score(y_test, y_prob_knn):.4f}")
print("Classification Report:")
print(classification_report(y_test, y_pred_knn))

joblib.dump(best_knn, "model/parkinsons_knn_model.pkl")
print("Saved -> model/parkinsons_knn_model.pkl")

print("\nAll new models trained and saved successfully!")
