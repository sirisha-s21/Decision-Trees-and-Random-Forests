"""
Decision Trees & Random Forests - reproducible script
Saves outputs to output/ folder.
Requires: scikit-learn, pandas, matplotlib, graphviz (optional)
Run: python src/main.py
"""
import os
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_graphviz, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import numpy as np
import pickle

os.makedirs("output", exist_ok=True)

# 1. Load dataset
df = pd.read_csv("dataset/iris.csv")
X = df.drop(columns=["target"])
y = df["target"]

# 2. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Decision Tree classifier with limited depth to control overfitting
dt = DecisionTreeClassifier(random_state=42, max_depth=3)  # try max_depth=None to see overfitting
dt.fit(X_train, y_train)
y_pred = dt.predict(X_test)

acc_dt = accuracy_score(y_test, y_pred)
report_dt = classification_report(y_test, y_pred)
cm_dt = confusion_matrix(y_test, y_pred)

with open("output/metrics_decision_tree.txt", "w") as f:
    f.write(f"Decision Tree accuracy: {acc_dt:.4f}\n\n")
    f.write("Classification report:\n")
    f.write(report_dt)
    f.write("\nConfusion matrix:\n")
    f.write(str(cm_dt))

# Save sklearn tree plot (matplotlib)
plt.figure(figsize=(10,6))
plot_tree(dt, feature_names=list(X.columns), class_names=[str(c) for c in sorted(y.unique())], filled=False)
plt.title("Decision Tree (max_depth=3)")
plt.tight_layout()
plt.savefig("output/tree_plot.png")
plt.close()

# Export dot file for Graphviz (optional)
try:
    export_graphviz(dt, out_file="output/tree.dot", feature_names=list(X.columns), class_names=[str(c) for c in sorted(y.unique())], rounded=True, filled=False)
except Exception as e:
    with open("output/tree_dot_error.txt", "w") as f:
        f.write(str(e))

# 4. Analyze overfitting by training deeper tree and comparing train vs test accuracy
dt_deep = DecisionTreeClassifier(random_state=42, max_depth=None)
dt_deep.fit(X_train, y_train)
acc_deep_train = accuracy_score(y_train, dt_deep.predict(X_train))
acc_deep_test = accuracy_score(y_test, dt_deep.predict(X_test))

with open("output/overfitting_analysis.txt", "w") as f:
    f.write("Deep Decision Tree overfitting analysis\n")
    f.write(f"Train accuracy (deep tree): {acc_deep_train:.4f}\n")
    f.write(f"Test accuracy (deep tree): {acc_deep_test:.4f}\n")
    f.write("\nObservation: If train >> test, the deep tree is overfitting.\n")

# 5. Random Forest training and comparison
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
acc_rf = accuracy_score(y_test, y_pred_rf)
report_rf = classification_report(y_test, y_pred_rf)
cm_rf = confusion_matrix(y_test, y_pred_rf)

with open("output/metrics_random_forest.txt", "w") as f:
    f.write(f"Random Forest accuracy: {acc_rf:.4f}\n\n")
    f.write("Classification report:\n")
    f.write(report_rf)
    f.write("\nConfusion matrix:\n")
    f.write(str(cm_rf))

# 6. Feature importances from both models
fi_dt = dt.feature_importances_
fi_rf = rf.feature_importances_
features = list(X.columns)

with open("output/feature_importances.txt", "w") as f:
    f.write("Feature importances (Decision Tree):\n")
    for name, val in zip(features, fi_dt):
        f.write(f"{name}: {val:.6f}\n")
    f.write("\nFeature importances (Random Forest):\n")
    for name, val in zip(features, fi_rf):
        f.write(f"{name}: {val:.6f}\n")

# Plot feature importances (Random Forest)
plt.figure(figsize=(8,5))
indices = np.argsort(fi_rf)[::-1]
plt.bar(range(len(fi_rf)), fi_rf[indices])
plt.xticks(range(len(fi_rf)), [features[i] for i in indices], rotation=45, ha="right")
plt.title("Feature importances (Random Forest)")
plt.tight_layout()
plt.savefig("output/feature_importances_rf.png")
plt.close()

# 7. Cross-validation evaluation (Stratified K-Fold)
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_dt = cross_val_score(DecisionTreeClassifier(random_state=42, max_depth=3), X, y, cv=skf)
cv_rf = cross_val_score(RandomForestClassifier(n_estimators=100, random_state=42), X, y, cv=skf)

with open("output/cross_validation.txt", "w") as f:
    f.write("5-fold Stratified CV results\n\n")
    f.write(f"Decision Tree (max_depth=3) CV accuracies: {cv_dt}\n")
    f.write(f"Decision Tree mean accuracy: {cv_dt.mean():.4f} +/- {cv_dt.std():.4f}\n\n")
    f.write(f"Random Forest (n_estimators=100) CV accuracies: {cv_rf}\n")
    f.write(f"Random Forest mean accuracy: {cv_rf.mean():.4f} +/- {cv_rf.std():.4f}\n")

# 8. Save models
with open("output/decision_tree_model.pkl", "wb") as f:
    pickle.dump(dt, f)
with open("output/random_forest_model.pkl", "wb") as f:
    pickle.dump(rf, f)

print("Script finished. Outputs saved to output/ folder.")
