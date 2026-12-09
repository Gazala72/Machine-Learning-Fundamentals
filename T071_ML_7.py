import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report
)
print("Practical: Classification Metrics + Cross-Validation")
print("-" * 55)

# STEP 1: Load the patient dataset
print("\nSTEP 1: Loading Breast Cancer Dataset")

df = pd.read_csv("data.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# STEP 2: Prepare the data
print("\nSTEP 2: Preparing the Dataset")

# Remove unnecessary columns
df = df.drop(columns=["id", "Unnamed: 32"], errors="ignore")

# M = Malignant, B = Benign
# Malignant = 1, Benign = 0
df["diagnosis"] = df["diagnosis"].map({"M": 1, "B": 0})

# Separate features and target
X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

print("\nDiagnosis Distribution:")
print(y.value_counts())

# STEP 3: Visualize the diagnosis distribution
plt.figure(figsize=(6, 4))
sns.countplot(x=y)
plt.title("Breast Cancer Diagnosis Distribution")
plt.xlabel("Diagnosis (0 = Benign, 1 = Malignant)")
plt.ylabel("Number of Patients")
plt.show()

# STEP 4: Split the dataset
print("\nSTEP 3: Splitting the Dataset")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Records:", X_train.shape[0])
print("Testing Records :", X_test.shape[0])

# STEP 5: Create KNN model with feature scaling
print("\nSTEP 4: Training KNN Classifier")

model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5))
])

model.fit(X_train, y_train)

# Predict test data
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("KNN Model Training Completed!")

# STEP 6: Calculate classification metrics
print("\nSTEP 5: Classification Metrics")

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)

print("Accuracy  :", round(accuracy, 4))
print("Precision :", round(precision, 4))
print("Recall    :", round(recall, 4))
print("F1-Score  :", round(f1, 4))
print("ROC-AUC   :", round(auc, 4))

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=["Benign", "Malignant"]
))

# STEP 7: Confusion Matrix
print("\nSTEP 6: Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Benign", "Malignant"],
    yticklabels=["Benign", "Malignant"]
)

plt.title("KNN Confusion Matrix")
plt.xlabel("Predicted Diagnosis")
plt.ylabel("Actual Diagnosis")
plt.show()

# STEP 8: ROC Curve
print("\nSTEP 7: ROC-AUC Curve")

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(6, 4))
plt.plot(
    fpr, tpr,
    label=f"KNN (AUC = {auc:.3f})"
)

plt.plot([0, 1], [0, 1], "k--", label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC-AUC Curve")
plt.legend()
plt.grid()
plt.show()

# STEP 9: 5-Fold Cross-Validation
print("\nSTEP 8: 5-Fold Cross-Validation")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

cv_results = cross_validate(
    model,
    X, y,
    cv=cv,
    scoring=scoring
)

print("\n5-Fold Cross-Validation Results:")

for metric in scoring:
    scores = cv_results["test_" + metric]

    print(
        metric.upper(), ":",
        np.round(scores, 4)
    )

    print(
        "Average", metric.upper(), ":",
        round(scores.mean(), 4)
    )

# STEP 10: Visualize Cross-Validation Accuracy
cv_accuracy = cv_results["test_accuracy"]

plt.figure(figsize=(7, 4))
plt.bar(
    ["Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5"],
    cv_accuracy
)

plt.axhline(
    cv_accuracy.mean(),
    linestyle="--",
    label=f"Average = {cv_accuracy.mean():.3f}"
)

plt.title("5-Fold Cross-Validation Accuracy")
plt.xlabel("Cross-Validation Folds")
plt.ylabel("Accuracy")
plt.ylim(0, 1.05)
plt.legend()
plt.show()

# STEP 11: Final Metric Comparison
metrics = {
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1-Score": f1,
    "ROC-AUC": auc
}

plt.figure(figsize=(8, 4))
plt.bar(metrics.keys(), metrics.values())

plt.title("KNN Classification Performance")
plt.ylabel("Score")
plt.ylim(0, 1.05)
plt.xticks(rotation=15)
plt.show()


