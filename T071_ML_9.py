import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


# STEP 1: Load Iris Dataset
print("\nSTEP 1: Loading Iris Dataset")

df = pd.read_csv("Iris - Iris.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# STEP 2: Prepare the dataset
print("\nSTEP 2: Preparing Dataset")

# Remove unnecessary Id column
df = df.drop(columns=["Id"], errors="ignore")

# Separate input and output
X = df.drop("Species", axis=1)
y = df["Species"]

print("\nSpecies Distribution:")
print(y.value_counts())

# STEP 3: Visualize species distribution
plt.figure(figsize=(7, 4))

sns.countplot(x="Species", data=df)

plt.title("Distribution of Iris Flower Species")
plt.xlabel("Flower Species")
plt.ylabel("Number of Flowers")
plt.xticks(rotation=15)
plt.show()

# STEP 4: Split dataset
print("\nSTEP 3: Splitting Dataset")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# STEP 5: Train KNN with K=1 and K=30
print("\nSTEP 4: Training KNN Models")

results = {}

for k in [1, 30]:

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k))
    ])

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)

    results[k] = [train_acc, test_acc]

    print("\nK Value:", k)
    print("Training Accuracy:", round(train_acc, 4))
    print("Testing Accuracy :", round(test_acc, 4))

# STEP 6: Find optimal K using 5-Fold CV
print("\nSTEP 5: Finding Optimal K")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

k_range = range(1, 31)
cv_scores = []

for k in k_range:

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k))
    ])

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy"
    )

    cv_scores.append(scores.mean())

    print(
        "K =", k,
        "CV Accuracy =", round(scores.mean(), 4)
    )

# Select the K with highest CV accuracy
# If tied, select the smaller K
best_k = max(
    k_range,
    key=lambda k: (cv_scores[k - 1], -k)
)

print("\nOptimal K Value:", best_k)
print("Best CV Accuracy:", round(max(cv_scores), 4))

# STEP 7: Train optimal KNN model
print("\nSTEP 6: Training Optimal KNN Model")

optimal_model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=best_k))
])

optimal_model.fit(X_train, y_train)

optimal_train = accuracy_score(
    y_train,
    optimal_model.predict(X_train)
)

optimal_test = accuracy_score(
    y_test,
    optimal_model.predict(X_test)
)

results[best_k] = [optimal_train, optimal_test]

print("Optimal K:", best_k)
print("Training Accuracy:", round(optimal_train, 4))
print("Testing Accuracy :", round(optimal_test, 4))

# STEP 8: Compare three models
print("\nSTEP 7: Comparing KNN Models")

labels = [
    "K=1\nHigh Variance",
    "K=30\nHigh Bias",
    "Optimal K=" + str(best_k)
]

train_values = [
    results[1][0],
    results[30][0],
    optimal_train
]

test_values = [
    results[1][1],
    results[30][1],
    optimal_test
]

x = np.arange(len(labels))
width = 0.35

plt.figure(figsize=(9, 5))

plt.bar(
    x - width/2,
    train_values,
    width,
    label="Training Accuracy"
)

plt.bar(
    x + width/2,
    test_values,
    width,
    label="Testing Accuracy"
)

plt.xticks(x, labels)
plt.ylabel("Accuracy")
plt.title("Bias-Variance Tradeoff using KNN")
plt.ylim(0, 1.1)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.show()

# STEP 9: Plot Cross-Validation Accuracy
plt.figure(figsize=(9, 5))

plt.plot(
    list(k_range),
    cv_scores,
    marker="o",
    label="5-Fold CV Accuracy"
)

plt.axvline(
    best_k,
    linestyle="--",
    label="Optimal K = " + str(best_k)
)

plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Cross-Validation Accuracy")
plt.title("Finding Optimal K using Cross-Validation")
plt.legend()
plt.grid()
plt.show()

# STEP 10: Plot Training and Testing Accuracy
train_curve = []
test_curve = []

for k in k_range:

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k))
    ])

    model.fit(X_train, y_train)

    train_curve.append(
        accuracy_score(y_train, model.predict(X_train))
    )

    test_curve.append(
        accuracy_score(y_test, model.predict(X_test))
    )

plt.figure(figsize=(9, 5))

plt.plot(
    list(k_range),
    train_curve,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    list(k_range),
    test_curve,
    marker="s",
    label="Testing Accuracy"
)

plt.axvline(
    best_k,
    linestyle="--",
    label="Optimal K"
)

plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Accuracy")
plt.title("Training vs Testing Accuracy for Different K Values")
plt.legend()
plt.grid()
plt.show()
