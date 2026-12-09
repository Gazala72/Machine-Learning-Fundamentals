import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# STEP 1: Load Titanic Dataset
print("\nSTEP 1: Loading Titanic Dataset")

df = pd.read_csv("titanic.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# STEP 2: Understand the dataset
print("\nSTEP 2: Checking Missing Values")

print(df.isnull().sum())

print("\nSurvival Distribution:")
print(df["Survived"].value_counts())

# STEP 3: Visualize survival distribution
plt.figure(figsize=(6, 4))

sns.countplot(x="Survived", data=df)

plt.title("Titanic Survival Distribution")
plt.xlabel("0 = Not Survived, 1 = Survived")
plt.ylabel("Number of Passengers")
plt.show()

# STEP 4: Select useful features
# Remove unnecessary columns like Name, Ticket, Cabin and PassengerId

X = df[
    ["Pclass", "Sex", "Age", "SibSp",
     "Parch", "Fare", "Embarked"]
]

y = df["Survived"]

# Separate numerical and categorical columns
num_features = [
    "Pclass", "Age", "SibSp", "Parch", "Fare"
]

cat_features = ["Sex", "Embarked"]

# Handle missing values and convert categories
preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), num_features),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), cat_features)
])

# STEP 5: Split the dataset
print("\nSTEP 3: Splitting the Dataset")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# STEP 6: Train Underfitting and Overfitting models
print("\nSTEP 4: Training Decision Tree Models")

results = {}

for depth in [1, 10]:

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("tree", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)

    results[depth] = [train_acc, test_acc]

    print("\nMaximum Depth:", depth)
    print("Training Accuracy:", round(train_acc, 4))
    print("Testing Accuracy:", round(test_acc, 4))

# STEP 7: Find optimal depth using 5-Fold CV
print("\nSTEP 5: Finding Optimal Tree Depth")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

depth_range = range(1, 16)
cv_scores = []

for depth in depth_range:

    model = Pipeline([
        ("preprocessing", preprocessor),
        ("tree", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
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
        "Depth:", depth,
        "CV Accuracy:", round(scores.mean(), 4)
    )

# Select the shallowest depth with the highest CV score
best_depth = max(
    depth_range,
    key=lambda d: (cv_scores[d - 1], -d)
)

print("\nOptimal Depth:", best_depth)
print("Best CV Accuracy:", round(max(cv_scores), 4))

# STEP 8: Train optimal model
print("\nSTEP 6: Training Optimal Decision Tree")

optimal_model = Pipeline([
    ("preprocessing", preprocessor),
    ("tree", DecisionTreeClassifier(
        max_depth=best_depth,
        random_state=42
    ))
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

results[best_depth] = [optimal_train, optimal_test]

print("Optimal Depth:", best_depth)
print("Training Accuracy:", round(optimal_train, 4))
print("Testing Accuracy:", round(optimal_test, 4))

# STEP 9: Compare Training and Testing Accuracy
print("\nSTEP 7: Accuracy Comparison")

labels = [
    "Underfitting\nDepth 1",
    "Overfitting\nDepth 10",
    "Optimal\nDepth " + str(best_depth)
]

train_values = [
    results[1][0],
    results[10][0],
    optimal_train
]

test_values = [
    results[1][1],
    results[10][1],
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
plt.title("Underfitting vs Overfitting vs Optimal Model")
plt.ylim(0, 1.05)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.show()

# STEP 10: Plot Cross-Validation Accuracy
plt.figure(figsize=(8, 4))

plt.plot(
    list(depth_range),
    cv_scores,
    marker="o"
)

plt.axvline(
    best_depth,
    linestyle="--",
    label="Optimal Depth"
)

plt.xlabel("Maximum Tree Depth")
plt.ylabel("5-Fold CV Accuracy")
plt.title("Finding Optimal Decision Tree Depth")
plt.legend()
plt.grid()
plt.show()

