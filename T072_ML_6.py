import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# 1. Load Heart Disease dataset
df = pd.read_csv("heart.csv")

feature_names = [c for c in df.columns if c != "target"]
X = df[feature_names].values
y = df["target"].values

target_names = ["No Disease", "Heart Disease"]


# 2. Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# Graph 1: Raw Heart Data (Age vs Max Heart Rate)
plt.figure(figsize=(8, 5))

colors = ['#20B2AA', '#E76F51']
age_idx = feature_names.index("age")
hr_idx = feature_names.index("thalach")

for i, label in enumerate(target_names):
    plt.scatter(
        X_train[y_train == i, age_idx],
        X_train[y_train == i, hr_idx],
        label=label,
        color=colors[i],
        alpha=0.75,
        s=55,
        edgecolor='black'
    )

plt.title("Before Decision Tree: Heart Data (Age vs Max Heart Rate)")
plt.xlabel("Age (Years)")
plt.ylabel("Max Heart Rate (thalach)")
plt.legend(title="Diagnosis")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()


# 3. Compare Gini vs Entropy
criteria = ["gini", "entropy"]
criteria_accs = []

print("\n--- Decision Tree: Gini vs Entropy Comparison ---")

for crit in criteria:
    dt = DecisionTreeClassifier(criterion=crit, random_state=42)
    dt.fit(X_train, y_train)

    acc = accuracy_score(y_test, dt.predict(X_test)) * 100
    criteria_accs.append(acc)

    print(f"Criterion = {crit.capitalize():<8} -> Test Accuracy: {acc:.2f}%")


# Graph 2: Gini vs Entropy Accuracy
plt.figure(figsize=(6.5, 4.5))

bars = plt.bar(
    ["Gini", "Entropy"],
    criteria_accs,
    color=['#A78BFA', '#FCA5A5'],
    width=0.45,
    edgecolor='black'
)

for bar, acc in zip(bars, criteria_accs):
    plt.text(
        bar.get_x() + bar.get_width()/2,
        acc + 0.5,
        f"{acc:.2f}%",
        ha='center',
        fontweight='bold'
    )

plt.ylim(80, 104)
plt.title("Heart Disease: Gini vs Entropy Accuracy")
plt.xlabel("Split Criterion")
plt.ylabel("Test Accuracy (%)")
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()


# 4. Accuracy vs Max Depth
depths = [2, 3, 4, 5, 6, 8, 10]
depth_results = {c: [] for c in criteria}

for c in criteria:
    for d in depths:
        dt = DecisionTreeClassifier(
            criterion=c, max_depth=d, random_state=42
        )

        dt.fit(X_train, y_train)

        acc = accuracy_score(y_test, dt.predict(X_test)) * 100
        depth_results[c].append(acc)


# Graph 3: Accuracy Across Tree Depths
plt.figure(figsize=(8.5, 4.5))

plt.plot(
    depths, depth_results["gini"],
    marker='o', linewidth=2,
    color='#9B59B6', label='Gini'
)

plt.plot(
    depths, depth_results["entropy"],
    marker='s', linewidth=2,
    color='#20B2AA', label='Entropy'
)

plt.title("Gini vs Entropy Accuracy Across Tree Depths")
plt.xlabel("Max Tree Depth")
plt.ylabel("Test Accuracy (%)")
plt.xticks(depths)
plt.ylim(70, 103)
plt.legend(title="Criterion")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()


# 5. Train 2D Decision Tree for Boundary Visualization
best_crit = criteria[int(np.argmax(criteria_accs))]

X_train_2d = X_train[:, [age_idx, hr_idx]]
X_test_2d = X_test[:, [age_idx, hr_idx]]

dt_2d = DecisionTreeClassifier(
    criterion=best_crit, max_depth=4, random_state=42
)

dt_2d.fit(X_train_2d, y_train)

h = 0.5

x_min, x_max = X_train_2d[:, 0].min() - 2, X_train_2d[:, 0].max() + 2
y_min, y_max = X_train_2d[:, 1].min() - 5, X_train_2d[:, 1].max() + 5

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, h),
    np.arange(y_min, y_max, h)
)

Z = dt_2d.predict(
    np.c_[xx.ravel(), yy.ravel()]
).reshape(xx.shape)


# Graph 4: Decision Boundaries
plt.figure(figsize=(8, 5))

plt.contourf(
    xx, yy, Z,
    alpha=0.25,
    cmap='viridis'
)

for i, label in enumerate(target_names):
    plt.scatter(
        X_test_2d[y_test == i, 0],
        X_test_2d[y_test == i, 1],
        label=f"{label} (Test)",
        color=colors[i],
        s=65,
        edgecolor='black'
    )

plt.title(f"Decision Boundaries ({best_crit.capitalize()}, Depth=4)")
plt.xlabel("Age (Years)")
plt.ylabel("Max Heart Rate (thalach)")
plt.legend(title="Actual Diagnosis")
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.show()


# 6. Final Evaluation
best_dt = DecisionTreeClassifier(
    criterion=best_crit, random_state=42
)

best_dt.fit(X_train, y_train)
y_pred_final = best_dt.predict(X_test)

print(f"\nBest Criterion Selected: {best_crit.capitalize()}\n")

print(classification_report(
    y_test, y_pred_final, target_names=target_names
))


# Graph 5: Confusion Matrix
cm = confusion_matrix(y_test, y_pred_final)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Purples',
    xticklabels=target_names,
    yticklabels=target_names,
    linewidths=1,
    linecolor='white'
)

plt.title(f"Confusion Matrix (Heart Disease, {best_crit.capitalize()})")
plt.xlabel("Predicted Diagnosis")
plt.ylabel("Actual Diagnosis")
plt.tight_layout()
plt.show()
