import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# 1. Load Iris CSV dataset
df = pd.read_csv("Iris - Iris.csv")

feature_names = ["SepalLengthCm", "SepalWidthCm",
                 "PetalLengthCm", "PetalWidthCm"]

X = df[feature_names].values
df["Species"] = df["Species"].astype("category")
y = df["Species"].cat.codes.values
target_names = list(df["Species"].cat.categories)


# 2. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# 3. Graph 1: Before Decision Tree (Raw Data)
plt.figure(figsize=(8, 5))

colors = ['#9B59B6', '#20B2AA', '#F39C12']

for i, species in enumerate(target_names):
    plt.scatter(
        X_train[y_train == i, 2],
        X_train[y_train == i, 3],
        label=species,
        s=70,
        color=colors[i],
        edgecolor='black'
    )

plt.title("Before Decision Tree: Raw Iris Training Data")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.legend(title="Species")
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.show()


# 4. Build Entropy-Based Decision Tree
dt_entropy = DecisionTreeClassifier(
    criterion='entropy', random_state=42
)

dt_entropy.fit(X_train, y_train)
y_pred = dt_entropy.predict(X_test)

acc = accuracy_score(y_test, y_pred) * 100
print(f"\nDecision Tree (Entropy) Test Accuracy: {acc:.2f}%")


# 5. Calculate Information Gain for Root Split
def calc_entropy(labels):
    _, counts = np.unique(labels, return_counts=True)
    probs = counts / len(labels)
    return -np.sum(probs * np.log2(probs))


def calc_info_gain(feature_col, labels, threshold):
    parent_ent = calc_entropy(labels)

    left_mask = feature_col <= threshold
    right_mask = ~left_mask

    if left_mask.sum() == 0 or right_mask.sum() == 0:
        return 0.0

    n = len(labels)

    weighted_ent = (
        (left_mask.sum() / n) * calc_entropy(labels[left_mask])
        + (right_mask.sum() / n) * calc_entropy(labels[right_mask])
    )

    return parent_ent - weighted_ent


root_feat_idx = dt_entropy.tree_.feature[0]
root_thresh = dt_entropy.tree_.threshold[0]

parent_ent = calc_entropy(y_train)

root_ig = calc_info_gain(
    X_train[:, root_feat_idx], y_train, root_thresh
)

print("\n--- Root Split Information Gain Calculation ---")
print(f"Root Feature   : {feature_names[root_feat_idx]} <= {root_thresh:.3f}")
print(f"Parent Entropy : {parent_ent:.4f}")
print(f"Root Info Gain : {root_ig:.4f}\n")


# Best Information Gain for Each Feature
best_ig_per_feature = []

for i, fname in enumerate(feature_names):
    vals = np.unique(X_train[:, i])
    thresholds = (vals[:-1] + vals[1:]) / 2.0

    best_ig = max(
        calc_info_gain(X_train[:, i], y_train, t)
        for t in thresholds
    )

    best_ig_per_feature.append(best_ig)
    print(f"Best Info Gain ({fname:<13}): {best_ig:.4f}")


# Graph 2: Information Gain Bar Chart
plt.figure(figsize=(8, 4.5))

ig_colors = ['#A78BFA', '#67E8F9', '#FCA5A5', '#86EFAC']

bars = plt.bar(
    feature_names,
    best_ig_per_feature,
    color=ig_colors,
    width=0.5,
    edgecolor='black'
)

for bar, ig in zip(bars, best_ig_per_feature):
    plt.text(
        bar.get_x() + bar.get_width()/2,
        ig + 0.02,
        f"{ig:.3f}",
        ha='center',
        fontweight='bold'
    )

plt.ylim(0, 1.15)
plt.title("Information Gain by Feature")
plt.xlabel("Features")
plt.ylabel("Information Gain")
plt.grid(axis='y', linestyle='--', alpha=0.4)
plt.tight_layout()
plt.show()


# 6. Graph 3: Plot Entropy Decision Tree
plt.figure(figsize=(16, 9))

plot_tree(
    dt_entropy,
    feature_names=feature_names,
    class_names=target_names,
    filled=True,
    rounded=True,
    fontsize=10,
    impurity=True
)

plt.title("Entropy-Based Decision Tree - Iris")
plt.tight_layout()
plt.show()


# 7. Train 2D Decision Tree for Boundary Visualization
X_train_2d = X_train[:, [2, 3]]
X_test_2d = X_test[:, [2, 3]]

dt_2d = DecisionTreeClassifier(
    criterion='entropy', random_state=42
)

dt_2d.fit(X_train_2d, y_train)

h = 0.02

x_min, x_max = X_train_2d[:, 0].min() - 0.5, X_train_2d[:, 0].max() + 0.5
y_min, y_max = X_train_2d[:, 1].min() - 0.5, X_train_2d[:, 1].max() + 0.5

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, h),
    np.arange(y_min, y_max, h)
)

Z = dt_2d.predict(
    np.c_[xx.ravel(), yy.ravel()]
).reshape(xx.shape)


# Graph 4: Decision Boundaries and Test Points
plt.figure(figsize=(8, 5))

plt.contourf(
    xx, yy, Z,
    alpha=0.35,
    cmap='viridis'
)

for i, species in enumerate(target_names):
    plt.scatter(
        X_test_2d[y_test == i, 0],
        X_test_2d[y_test == i, 1],
        label=f"{species} (Test)",
        s=70,
        color=colors[i],
        edgecolor='black'
    )

plt.title("Decision Boundaries - Iris Classification")
plt.xlabel("Petal Length (cm)")
plt.ylabel("Petal Width (cm)")
plt.legend(title="Actual Species")
plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout()
plt.show()


# 8. Classification Report
print("\n--- Classification Report (Decision Tree, Entropy) ---")

print(classification_report(
    y_test, y_pred, target_names=target_names
))


# Graph 5: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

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

plt.title("Confusion Matrix - Decision Tree (Entropy)")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.tight_layout()
plt.show()
