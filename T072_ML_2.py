#Import Libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


#Load Dataset
df = pd.read_csv("data.csv")

print("Dataset Loaded Successfully")
print(df.head())

print("\nDataset Shape:", df.shape)
print("\nMissing Values:")
print(df.isnull().sum())


# Preprocessing

# Remove unnecessary columns
df = df.drop(columns=['id', 'Unnamed: 32'], errors='ignore')

# Separate input and output
X = df.drop('diagnosis', axis=1)
y = df['diagnosis']

print("\nFeatures:", X.shape)
print("Target Classes:")
print(y.value_counts())


#Split Dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


#Feature Scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


#KNN WITH DIFFERENT DISTANCE METRICS

metrics = ['euclidean', 'manhattan', 'minkowski']

accuracies = []

print("\nKNN CLASSIFICATION RESULTS")

for metric in metrics:

    knn = KNeighborsClassifier(
        n_neighbors=5,
        metric=metric,
        p=3 if metric == 'minkowski' else 2
    )

    knn.fit(X_train, y_train)

    y_pred = knn.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred) * 100

    accuracies.append(accuracy)

    print("\nDistance Metric:", metric)
    print("Accuracy:", round(accuracy, 2), "%")


#Accuracy Comparison Table

results = pd.DataFrame({
    'Distance Metric': metrics,
    'Accuracy (%)': accuracies
})

print("\nACCURACY COMPARISON")
print(results.to_string(index=False))

best_metric = metrics[np.argmax(accuracies)]

print("\nBest Distance Metric:", best_metric)
print("Highest Accuracy:", round(max(accuracies), 2), "%")


#Visualization

plt.figure(figsize=(8, 5))

plt.bar(metrics, accuracies)

plt.xlabel("Distance Metrics")
plt.ylabel("Accuracy (%)")
plt.title("KNN Accuracy Comparison - Breast Cancer Dataset")

plt.ylim(0, 105)
plt.grid(axis='y', alpha=0.3)

for i, value in enumerate(accuracies):
    plt.text(i, value + 1, f"{value:.2f}%", ha='center')

plt.show()


#Final Conclusion

print("\nFINAL CONCLUSION")

print("KNN classification completed successfully.")

for metric, accuracy in zip(metrics, accuracies):
    print(f"{metric}: {accuracy:.2f}%")

print("\nBest Distance Metric:", best_metric)

print("The KNN algorithm classified tumors as")
print("Benign (B) or Malignant (M).")
