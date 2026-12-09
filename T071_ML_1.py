#Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

#Load Dataset
df = pd.read_csv("Iris - Iris.csv")

print("First 5 records:")
print(df.head())


#Separate Features and Target
X = df[['SepalLengthCm',
        'SepalWidthCm',
        'PetalLengthCm',
        'PetalWidthCm']]

y = df['Species']


#Split Dataset (80% Training, 20% Testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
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


#Manual Euclidean Distance Calculation
#Calculate distances for first 5 test samples

print("\nMANUAL EUCLIDEAN DISTANCES")

for i in range(5):

    distances = []

    for j in range(len(X_train)):

        # Euclidean distance formula
        d = np.sqrt(np.sum((X_test[i] - X_train[j]) ** 2))

        distances.append(d)

    # Find 7 nearest neighbors
    nearest = np.argsort(distances)[:7]

    print("\nTest Sample:", i + 1)
    print("Actual Species:", y_test.iloc[i])

    for index in nearest:
        print(
            "Distance:", round(distances[index], 4),
            "| Species:", y_train.iloc[index]
        )


#Implement KNN for K = 3, 5, 7
k_values = [3, 5, 7]
accuracies = []

print("\nKNN CLASSIFICATION RESULTS")

for k in k_values:

    knn = KNeighborsClassifier(
        n_neighbors=k,
        metric='euclidean'
    )

    knn.fit(X_train, y_train)

    y_pred = knn.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred) * 100

    accuracies.append(accuracy)

    print("\nK =", k)
    print("Accuracy =", round(accuracy, 2), "%")


#Accuracy Comparison
results = pd.DataFrame({
    'K Value': k_values,
    'Accuracy (%)': accuracies
})

print("\nACCURACY COMPARISON")
print(results.to_string(index=False))

best_k = k_values[np.argmax(accuracies)]

print("\nBest K Value:", best_k)


# 9. Visualization - Accuracy Graph

plt.figure(figsize=(7, 5))

plt.plot(k_values, accuracies, marker='o')

plt.xlabel("K Value")
plt.ylabel("Accuracy (%)")
plt.title("KNN Accuracy Comparison")

plt.xticks(k_values)
plt.grid(True)

plt.show()


#Conclusion
print("\nCONCLUSION")

print("KNN classification completed successfully.")

for k, acc in zip(k_values, accuracies):
    print(f"K = {k}: Accuracy = {acc:.2f}%")

print("Best K =", best_k)
print("Highest Accuracy =", round(max(accuracies), 2), "%")
