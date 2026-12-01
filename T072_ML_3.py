#IMPORT LIBRARIES

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


#LOAD DATASET

digits = load_digits()

X = digits.data
y = digits.target
images = digits.images

print("Dataset Loaded Successfully")
print("Total Samples:", X.shape[0])
print("Total Features:", X.shape[1])
print("Image Size:", images.shape[1], "x", images.shape[2])
print("Number of Classes:", len(np.unique(y)))


#SPLIT DATASET

X_train, X_test, y_train, y_test, train_idx, test_idx = train_test_split(
    X, y, np.arange(len(y)),
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))


#NORMALIZE PIXEL VALUES

X_train = X_train / 16.0
X_test = X_test / 16.0


#IMPLEMENT KNN

knn = KNeighborsClassifier(
    n_neighbors=3,
    metric='euclidean'
)

knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)


#CALCULATE ACCURACY

accuracy = accuracy_score(y_test, y_pred)

print("\nKNN CLASSIFICATION RESULTS")
print("Accuracy:", round(accuracy * 100, 2), "%")


#PREDICT FIRST 3 TEST IMAGES

print("\nPREDICTIONS FOR 3 TEST IMAGES")

for i in range(3):

    print("\nTest Image:", i + 1)
    print("Actual Digit:", y_test[i])
    print("Predicted Digit:", y_pred[i])


#VISUALIZE 3 TEST IMAGES AND THEIR
# 3 NEAREST TRAINING NEIGHBORS

fig, axes = plt.subplots(3, 4, figsize=(10, 8))

for i in range(3):

    # Get 3 nearest neighbors
    distances, indices = knn.kneighbors(
        X_test[i].reshape(1, -1),
        n_neighbors=3
    )

    # Display test image
    axes[i, 0].imshow(
        images[test_idx[i]],
        cmap='gray'
    )

    axes[i, 0].set_title(
        f"Test Image\nActual: {y_test[i]}\nPredicted: {y_pred[i]}"
    )

    axes[i, 0].axis('off')

    # Display nearest neighbors
    for j in range(3):

        neighbor_index = indices[0][j]

        original_index = train_idx[neighbor_index]

        axes[i, j + 1].imshow(
            images[original_index],
            cmap='gray'
        )

        axes[i, j + 1].set_title(
            f"Neighbor {j+1}\n"
            f"Digit: {y_train[neighbor_index]}\n"
            f"Distance: {distances[0][j]:.2f}"
        )

        axes[i, j + 1].axis('off')


plt.suptitle(
    "KNN: Nearest Neighbors for 3 Test Images",
    fontsize=14
)

plt.tight_layout()
plt.show()


#FINAL RESULT

print("\nFINAL RESULT")

print("KNN Handwritten Digit Recognition Completed Successfully.")
print("Number of Neighbors: 3")
print("Distance Metric: Euclidean")
print("Classification Accuracy:", round(accuracy * 100, 2), "%")
