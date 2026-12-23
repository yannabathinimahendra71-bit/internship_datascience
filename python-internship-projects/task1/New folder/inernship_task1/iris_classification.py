
# ==========================================
# TASK 1: IRIS FLOWER CLASSIFICATION
# Machine Learning Internship Project
# ==========================================

# 1. Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# 2. Load the Iris dataset
iris = load_iris()

# Convert dataset into a DataFrame
df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["species"] = iris.target
df["species_name"] = df["species"].map(
    dict(enumerate(iris.target_names))
)

print("\n===== IRIS FLOWER DATASET =====")
print(df.head())

# 3. Display dataset information
print("\n===== DATASET INFORMATION =====")
print("Total rows:", df.shape[0])
print("Total columns:", df.shape[1])
print("\nMissing values:")
print(df.isnull().sum())

print("\nFlower species:")
print(df["species_name"].value_counts())

# 4. Separate input and output
X = df[iris.feature_names]
y = df["species"]

# 5. Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# 6. Create and train Machine Learning model
model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=5)
)

model.fit(X_train, y_train)

print("\nModel training completed successfully!")

# 7. Make predictions
y_pred = model.predict(X_test)

# 8. Calculate model accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\n===== MODEL ACCURACY =====")
print(f"Accuracy: {accuracy * 100:.2f}%")

# 9. Classification report
print("\n===== CLASSIFICATION REPORT =====")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    )
)

# 10. Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=iris.target_names,
    yticklabels=iris.target_names
)

plt.title("Iris Flower Classification - Confusion Matrix")
plt.xlabel("Predicted Species")
plt.ylabel("Actual Species")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# 11. Visualize flower measurements
plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="petal length (cm)",
    y="petal width (cm)",
    hue="species_name",
    s=80
)

plt.title("Iris Flower Species Visualization")
plt.tight_layout()
plt.savefig("iris_visualization.png")
plt.show()

# 12. Test with a new flower
sample = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(sample)

print("\n===== NEW FLOWER PREDICTION =====")
print("Flower measurements:", sample[0])
print("Predicted flower species:",
      iris.target_names[prediction[0]])

print("\n===== PROJECT COMPLETED SUCCESSFULLY =====")
