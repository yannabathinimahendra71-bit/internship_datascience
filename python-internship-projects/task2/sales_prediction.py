
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Create sample sales dataset
data = {
    "TV": [230, 44, 17, 151, 180, 8, 57, 120, 200, 90,
           75, 160, 210, 30, 140, 190, 50, 110, 220, 100],
    "Radio": [37, 39, 45, 41, 10, 2, 30, 25, 15, 20,
              35, 12, 18, 40, 22, 8, 28, 32, 14, 26],
    "Newspaper": [69, 45, 69, 58, 20, 17, 25, 30, 40, 35,
                  15, 50, 28, 60, 32, 18, 42, 22, 55, 38],
    "Sales": [22, 10, 8, 18, 13, 3, 11, 14, 17, 12,
              13, 15, 19, 9, 15, 14, 11, 14, 20, 13]
}

df = pd.DataFrame(data)

# 2. Save dataset
df.to_csv("sales_data.csv", index=False)

print("SALES DATASET")
print(df.head())

# 3. Separate input and output
X = df[["TV", "Radio", "Newspaper"]]
y = df["Sales"]

# 4. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Predict sales
predictions = model.predict(X_test)

# 7. Evaluate the model
print("\nMODEL RESULTS")
print("Mean Absolute Error:", mean_absolute_error(y_test, predictions))
print("Mean Squared Error:", mean_squared_error(y_test, predictions))
print("R2 Score:", r2_score(y_test, predictions))

# 8. Compare actual and predicted sales
results = pd.DataFrame({
    "Actual Sales": y_test.values,
    "Predicted Sales": predictions
})

print("\nACTUAL VS PREDICTED SALES")
print(results)

results.to_csv("sales_predictions.csv", index=False)

# 9. Draw actual vs predicted graph
plt.figure(figsize=(8, 5))
plt.scatter(y_test, predictions)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales")
plt.savefig("sales_prediction_graph.png")
plt.show()

# 10. Draw advertising impact graph
plt.figure(figsize=(8, 5))
plt.bar(X.columns, model.coef_)
plt.xlabel("Advertising Platform")
plt.ylabel("Impact on Sales")
plt.title("Advertising Impact on Sales")
plt.savefig("advertising_impact.png")
plt.show()

# 11. Predict sales for new advertising budget
new_data = pd.DataFrame({
    "TV": [150],
    "Radio": [30],
    "Newspaper": [25]
})

new_prediction = model.predict(new_data)

print("\nNEW SALES PREDICTION")
print("Predicted Sales:", round(new_prediction[0], 2))

print("\nPROJECT COMPLETED SUCCESSFULLY!")
