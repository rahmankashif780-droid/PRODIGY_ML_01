import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Load the training dataset
data = pd.read_csv("train.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)

# Select input features
X = data[["GrLivArea", "BedroomAbvGr", "FullBath"]]

# Select target variable
y = data["SalePrice"]


# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# Create the Linear Regression model
model = LinearRegression()


# Train the model
model.fit(X_train, y_train)

print("Model trained successfully!")


# Make predictions on the test data
y_pred = model.predict(X_test)


# Calculate evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("----------------------------")
print("Mean Absolute Error:", mae)
print("Root Mean Squared Error:", rmse)
print("R2 Score:", r2)


# Display model coefficients
print("\nLinear Regression Equation")
print("----------------------------")
print("Intercept:", model.intercept_)

print("GrLivArea coefficient:", model.coef_[0])
print("BedroomAbvGr coefficient:", model.coef_[1])
print("FullBath coefficient:", model.coef_[2])

print("\nHouse Price Prediction")
print("----------------------------")

square_feet = float(input("Enter square footage: "))
bedrooms = int(input("Enter number of bedrooms: "))
bathrooms = int(input("Enter number of bathrooms: "))

new_house = pd.DataFrame({
    "GrLivArea": [square_feet],
    "BedroomAbvGr": [bedrooms],
    "FullBath": [bathrooms]
})

predicted_price = model.predict(new_house)[0]

print("\nPredicted House Price: ${:,.2f}".format(predicted_price))

# Plot actual vs predicted prices
plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")
plt.title("Actual vs Predicted House Prices")

# Perfect prediction line
min_price = min(y_test.min(), y_pred.min())
max_price = max(y_test.max(), y_pred.max())

plt.plot(
    [min_price, max_price],
    [min_price, max_price],
    linestyle="--"
)

plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.show()


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==========================================
# 1. LOAD DATASET
# ==========================================

data = pd.read_csv("train.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)


# ==========================================
# 2. SELECT FEATURES AND TARGET
# ==========================================

# Features:
# GrLivArea      = Above-ground living area in square feet
# BedroomAbvGr   = Number of bedrooms
# FullBath       = Number of full bathrooms

X = data[["GrLivArea", "BedroomAbvGr", "FullBath"]]

# Target:
# SalePrice = House selling price
y = data["SalePrice"]


# ==========================================
# 3. SPLIT DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 4. CREATE MODEL
# ==========================================

model = LinearRegression()


# ==========================================
# 5. TRAIN MODEL
# ==========================================

model.fit(X_train, y_train)

print("\nModel trained successfully!")


# ==========================================
# 6. MAKE PREDICTIONS
# ==========================================

y_pred = model.predict(X_test)


# ==========================================
# 7. EVALUATE MODEL
# ==========================================

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(
    mean_squared_error(y_test, y_pred)
)

r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation")
print("----------------------------")
print("Mean Absolute Error:", round(mae, 2))
print("Root Mean Squared Error:", round(rmse, 2))
print("R2 Score:", round(r2, 4))


# ==========================================
# 8. DISPLAY MODEL COEFFICIENTS
# ==========================================

print("\nLinear Regression Equation")
print("----------------------------")

print("Intercept:", round(model.intercept_, 2))

print("GrLivArea coefficient:",
      round(model.coef_[0], 2))

print("BedroomAbvGr coefficient:",
      round(model.coef_[1], 2))

print("FullBath coefficient:",
      round(model.coef_[2], 2))


# ==========================================
# 9. USER HOUSE PRICE PREDICTION
# ==========================================

print("\nHouse Price Prediction")
print("----------------------------")

square_feet = float(
    input("Enter square footage: ")
)

bedrooms = int(
    input("Enter number of bedrooms: ")
)

bathrooms = int(
    input("Enter number of bathrooms: ")
)


new_house = pd.DataFrame({
    "GrLivArea": [square_feet],
    "BedroomAbvGr": [bedrooms],
    "FullBath": [bathrooms]
})


predicted_price = model.predict(new_house)[0]


print("\nPredicted House Price: ${:,.2f}".format(
    predicted_price
))


# ==========================================
# 10. ACTUAL VS PREDICTED GRAPH
# ==========================================

plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred)

plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")

plt.title(
    "Actual vs Predicted House Prices"
)


# Perfect prediction line

min_price = min(
    y_test.min(),
    y_pred.min()
)

max_price = max(
    y_test.max(),
    y_pred.max()
)

plt.plot(
    [min_price, max_price],
    [min_price, max_price],
    linestyle="--"
)


plt.tight_layout()

plt.savefig(
    "actual_vs_predicted.png"
)

plt.show()