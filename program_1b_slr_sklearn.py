# Program 1b: Simple Linear Regression (scikit-learn) - housing_prices dataset (AREA -> PRICE)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_excel("/content/housing_prices.xlsx")
print(df.head())

# Feature matrix and target vector
x = df[['AREA']].values
y = df.PRICE.values

# 80-20 split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=100)
print(x_train.shape)
print(x_test.shape)

# Train SLR model
lr_model = LinearRegression()
lr_model.fit(x_train, y_train)
print(lr_model.intercept_)  # b0
print(lr_model.coef_)       # b1

# R^2 on train and test
print("R2 Train:", r2_score(y_train, lr_model.predict(x_train)))
print("R2 Test :", r2_score(y_test, lr_model.predict(x_test)))
print("R2 Test (score method):", lr_model.score(x_test, y_test))

# Visualize
plt.scatter(x_train[:, 0], y_train, c='red')    # training points
plt.scatter(x_test[:, 0], y_test, c='blue')     # testing points
plt.plot(x_train[:, 0], lr_model.predict(x_train), c='y')  # regression line
plt.xlabel("AREA")
plt.ylabel("PRICE")
plt.title("Simple Linear Regression: Area vs Price")
plt.show()
