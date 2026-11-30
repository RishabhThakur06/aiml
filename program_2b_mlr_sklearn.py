# Program 2b: Multiple Linear Regression (scikit-learn) - housing_prices dataset
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_excel("/content/housing_prices.xlsx")
df = df.iloc[:, [0, 1, 2, 4]]   # AREA, FLOOR, ROOMS, PRICE
print(df.head())

# Feature matrix and target vector
x = df.iloc[:, :3].values
y = df.iloc[:, 3].values
print(x[:5])
print(y[:5])

# 80-20 split
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=100)
print(x_train.shape)
print(x_test.shape)

# Train MLR model
mlr_model = LinearRegression(fit_intercept=True)
mlr_model.fit(x_train, y_train)
print(mlr_model.intercept_)
print(mlr_model.coef_)

# R^2 for train and test
print("R2 Train:", mlr_model.score(x_train, y_train))
print("R2 Test :", mlr_model.score(x_test, y_test))
