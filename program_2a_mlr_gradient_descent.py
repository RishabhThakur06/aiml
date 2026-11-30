# Program 2a: Multiple Linear Regression using Gradient Descent - student dataset
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

data = pd.read_excel('/content/student.xlsx')
print(data.shape)
print(data.head())

math = data['Math'].values
read = data['Reading'].values
write = data['Writing'].values

# 3D scatter plot
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(math, read, write, label='Students')
ax.set_xlabel('Math')
ax.set_ylabel('Reading')
ax.set_zlabel('Writing')
ax.legend()
plt.show()

m = len(math)
x0 = np.ones(m)
X = np.array([x0, math, read]).T
B = np.array([0, 0, 0])   # initial coefficients
Y = np.array(write)
alpha = 0.0001

def cost_function(X, Y, B):
    m = len(Y)
    J = np.sum((X.dot(B) - Y) ** 2) / (2 * m)
    return J

initial_cost = cost_function(X, Y, B)
print("Initial Cost")
print(initial_cost)

def gradient_descent(X, Y, B, alpha, iterations):
    cost_history = [0] * iterations
    m = len(Y)
    for iteration in range(iterations):
        h = X.dot(B)                      # hypothesis
        loss = h - Y                      # difference from actual
        gradient = X.T.dot(loss) / m      # gradient
        B = B - alpha * gradient          # update coefficients
        cost = cost_function(X, Y, B)
        cost_history[iteration] = cost
    return B, cost_history

newB, cost_history = gradient_descent(X, Y, B, alpha, 100000)
print("New Coefficients")
print(newB)
print("Final Cost")
print(cost_history[-1])

def rmse(Y, Y_pred):
    return np.sqrt(sum((Y - Y_pred) ** 2) / len(Y))

def r2_score(Y, Y_pred):
    mean_y = np.mean(Y)
    ss_tot = sum((Y - mean_y) ** 2)
    ss_res = sum((Y - Y_pred) ** 2)
    return 1 - (ss_res / ss_tot)

Y_pred = X.dot(newB)
# print("RMSE"); print(rmse(Y, Y_pred))
print("R2 Score")
print(r2_score(Y, Y_pred))
