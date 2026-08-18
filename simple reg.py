import csv
import numpy as np
import matplotlib.pyplot as plt
x = []
y = []
with open("simple reg.csv", "r") as file:
    reader = csv.reader(file)
    next(reader)  
    for row in reader:
        x.append(float(row[0]))
        y.append(float(row[1]))
x = np.array(x)
y = np.array(y)
x_mean = np.mean(x)
y_mean = np.mean(y)
a1 = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean) ** 2)
a0 = y_mean - a1 * x_mean
print("Intercept (a0):", a0)
print("Slope (a1):", a1)
print("\nRegression Equation:")
print(f"y = {a0:.2f} + {a1:.2f}x")
y_pred = a0 + a1 * x
print("\nPredicted Values:")
for i in range(len(x)):
    print(f"x={x[i]}, actual={y[i]}, predicted={y_pred[i]:.2f}")
mse = np.mean((y - y_pred) ** 2)
print("\nMean Squared Error (MSE):", mse)
plt.figure(figsize=(8, 5))
plt.scatter(x, y, color="blue", label="Actual Data")
plt.plot(x, y_pred, color="red", linewidth=2, label="Regression Line")
plt.xlabel("X")
plt.ylabel("Y")
plt.title("Simple Linear Regression")
plt.legend()
plt.grid(True)
plt.show()
