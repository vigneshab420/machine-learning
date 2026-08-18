import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

data = pd.DataFrame({
    'Age':[24,29,33,37,42,47,51,56,40,35],
    'BMI':[20,22,24,27,29,31,33,35,28,26],
    'BloodPressure':[112,120,125,130,138,143,149,154,135,127],
    'Cholesterol':[168,180,188,198,212,222,232,242,208,192],
    'Disease':[0,0,0,0,1,1,1,1,1,0]
})

X = data[['Age','BMI','BloodPressure','Cholesterol']]
Y = data['Disease']

X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.3, random_state=42)

model = LogisticRegression()
model.fit(X_train, Y_train)

prediction = model.predict(X_test)

print("Actual Values :", Y_test.values)
print("Predicted Values :", prediction)
print("Accuracy :", accuracy_score(Y_test, prediction))

print("\nIntercept (b0):")
print(model.intercept_)

print("\nCoefficients (Age, BMI, BloodPressure, Cholesterol):")
print(model.coef_)

plt.scatter(data["Age"], data["Disease"])
plt.xlabel("Age")
plt.ylabel("Disease")
plt.title("Logistic Regression")
plt.grid(True)
plt.show()
