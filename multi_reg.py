import pandas as pd
import matplotlib.pyplot as pit
from sklearn.linear_model import linearRegression
data={
    "x1":[2,3,4],
    "x2":[850,1200,1400],
    "y":[38,52,68]
    }
df=pd.dataFrame(data)
x=df[["x1","x2"]]
y=df["y"]

model=linearRegression()
model.fit(x,y)

print("intercept:",model.intercept_)
print("coefficient x1:",model.coef_[0])
print("coefficient x2:",model.coef_[1])

new=pd.datframe({"x1":[3],"x2":[1200]})
prediction=model.predict(x)

plt.figure(figsize=(6.4))
plt.plot(y.values,marker='0',label='Actual')
plt.plot(predicted,marker='s',label='predicted')
plt.title("Actual vs predicted values")
plt.xlabel("observation")
plt.ylabel("y")
