import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("housing_regression.csv")
X_train, X_test, y_train, y_test = train_test_split(df[["area_sqft"]], df["price_lakhs"], test_size=0.20, random_state=42)

model = LinearRegression().fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Slope    :", round(model.coef_[0], 4))
print("Intercept:", round(model.intercept_, 4))
print("MAE      :", round(mean_absolute_error(y_test, y_pred), 4))
print("RMSE     :", round(np.sqrt(mean_squared_error(y_test, y_pred)), 4))
print("R2 Score :", round(r2_score(y_test, y_pred), 4))

plt.scatter(X_test, y_test, label="Actual")
plt.plot(X_test, y_pred, color="red", label="Predicted")
plt.xlabel("Area (sqft)"); plt.ylabel("Price (Lakhs)")
plt.title("Linear Regression"); plt.legend()
plt.savefig("output.png", bbox_inches="tight")
