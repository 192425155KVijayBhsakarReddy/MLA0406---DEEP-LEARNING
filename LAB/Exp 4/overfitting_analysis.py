import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error

df = pd.read_csv("overfitting_dataset.csv")
X_train, X_test, y_train, y_test = train_test_split(df[["x"]], df["y"], test_size=0.30, random_state=42)

degrees = [1, 2, 3, 5, 9, 15]
train_err, test_err = [], []
for d in degrees:
    model = make_pipeline(PolynomialFeatures(d), LinearRegression()).fit(X_train, y_train)
    tr = mean_squared_error(y_train, model.predict(X_train))
    te = mean_squared_error(y_test, model.predict(X_test))
    train_err.append(tr); test_err.append(te)
    print(f"Degree {d:2d} -> Train MSE: {tr:.4f}, Test MSE: {te:.4f}")

plt.plot(degrees, train_err, "o-", label="Train MSE")
plt.plot(degrees, test_err, "s-", label="Test MSE")
plt.yscale("log"); plt.xlabel("Polynomial Degree"); plt.ylabel("MSE")
plt.title("Overfitting Analysis"); plt.legend(); plt.grid(True)
plt.savefig("output.png", bbox_inches="tight")
