import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, classification_report

df = pd.read_csv("iris_dataset.csv")
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)
y_pred = LogisticRegression(max_iter=200).fit(X_train, y_train).predict(X_test)

cm = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print(classification_report(y_test, y_pred, target_names=["setosa", "versicolor", "virginica"]))

ConfusionMatrixDisplay(cm, display_labels=["setosa", "versicolor", "virginica"]).plot(cmap="Greens")
plt.title("Multiclass Confusion Matrix (Iris)")
plt.savefig("output.png", bbox_inches="tight")
