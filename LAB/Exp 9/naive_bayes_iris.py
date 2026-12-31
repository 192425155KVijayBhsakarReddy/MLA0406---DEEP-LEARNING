import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, classification_report

df = pd.read_csv("iris_dataset.csv")
X_train, X_test, y_train, y_test = train_test_split(df.drop("target", axis=1), df["target"], test_size=0.30, random_state=42)

model = GaussianNB().fit(X_train, y_train)
y_pred = model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Confusion Matrix:\n", cm)
print(classification_report(y_test, y_pred))

ConfusionMatrixDisplay(cm).plot(cmap="PuBu")
plt.title("Naive Bayes Confusion Matrix (Iris)")
plt.savefig("output.png", bbox_inches="tight")
