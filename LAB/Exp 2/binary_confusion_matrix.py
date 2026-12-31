import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

df = pd.read_csv("binary_disease_data.csv")
X = df.drop("disease", axis=1)
y = df["disease"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=7)
y_pred = LogisticRegression().fit(X_train, y_train).predict(X_test)

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")
print("Accuracy   :", round((tp + tn) / (tp + tn + fp + fn), 4))
print("Sensitivity:", round(tp / (tp + fn), 4))
print("Specificity:", round(tn / (tn + fp), 4))
print("Precision  :", round(tp / (tp + fp), 4))

ConfusionMatrixDisplay(cm, display_labels=["Healthy", "Disease"]).plot(cmap="Purples")
plt.title("Binary Confusion Matrix")
plt.savefig("output.png", bbox_inches="tight")
