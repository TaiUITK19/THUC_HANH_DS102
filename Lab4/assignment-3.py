import numpy as np
import json
from sklearn.metrics import precision_score, recall_score, f1_score

from dataset import format_data, LABEL
from svm import SVM

X_train, y_train = format_data(split="train")
X_val, y_val = format_data(split="val")
X_test, y_test = format_data(split="test")

models = []

for label_name, k in LABEL.items():
        print(f"Training: {label_name}")
        y_k = np.where(y_train == k, 1, -1)

        model = SVM(C=1, epochs=30, lr=0.1)
        model.fit(X_train, y_k)
        models.append(model)

def predict(X):
        scores = np.stack([model.predict(X) for model in models], axis =1)
        return scores.argmax(axis=1)

def evaluate(X, y, name):
        y_pred = predict(X)
        print(f"---{name}---")
        print("Precision:", precision_score(y, y_pred, average="macro"))
        print("Recall   :", recall_score(y, y_pred, average="macro"))
        print("F1       :", f1_score(y, y_pred, average="macro"))

evaluate(X_val, y_val, "Val")
evaluate(X_test, y_test, "Test")

y_pred = predict(X_test)
result = {
        "Precision": precision_score(y_test, y_pred, average="macro"),
        "Recall": recall_score(y_test, y_pred, average="macro"),
        "F1": f1_score(y_test, y_pred, average="macro")
}
with open("results_assignment3.json", "w") as f:
        json.dump(result, f, indent=4)