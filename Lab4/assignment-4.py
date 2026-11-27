import numpy as np
import pandas as pd
import json
from sklearn.metrics import precision_score, recall_score, f1_score

from dataset import format_data
from sklearn.svm import LinearSVC, SVC

X_train, y_train = format_data(split="train")
X_val, y_val = format_data(split="val")
X_test, y_test = format_data(split="test")

results = {}

with open("results_assignment3.json", "r") as f:
        results["SVM - Numpy"] = json.load(f)

models = {
        "LinearSVC": LinearSVC(C=1, loss="hinge", max_iter=10000),
        "SVC linear": SVC(C=1, kernel="linear"),
        "SVC rbf": SVC(C=1, kernel="rbf")
}

def evaluate(y, y_pred):
        return{ 
                "Precision": precision_score(y, y_pred, average="macro"),
                "Recall": recall_score(y, y_pred, average="macro"),
                "F1": f1_score(y, y_pred, average="macro")
                }

for model_name, model in models.items():
        model.fit(X_train, y_train)
        results[model_name] = evaluate(y_test, model.predict(X_test))

print(pd.DataFrame(results).T)