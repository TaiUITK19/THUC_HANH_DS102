import numpy as np
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score
class SVM:
        def __init__(self, C: float = 0.1, epochs: int = 100, lr: float = 0.01):
                self.W = None
                self.bias = None

                self.C = C
                self.epochs = epochs
                self.lr = lr

        def fit(self, X: np.ndarray, y: np.ndarray):
                N, dim = X.shape
                self.W = np.zeros((dim, ))
                self.bias = 0

                for epoch in range(self.epochs):
                        pbar = tqdm(range(N), desc=f"Epoch {epoch}")
                        for ith in pbar:
                                x = X[ith]
                                a = y[ith]
                                y_pred = self.predict(np.expand_dims(x, axis = 0)).item()

                                dW = None
                                db = None
                                if a * y_pred >= 1:
                                        dW = self.W / N
                                        db = 0
                                else:
                                        dW = self.W / N + self.C * (-a  * x )
                                        db = self.C * (-a)

                                self.W = self.W - self.lr * dW
                                self.bias = self.bias - self.lr * db

                                loss = self.loss_fn(y_pred, y[ith])
                                pbar.set_postfix({"loss": loss})

        def loss_fn(self, y_hat: np.ndarray, y: np.ndarray):
                return 0.5 * self.W.T @ self.W + self.C * np.where(1- y*y_hat < 0, 0, 1 - y*y_hat).sum()
        def predict(self, X: np.ndarray):

                y_predict = X @ self.W  + self.bias

                return y_predict

        def evaluate(self, X: np.ndarray, y: np.ndarray):
                y_hat = self.predict(X)
                y_hat = np.where(y_hat > 0, 1, -1)

                P = precision_score(y, y_hat)
                R = recall_score(y, y_hat)
                F1 = f1_score(y, y_hat)

                return {
                        "precision": P,
                        "recall": R,
                        "f1": F1
                }