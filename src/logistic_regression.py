import numpy as np
from tqdm import tqdm

np.random.seed(42)


class LogisticRegression:
    def __init__(
            self,
            max_iter: int = 1000,
            tolerance: float = 1e-4,
            learning_rate: float = 0.01,
            class_weight: dict | None = None,
    ) -> None:
        self.W = None
        self.b = None
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.class_weight = class_weight
        self.learning_rate = learning_rate

    @staticmethod
    def softmax(x: np.ndarray) -> np.ndarray:
        x = x - np.max(x, axis=1, keepdims=True)
        x = np.exp(x) / np.sum(x, axis=1, keepdims=True)

        return x

    def fit(self, X: np.ndarray, y: np.ndarray, batch_size: int = 1024) -> None:
        print('__________Training Logistic Regression__________')

        N, D = X.shape
        num_classes = len(np.unique(y))
        prev_loss = float('inf')

        self.W = np.zeros((D, num_classes))
        self.b = np.zeros(num_classes)

        label_one_hot = np.zeros((N, num_classes))
        label_one_hot[np.arange(N), y] = 1

        sample_weights = np.ones((N, 1))
        if self.class_weight:
            for i in tqdm(range(N)):
                sample_weights[i] = self.class_weight.get(y[i][0], 1.0)

        for iteration in tqdm(range(self.max_iter)):
            for step in range(0, N, batch_size):
                start_batch = step
                end_batch = min(step + batch_size, N)

                Z = np.dot(X[start_batch: end_batch], self.W) + self.b
                y_predicts = self.softmax(Z)

                loss = -np.sum(
                    sample_weights[start_batch: end_batch]
                    * label_one_hot[start_batch: end_batch]
                    * np.log(y_predicts + 1e-15)
                ) / N
                if abs(prev_loss - loss) < self.tolerance:
                    print(f"Model converges at epoch {iteration + 1}.")
                    return

                prev_loss = loss

                error = y_predicts - label_one_hot[start_batch: end_batch]
                weight_error = error * sample_weights[start_batch: end_batch]

                dW = np.dot(X[start_batch: end_batch].T, weight_error) / N
                db = np.sum(weight_error, axis=0) / N

                self.W -= self.learning_rate * dW
                self.b -= self.learning_rate * db

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Z = np.dot(X, self.W) + self.b
        return self.softmax(Z)

    def predict(self, X: np.ndarray) -> np.ndarray:
        y_predicts = self.predict_proba(X)
        return np.argmax(y_predicts, axis=1)
