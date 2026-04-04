import numpy as np
from tqdm import tqdm


def softmax(x):
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / e_x.sum(axis=1, keepdims=True)


class XGBNode:
    def __init__(self, feature=None, threshold=None, left=None, right=None, gain=None, value=None) -> None:
        self.gain = gain
        self.value = value
        self.left = left
        self.right = right
        self.feature = feature
        self.threshold = threshold


class XGBoostTree:
    def __init__(self, max_depth: int = 3, min_samples: int = 2, lambda_reg: float = 1.0, gamma: float = 0.0) -> None:
        self.root = None
        self.gamma = gamma
        self.max_depth = max_depth
        self.lambda_reg = lambda_reg
        self.min_samples = min_samples

    def similarity_score(self, g: np.ndarray, h: np.ndarray) -> float:
        return (np.sum(g) ** 2) / (np.sum(h) + self.lambda_reg)

    def _calculate_leaf_value(self, g: np.ndarray, h: np.ndarray) -> float:
        return - np.sum(g) / (np.sum(h) + self.lambda_reg)

    def best_split(self, X: np.ndarray, g: np.ndarray, h: np.ndarray) -> dict:
        best_split_dict = {'gain': -1, 'feature': None, 'threshold': None}
        n_samples, n_features = X.shape

        current_sim = self.similarity_score(g, h)

        for feature_index in range(n_features):
            feature_values = X[:, feature_index]
            thresholds = np.unique(feature_values)

            for threshold in thresholds:
                left_mask = feature_values <= threshold
                right_mask = ~left_mask

                if np.sum(left_mask) > 0 and np.sum(right_mask) > 0:
                    left_g, left_h = g[left_mask], h[left_mask]
                    right_g, right_h = g[right_mask], h[right_mask]

                    left_sim = self.similarity_score(left_g, left_h)
                    right_sim = self.similarity_score(right_g, right_h)

                    gain = 0.5 * (left_sim + right_sim - current_sim) - self.gamma

                    if gain > best_split_dict['gain']:
                        best_split_dict['gain'] = gain
                        best_split_dict['left_mask'] = left_mask
                        best_split_dict['threshold'] = threshold
                        best_split_dict['right_mask'] = right_mask
                        best_split_dict['feature'] = feature_index

        return best_split_dict

    def build_tree(self, X: np.ndarray, g: np.ndarray, h: np.ndarray, current_depth: int = 0) -> XGBNode:
        n_samples = X.shape[0]

        if n_samples >= self.min_samples and current_depth < self.max_depth:
            best_split_dict = self.best_split(X, g, h)

            if best_split_dict.get('gain', -1) > 0:
                left_mask = best_split_dict['left_mask']
                right_mask = best_split_dict['right_mask']

                left_node = self.build_tree(X[left_mask], g[left_mask], h[left_mask], current_depth + 1)
                right_node = self.build_tree(X[right_mask], g[right_mask], h[right_mask], current_depth + 1)

                return XGBNode(
                    feature=best_split_dict['feature'],
                    threshold=best_split_dict['threshold'],
                    left=left_node,
                    right=right_node,
                    gain=best_split_dict['gain']
                )

        leaf_value = self._calculate_leaf_value(g, h)
        return XGBNode(value=leaf_value)

    def fit(self, X: np.ndarray, gradients: np.ndarray, hessians: np.ndarray) -> None:
        self.root = self.build_tree(X, gradients, hessians)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self.make_prediction(x, self.root) for x in X])

    def make_prediction(self, x: np.ndarray, node: XGBNode) -> float:
        if node.value is not None:
            return node.value

        feature_val = x[node.feature]
        if feature_val <= node.threshold:
            return self.make_prediction(x, node.left)
        else:
            return self.make_prediction(x, node.right)


class XGBoostClassifier:
    def __init__(
            self,
            n_estimators: int = 100,
            learning_rate: float = 0.1,
            max_depth: int = 3,
            lambda_reg: float = 1.0,
            n_classes: int = 4
    ) -> None:
        self.trees_forest = []
        self.max_depth = max_depth
        self.n_classes = n_classes
        self.lambda_reg = lambda_reg
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        print('_________Training XGBoost________')

        n_samples = X.shape[0]
        self.n_classes = len(np.unique(y))
        raw_predictions = np.zeros((n_samples, self.n_classes))

        y = y.reshape(-1)
        y_one_hot = np.eye(self.n_classes)[y.astype(int)]

        for _ in tqdm(range(self.n_estimators)):
            current_iteration_trees = []
            probs = softmax(raw_predictions)

            for k in range(self.n_classes):
                gradients = probs[:, k] - y_one_hot[:, k]
                hessians = probs[:, k] * (1 - probs[:, k])
                hessians = np.maximum(hessians, 1e-5)

                tree = XGBoostTree(max_depth=self.max_depth, lambda_reg=self.lambda_reg)
                tree.fit(X, gradients, hessians)

                update_predicts = tree.predict(X)
                raw_predictions[:, k] += self.learning_rate * update_predicts

                current_iteration_trees.append(tree)

            self.trees_forest.append(current_iteration_trees)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        n_samples = X.shape[0]
        raw_predictions = np.zeros((n_samples, self.n_classes))

        for iteration_trees in self.trees_forest:
            for k, tree in enumerate(iteration_trees):
                raw_predictions[:, k] += self.learning_rate * tree.predict(X)

        return softmax(raw_predictions)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)


if __name__ == '__main__':
    from src.data_cleaning import custom_train_test_split, load_and_preprocessing
    from sklearn.metrics import precision_score, recall_score, f1_score

    id2label, X, y = load_and_preprocessing(
        csv_path='data/data.csv',
        normalize=True,
        preprocess=True,
        remove_outlier=True,
        feature_engineering=True,
        n_components=26,
    )
    X_train, y_train, X_test, y_test = custom_train_test_split(X, y)

    # XGBoost
    xgboost = XGBoostClassifier(
        n_estimators=26,
        learning_rate=0.01,
        max_depth=100,
        lambda_reg=1.0,
        n_classes=4
    )
    xgboost.fit(X_train, y_train)
    y_predict = xgboost.predict(X_test)

    precision = precision_score(y_test, y_predict, average='micro')
    recall = recall_score(y_test, y_predict, average='micro')
    f1 = f1_score(y_test, y_predict, average='micro')

    print('Precision:', precision)
    print('Recall:', recall)
    print('F1 Score:', f1)
