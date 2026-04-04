import numpy as np
from tqdm import tqdm

from src.decision_tree import Node


class DecisionTree:
    def __init__(self, min_samples: int = 2, max_depth: int = 10, max_features: int = None) -> None:
        self.root = None
        self.max_depth = max_depth
        self.min_samples = min_samples
        self.max_features = max_features

    @staticmethod
    def split_data(
            dataset: np.ndarray,
            feature: int,
            threshold: float
    ) -> tuple[np.ndarray, np.ndarray]:
        left_dataset, right_dataset = [], []

        for row in dataset:
            if row[feature] <= threshold:
                left_dataset.append(row)
            else:
                right_dataset.append(row)

        left_dataset = np.array(left_dataset)
        right_dataset = np.array(right_dataset)

        return left_dataset, right_dataset

    @staticmethod
    def entropy(y: np.ndarray) -> float:
        entropy = 0

        labels = np.unique(y)
        for label in labels:
            label_samples = y[y == label]
            pl = len(label_samples) / len(y)
            entropy -= pl * np.log2(pl)

        return entropy

    def information_gain(self, parent: np.ndarray, left: np.ndarray, right: np.ndarray) -> float:
        parent_entropy = self.entropy(parent)

        weight_left = len(left) / len(parent)
        weight_right = len(right) / len(parent)

        entropy_left, entropy_right = self.entropy(left), self.entropy(right)
        weighted_entropy = weight_left * entropy_left + weight_right * entropy_right

        information_gain = parent_entropy - weighted_entropy

        return information_gain

    def best_split(self, dataset: np.ndarray, num_features: int) -> dict:
        best_split = {'gain': - 1, 'feature': None, 'threshold': None}

        feature_indices = np.arange(num_features)

        if self.max_features is not None and self.max_features < num_features:
            feature_indices = np.random.choice(feature_indices, self.max_features, replace=False)

        for feature_index in feature_indices:
            feature_values = dataset[:, feature_index]
            thresholds = np.unique(feature_values)

            for threshold in thresholds:
                left_dataset, right_dataset = self.split_data(dataset, feature_index, threshold)

                if len(left_dataset) > 0 and len(right_dataset) > 0:
                    y, left_y, right_y = dataset[:, -1], left_dataset[:, -1], right_dataset[:, -1]
                    information_gain = self.information_gain(y, left_y, right_y)

                    if information_gain > best_split["gain"]:
                        best_split["feature"] = feature_index
                        best_split["threshold"] = threshold
                        best_split["left_dataset"] = left_dataset
                        best_split["right_dataset"] = right_dataset
                        best_split["gain"] = information_gain

        return best_split

    @staticmethod
    def calculate_leaf_value(y: np.ndarray) -> int:
        y = list(y)
        return max(y, key=y.count)

    def build_tree(self, dataset: np.ndarray, current_depth: int = 0) -> Node:
        X, y = dataset[:, :-1], dataset[:, -1]
        n_samples, n_features = X.shape

        if n_samples >= self.min_samples and current_depth <= self.max_depth:
            best_split = self.best_split(dataset, n_features)

            if best_split.get("gain", -1) > 0:
                left_node = self.build_tree(best_split["left_dataset"], current_depth + 1)
                right_node = self.build_tree(best_split["right_dataset"], current_depth + 1)

                return Node(
                    best_split["feature"],
                    best_split["threshold"],
                    left_node,
                    right_node,
                    best_split["gain"]
                )

        leaf_value = self.calculate_leaf_value(y)

        return Node(value=leaf_value)

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        dataset = np.concatenate((X, y), axis=1)
        self.root = self.build_tree(dataset)

    def predict(self, X: np.ndarray) -> np.ndarray:
        predictions = []

        for x in tqdm(X):
            prediction = self.make_prediction(x, self.root)
            predictions.append(prediction)

        return np.array(predictions)

    def make_prediction(self, x: np.ndarray, node: Node) -> int:
        if node.value is not None:
            return node.value
        else:
            feature = x[node.feature]
            if feature <= node.threshold:
                return self.make_prediction(x, node.left)
            else:
                return self.make_prediction(x, node.right)


class RandomForest:
    def __init__(self, n_trees: int = 10, min_samples: int = 2, max_depth: int = 10, max_features: int = None):
        self.trees = []
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.min_samples = min_samples
        self.max_features = max_features

    @staticmethod
    def bootstrap_samples(X, y):
        n_samples = X.shape[0]
        indices = np.random.choice(n_samples, n_samples, replace=True)
        return X[indices], y[indices]

    def fit(self, X: np.ndarray, y: np.ndarray):
        print('_________Training Random Forest________')

        self.trees = []

        if len(y.shape) == 1:
            y = y.reshape(-1, 1)

        for _ in tqdm(range(self.n_trees)):
            X_sample, y_sample = self.bootstrap_samples(X, y)

            tree = DecisionTree(
                min_samples=self.min_samples,
                max_depth=self.max_depth
            )

            tree.fit(X_sample, y_sample)
            self.trees.append(tree)

    def predict(self, X: np.ndarray):
        tree_predicts = np.array([tree.predict(X) for tree in self.trees])
        tree_predicts = np.swapaxes(tree_predicts, 0, 1)

        predictions = [self.most_common_label(pred) for pred in tree_predicts]
        return np.array(predictions)

    @staticmethod
    def most_common_label(y):
        y_list = list(y)
        return max(y_list, key=y_list.count)


if __name__ == '__main__':
    from collections import Counter

    from src.data_cleaning import custom_train_test_split, load_and_preprocessing
    from sklearn.metrics import precision_score, recall_score, f1_score

    id2label, X, y = load_and_preprocessing(
        csv_path='data/data.csv',
        normalize=True,
        preprocess=True,
        remove_outlier=True,
        feature_engineering=True,
        n_components=37,
    )
    X_train, y_train, X_test, y_test = custom_train_test_split(X, y)

    # Random Forest
    random_forest = RandomForest(
        n_trees=14,
        min_samples=2,
        max_depth=100,
        max_features=38
    )
    random_forest.fit(X_train, y_train)
    y_predict = random_forest.predict(X_test)

    precision = precision_score(y_test, y_predict, average='micro')
    recall = recall_score(y_test, y_predict, average='micro')
    f1 = f1_score(y_test, y_predict, average='micro')

    print('Precision:', precision)
    print('Recall:', recall)
    print('F1 Score:', f1)
