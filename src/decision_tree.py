import numpy as np
from tqdm import tqdm


class Node:
    def __init__(
            self,
            feature=None,
            threshold=None,
            left=None,
            right=None,
            gain=None,
            value=None,
    ) -> None:
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.gain = gain
        self.value = value


class DecisionTree:
    def __init__(self, min_samples: int = 2, max_depth: int = 10) -> None:
        self.root = None
        self.max_depth = max_depth
        self.min_samples = min_samples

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

        for feature_index in tqdm(range(num_features)):
            feature_values = dataset[:, feature_index]
            thresholds = np.unique(feature_values)

            for threshold in thresholds:
                left_dataset, right_dataset = self.split_data(dataset, feature_index, threshold)

                if len(left_dataset) and len(right_dataset):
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
        print('_________Training Decision Tree________')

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


if __name__ == '__main__':
    from src.data_cleaning import custom_train_test_split, load_and_preprocessing
    from sklearn.metrics import precision_score, recall_score, f1_score

    id2label, X, y = load_and_preprocessing(
        csv_path='data/data.csv',
        normalize=True,
        preprocess=True,
        remove_outlier=True,
        feature_engineering=True,
        n_components=60,
    )
    X_train, y_train, X_test, y_test = custom_train_test_split(X, y)

    # Decision Tree
    decision_tree = DecisionTree(min_samples=2, max_depth=100)
    decision_tree.fit(X_train, y_train)
    y_predict = decision_tree.predict(X_test)

    precision = precision_score(y_test, y_predict, average='micro')
    recall = recall_score(y_test, y_predict, average='micro')
    f1 = f1_score(y_test, y_predict, average='micro')

    print('Precision:', precision)
    print('Recall:', recall)
    print('F1 Score:', f1)
