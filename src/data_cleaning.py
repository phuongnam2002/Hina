import numpy as np
import pandas as pd
from collections import Counter

from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

np.random.seed(42)


def remove_outliers(data: pd.DataFrame, label_column: str = 'Label', contamination: float = 0.05) -> pd.DataFrame:
    new_data = []

    for label in data[label_column].unique():
        classes = data[data[label_column] == label]
        features = classes.drop(columns=[label_column])

        model = IsolationForest(contamination=contamination)

        y_predict = model.fit_predict(features)

        mask = y_predict != -1
        new_data.append(classes[mask])

    return pd.concat(new_data).reset_index(drop=True)


def custom_train_test_split(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_train, y_train, X_test, y_test = None, None, None, None
    flatten_label = y.reshape(-1).tolist()
    unique_class = Counter(flatten_label)

    for key, value in unique_class.items():
        data_class = [X[i] for i, j in enumerate(flatten_label) if j == key][:100]
        label_class = [key] * len(data_class)

        class_train, class_test, label_train, label_test = train_test_split(data_class, label_class, test_size=0.25)

        if X_train is None:
            X_train = class_train
            y_train = label_train
            X_test = class_test
            y_test = label_test
        else:
            X_train = np.append(X_train, class_train, axis=0)
            y_train = np.append(y_train, label_train, axis=0)
            X_test = np.append(X_test, class_test, axis=0)
            y_test = np.append(y_test, label_test, axis=0)

    class0 = [X_train[i] for i in range(len(X_train)) if y_train[i] == 0]
    class1 = [X_train[i] for i in range(len(X_train)) if y_train[i] == 1]
    class2 = [X_train[i] for i in range(len(X_train)) if y_train[i] == 2]
    class3 = [X_train[i] for i in range(len(X_train)) if y_train[i] == 3]

    min_len = min(len(class0), len(class1), len(class2), len(class3))
    new_train, new_label = [], []
    for x, y, z, t in zip(class0, class1, class2, class3):
        new_train.append(x)
        new_train.append(y)
        new_train.append(z)
        new_train.append(t)

        new_label.append(0)
        new_label.append(1)
        new_label.append(2)
        new_label.append(3)

    X_train = new_train + class0[min_len:] + class1[min_len:] + class2[min_len:] + class3[min_len:]
    y_train = (
            new_label + [0] * len(class0[min_len:]) + [1] * len(class1[min_len:])
            + [2] * len(class2[min_len:]) + [3] * len(class3[min_len:])
    )

    return (
        np.array(X_train),
        np.array(y_train).reshape(-1, 1),
        X_test,
        y_test.reshape(-1, 1)
    )


def load_and_preprocessing(
        csv_path: str,
        normalize: bool = True,
        preprocess: bool = True,
        remove_outlier: bool = True,
        feature_engineering: bool = True,
        n_components: int = 50,
) -> tuple[dict[int, str], np.ndarray, np.ndarray]:
    data = pd.read_csv(csv_path)

    # Renaming the columns by removing leading whitespace
    col_names = {col: col.strip() for col in data.columns}
    data.rename(columns=col_names, inplace=True)

    # Remove duplicates
    data.drop_duplicates(inplace=True)

    # Remove missing values
    data.replace([np.inf, -np.inf], np.nan, inplace=True)
    data.dropna(inplace=True)

    # Convert categorical label to numerical label
    le = LabelEncoder()
    data['Label'] = le.fit_transform(data['Label'])

    id2label = {i: le.classes_[i] for i in range(len(le.classes_))}

    if not preprocess:
        X = data.drop('Label', axis=1).values.copy()
        y = data['Label'].values.copy().reshape(-1, 1)
        return id2label, X, y

    # Dropping columns with only one unique value
    num_unique = data.nunique()
    not_one_variable = num_unique[num_unique > 1].index
    data = data[not_one_variable]

    # Remove Outliers
    if remove_outlier:
        data = remove_outliers(data, label_column='Label', contamination=0.05)

    # Normalization
    if normalize:
        scaler = MinMaxScaler()
        columns = data.drop('Label', axis=1).columns
        data[columns] = scaler.fit_transform(data[columns])

    X = data.drop('Label', axis=1)
    y = data['Label'].values.copy().reshape(-1, 1)

    # Feature Engineering
    if feature_engineering:
        pca = PCA(n_components=n_components)
        X = pca.fit_transform(X)

        return id2label, X, y

    return id2label, X.values, y
