import numpy as np
from collections import Counter
from sklearn.metrics import classification_report

from src.data_cleaning import custom_train_test_split, load_and_preprocessing
from src.decision_tree import DecisionTree
from src.logistic_regression import LogisticRegression
from src.random_forest import RandomForest
from src.xgboost import XGBoostClassifier

np.random.seed(42)

if __name__ == '__main__':
    id2label, X, y = load_and_preprocessing(
        csv_path='data/data.csv',
        normalize=True,
        preprocess=True,
        remove_outlier=True,
        feature_engineering=True,
        n_components=50,
    )
    X_train, y_train, X_test, y_test = custom_train_test_split(X, y)

    # Logistic Regression
    class_weight = Counter(y_train.reshape(-1))
    class_weight = {k: 1 / v for k, v in class_weight.items()}
    logistic_regression = LogisticRegression(
        max_iter=1000,
        tolerance=1e-4,
        learning_rate=0.01,
        class_weight=class_weight,
    )

    logistic_regression.fit(X_train, y_train)
    y_pred = logistic_regression.predict(X_test)
    print(classification_report(y_test, y_pred))

    # Decision Tree
    decision_tree = DecisionTree(min_samples=2, max_depth=1000)
    decision_tree.fit(X_train, y_train)
    y_pred = decision_tree.predict(X_test)
    print(classification_report(y_test, y_pred))

    # Randon Forest
    random_forest = RandomForest(
        n_trees=10,
        min_samples=2,
        max_depth=1000,
        max_features=50
    )
    random_forest.fit(X_train, y_train)
    y_pred = random_forest.predict(X_test)
    print(classification_report(y_test, y_pred))

    # XGBoost
    xgboost = XGBoostClassifier(
        n_estimators=50,
        learning_rate=0.01,
        max_depth=1000,
        lambda_reg=1.0,
        n_classes=len(class_weight)
    )
    xgboost.fit(X_train, y_train)
    y_pred = xgboost.predict(X_test)
    print(classification_report(y_test, y_pred))
