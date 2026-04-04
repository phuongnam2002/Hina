import numpy as np
from collections import Counter, defaultdict
from sklearn.metrics import precision_score, recall_score, f1_score

from src.data_cleaning import custom_train_test_split, load_and_preprocessing
from src.decision_tree import DecisionTree
from src.logistic_regression import LogisticRegression
from src.random_forest import RandomForest
from src.xgboost import XGBoostClassifier

np.random.seed(42)

if __name__ == '__main__':
    result = defaultdict(int)
    for component in range(1, 61):
        id2label, X, y = load_and_preprocessing(
            csv_path='data/data.csv',
            normalize=True,
            preprocess=True,
            remove_outlier=True,
            feature_engineering=True,
            n_components=component + 1,
        )
        X_train, y_train, X_test, y_test = custom_train_test_split(X, y)

        # Logistic Regression
        class_weight = Counter(y_train.reshape(-1))
        class_weight = {k: len(X_train) / (v * len(class_weight)) for k, v in class_weight.items()}
        logistic_regression = LogisticRegression(
            max_iter=10000,
            tolerance=1e-4,
            learning_rate=0.01,
            class_weight=class_weight,
        )

        logistic_regression.fit(X_train, y_train, batch_size=4)
        y_predict = logistic_regression.predict(X_test)

        precision = precision_score(y_test, y_predict, average='micro')
        recall = recall_score(y_test, y_predict, average='micro')
        f1 = f1_score(y_test, y_predict, average='micro')

        if f1 > result['logistic_regression_f1']:
            result['logistic_regression_f1'] = f1
            result['logistic_regression_component'] = component + 1

        # Decision Tree
        decision_tree = DecisionTree(min_samples=2, max_depth=100)
        decision_tree.fit(X_train, y_train)
        y_predict = decision_tree.predict(X_test)

        precision = precision_score(y_test, y_predict, average='micro')
        recall = recall_score(y_test, y_predict, average='micro')
        f1 = f1_score(y_test, y_predict, average='micro')

        if f1 > result['decision_tree_f1']:
            result['decision_tree_f1'] = f1
            result['decision_tree_component'] = component + 1

        # Random Forest
        random_forest = RandomForest(
            n_trees=(component + 1) // 2,
            min_samples=2,
            max_depth=100,
            max_features=component + 1
        )
        random_forest.fit(X_train, y_train)
        y_predict = random_forest.predict(X_test)

        precision = precision_score(y_test, y_predict, average='micro')
        recall = recall_score(y_test, y_predict, average='micro')
        f1 = f1_score(y_test, y_predict, average='micro')

        if f1 > result['random_forest_f1']:
            result['random_forest_f1'] = f1
            result['random_forest_component'] = component + 1

        # XGBoost
        xgboost = XGBoostClassifier(
            n_estimators=component + 1,
            learning_rate=0.01,
            max_depth=100,
            lambda_reg=1.0,
            n_classes=len(class_weight)
        )
        xgboost.fit(X_train, y_train)
        y_predict = xgboost.predict(X_test)

        precision = precision_score(y_test, y_predict, average='micro')
        recall = recall_score(y_test, y_predict, average='micro')
        f1 = f1_score(y_test, y_predict, average='micro')

        if f1 > result['xgboost_f1']:
            result['xgboost_f1'] = f1
            result['xgboost_component'] = component + 1

    print(result)
