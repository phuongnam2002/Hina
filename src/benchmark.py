import numpy as np
import pandas as pd
from collections import Counter
from sklearn.metrics import precision_score, recall_score, f1_score

from src.decision_tree import DecisionTree
from src.logistic_regression import LogisticRegression
from src.random_forest import RandomForest
from src.xgboost import XGBoostClassifier

np.random.seed(42)

if __name__ == '__main__':
    train = pd.read_csv('data/train.csv')
    test = pd.read_csv('data/test.csv')

    X_train = train.drop('Label', axis=1).values
    y_train = train['Label'].values.copy().reshape(-1, 1)

    X_test = test.drop('Label', axis=1).values
    y_test = test['Label'].values.copy().reshape(-1, 1)

    results = {}
    # Logistic Regression
    class_weight = Counter(y_train.reshape(-1))
    class_weight = {k: len(X_train) / (v * len(class_weight)) for k, v in class_weight.items()}
    logistic_regression = LogisticRegression(
        max_iter=1000,
        tolerance=1e-4,
        learning_rate=0.01,
        class_weight=None,
    )

    logistic_regression.fit(X_train, y_train, batch_size=4)
    y_predict_logistic = logistic_regression.predict(X_test)

    results['precision_logistic_regression'] = precision_score(y_test, y_predict_logistic, average='micro')
    results['recall_logistic_regression'] = recall_score(y_test, y_predict_logistic, average='micro')
    results['f1_logistic_regression'] = f1_score(y_test, y_predict_logistic, average='micro')

    # Decision Tree
    decision_tree = DecisionTree(min_samples=2, max_depth=100)
    decision_tree.fit(X_train, y_train)
    y_predict_decision = decision_tree.predict(X_test)

    results['precision_decision_tree'] = precision_score(y_test, y_predict_decision, average='micro')
    results['recall_decision_tree'] = recall_score(y_test, y_predict_decision, average='micro')
    results['f1_decision_tree'] = f1_score(y_test, y_predict_decision, average='micro')

    # Random Forest
    random_forest = RandomForest(
        n_trees=30,
        min_samples=2,
        max_depth=100,
        max_features=59
    )
    random_forest.fit(X_train, y_train)
    y_predict_random = random_forest.predict(X_test)

    results['precision_random_forest'] = precision_score(y_test, y_predict_random, average='micro')
    results['recall_random_forest'] = recall_score(y_test, y_predict_random, average='micro')
    results['f1_random_forest'] = f1_score(y_test, y_predict_random, average='micro')

    # XGBoost
    xgboost = XGBoostClassifier(
        n_estimators=59,
        learning_rate=0.01,
        max_depth=100,
        lambda_reg=1.0,
        n_classes=4
    )
    xgboost.fit(X_train, y_train)
    y_predict_xgboost = xgboost.predict(X_test)

    results['precision_xgboost'] = precision_score(y_test, y_predict_xgboost, average='micro')
    results['recall_xgboost'] = recall_score(y_test, y_predict_xgboost, average='micro')
    results['f1_xgboost'] = f1_score(y_test, y_predict_xgboost, average='micro')

    for k, v in results.items():
        print(f'{k}: {v}')
