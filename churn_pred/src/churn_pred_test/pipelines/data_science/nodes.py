import logging

import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import roc_auc_score, classification_report, precision_recall_curve
from sklearn.model_selection import train_test_split


def split_data(data: pd.DataFrame, parameters: dict) -> tuple:
    X = data.drop(columns = parameters["target_col"])
    y = data[parameters["target_col"]]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=parameters["test_size"], random_state=parameters["random_state"]
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size = parameters["test_size"], random_state = parameters["random_state"]
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def train_model(X_train: pd.DataFrame, X_val: pd.DataFrame, y_train: pd.Series,y_val: pd.Series,parameters: dict) -> LGBMClassifier:
    classifier = LGBMClassifier(**parameters["lgbm_params"])
    classifier.fit(X_train, y_train, eval_set = [(X_val, y_val)], callbacks = [early_stopping(stopping_rounds=parameters["lgbm_params"]["stopping_rounds"])])
    return classifier

def evaluate_model(clf, X_test : pd.DataFrame, y_test: pd.DataFrame) -> LGBMClassifier:

    y_preds_proba = clf.predict_proba(X_test)[:,1]

    y_preds = [1 if pred > 0.6 else 0 for pred in y_preds_proba]

    roc_score = roc_auc_score(y_test, y_preds_proba)

    logger = logging.getLogger(__name__)
    logger.info(f"ROC-AUC Score: {roc_score:.4f}")

    return y_preds_proba
