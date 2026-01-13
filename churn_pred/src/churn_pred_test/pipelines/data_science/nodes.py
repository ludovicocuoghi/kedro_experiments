import logging

import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import roc_auc_score, classification_report, precision_recall_curve
from sklearn.model_selection import train_test_split, StratifiedKFold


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


def optimize_hyperparameters(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    parameters: dict
) -> dict:
    """
    Optimize LightGBM hyperparameters using Optuna with K-Fold CV.

    Args:
        X_train: Training features (60% of data)
        y_train: Training labels
        parameters: Configuration dictionary with optuna settings

    Returns:
        Dictionary of best hyperparameters found
    """
    logger = logging.getLogger(__name__)
    optuna_config = parameters["optuna"]

    logger.info(f"Starting Optuna optimization with {optuna_config['n_trials']} trials "
                f"and {optuna_config['n_folds']}-fold CV")

    def objective(trial: optuna.Trial) -> float:
        """Objective function for Optuna to maximize."""

        # Suggest hyperparameters from search space
        params = {}
        for param_name, param_config in optuna_config["search_space"].items():
            if param_config["type"] == "int":
                params[param_name] = trial.suggest_int(
                    param_name,
                    param_config["low"],
                    param_config["high"]
                )
            elif param_config["type"] == "float":
                params[param_name] = trial.suggest_float(
                    param_name,
                    param_config["low"],
                    param_config["high"],
                    log=param_config.get("log", False)
                )

        # Merge with fixed parameters
        params.update(optuna_config["fixed_params"])

        # K-Fold Cross-Validation
        n_folds = optuna_config["n_folds"]
        cv = StratifiedKFold(
            n_splits=n_folds,
            shuffle=True,
            random_state=optuna_config["cv_random_state"]
        )

        fold_scores = []
        for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train)):
            # Split data for this fold
            X_train_fold = X_train.iloc[train_idx]
            X_val_fold = X_train.iloc[val_idx]
            y_train_fold = y_train.iloc[train_idx]
            y_val_fold = y_train.iloc[val_idx]

            # Train with early stopping
            model = LGBMClassifier(**params)
            model.fit(
                X_train_fold,
                y_train_fold,
                eval_set=[(X_val_fold, y_val_fold)],
                callbacks=[early_stopping(stopping_rounds=params["stopping_rounds"])]
            )

            # Evaluate on validation fold
            y_pred_proba = model.predict_proba(X_val_fold)[:, 1]
            fold_score = roc_auc_score(y_val_fold, y_pred_proba)
            fold_scores.append(fold_score)

            # Report for pruning
            trial.report(fold_score, fold_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        # Return mean ROC-AUC
        mean_score = np.mean(fold_scores)
        return mean_score

    # Create Optuna study
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=optuna_config["cv_random_state"]),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=2
        )
    )

    # Run optimization
    study.optimize(
        objective,
        n_trials=optuna_config["n_trials"],
        timeout=optuna_config.get("timeout"),
        show_progress_bar=True
    )

    # Log results
    logger.info(f"Optimization completed!")
    logger.info(f"Best trial: {study.best_trial.number}")
    logger.info(f"Best mean ROC-AUC: {study.best_value:.4f}")
    logger.info(f"Best hyperparameters:")
    for param, value in study.best_params.items():
        logger.info(f"  {param}: {value}")

    return study.best_params


def train_model(X_train: pd.DataFrame, X_val: pd.DataFrame, y_train: pd.Series,y_val: pd.Series,parameters: dict) -> LGBMClassifier:
    classifier = LGBMClassifier(**parameters["lgbm_params"])
    classifier.fit(X_train, y_train, eval_set = [(X_val, y_val)], callbacks = [early_stopping(stopping_rounds=parameters["lgbm_params"]["stopping_rounds"])])
    return classifier

def train_final_model(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_train: pd.Series,
    y_val: pd.Series,
    best_params: dict,
    parameters: dict
) -> LGBMClassifier:
    """
    Train final model on combined train+validation data using best hyperparameters.

    Args:
        X_train: Training features (60%)
        X_val: Validation features (20%)
        y_train: Training labels
        y_val: Validation labels
        best_params: Best hyperparameters from Optuna
        parameters: Additional configuration

    Returns:
        Trained LGBMClassifier ready for evaluation on test set
    """
    logger = logging.getLogger(__name__)
    logger.info("Training final model on combined train+validation data")

    # Combine train and validation sets
    X_train_full = pd.concat([X_train, X_val], axis=0)
    y_train_full = pd.concat([y_train, y_val], axis=0)

    logger.info(f"Training set size: {len(X_train_full)} samples")

    # Merge best params with fixed params
    final_params = {**parameters["optuna"]["fixed_params"], **best_params}

    # Remove stopping_rounds since we won't use early stopping for final model
    final_params.pop("stopping_rounds", None)

    # Train final model
    classifier = LGBMClassifier(**final_params)
    classifier.fit(X_train_full, y_train_full)

    logger.info(f"Final model trained with {classifier.n_estimators} estimators")
    logger.info(f"Final model hyperparameters: {final_params}")

    return classifier


def evaluate_model(clf, X_test : pd.DataFrame, y_test: pd.DataFrame) -> LGBMClassifier:

    y_preds_proba = clf.predict_proba(X_test)[:,1]

    y_preds = [1 if pred > 0.6 else 0 for pred in y_preds_proba]

    roc_score = roc_auc_score(y_test, y_preds_proba)

    logger = logging.getLogger(__name__)
    logger.info(f"ROC-AUC Score: {roc_score:.4f}")

    return y_preds_proba
