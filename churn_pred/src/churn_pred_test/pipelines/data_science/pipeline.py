from kedro.pipeline import Node, Pipeline

from .nodes import split_data, optimize_hyperparameters, train_final_model, evaluate_model


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            Node(
                func = split_data,
                inputs = ["model_input_table", "params:model_options"],
                outputs = ["X_train","X_val","X_test","y_train","y_val","y_test"],
                name = "split_data_node",
            ),
            Node(
                func=optimize_hyperparameters,
                inputs=["X_train", "y_train", "params:model_options"],
                outputs="best_hyperparameters",
                name="optimize_hyperparameters_node",
            ),
            Node(
                func=train_final_model,
                inputs=["X_train", "X_val", "y_train", "y_val", "best_hyperparameters", "params:model_options"],
                outputs="churn_classifier",
                name="train_final_model_node",
            ),
            Node(
                func=evaluate_model,
                inputs=["churn_classifier", "X_test", "y_test"],
                outputs="y_preds_proba",
                name="evaluate_model_node",
            ),
        ]
    )
