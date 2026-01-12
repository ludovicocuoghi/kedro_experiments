from kedro.pipeline import Node, Pipeline

from .nodes import preprocess_churn_data, model_input_table


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            Node(
                func=preprocess_churn_data,
                inputs="churn_data",
                outputs="preprocessed_churn_data",
                name="preprocess_churn_node",
            ),
            Node(
                func=model_input_table,
                inputs="preprocessed_churn_data",
                outputs="model_input_table",
                name="create_model_input_table",
            )
        ]
    )
