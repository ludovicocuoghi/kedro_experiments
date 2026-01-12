from kedro.pipeline import Node, Pipeline

from .nodes import (
    create_classification_report,
    create_pr_curve,
    create_lift_and_gain_charts,
)


def create_pipeline(**kwargs) -> Pipeline:
    """This is a simple pipeline which generates a pair of plots"""
    return Pipeline(
        [
            Node(
                func=create_classification_report,
                inputs=["y_test", "y_preds_proba"],
                outputs=None,
            ),
            Node(
                func=create_pr_curve,
                inputs=["y_test", "y_preds_proba"],
                outputs="reporting_pr_curve:",
            ),
            Node(
                func=create_lift_and_gain_charts,
                inputs=["y_test", "y_preds_proba"],
                outputs="reporting_lift_and_gain_charts",
            ),
        ]
    )
