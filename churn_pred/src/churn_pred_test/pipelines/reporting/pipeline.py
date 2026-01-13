from kedro.pipeline import Node, Pipeline

from .nodes import (
    create_classification_report,
    create_pr_curve,
    create_confusion_matrix_plot,
    create_metrics_summary_plot,
    create_lift_and_gain_charts,
)


def create_pipeline(**kwargs) -> Pipeline:
    """Reporting pipeline that generates model evaluation visualizations."""
    return Pipeline(
        [
            Node(
                func=create_classification_report,
                inputs=["y_test", "y_preds_proba"],
                outputs=None,
                name="create_classification_report_node",
            ),
            Node(
                func=create_pr_curve,
                inputs=["y_test", "y_preds_proba"],
                outputs="reporting_pr_curve",
                name="create_pr_curve_node",
            ),
            Node(
                func=create_confusion_matrix_plot,
                inputs=["y_test", "y_preds_proba"],
                outputs="reporting_confusion_matrix",
                name="create_confusion_matrix_node",
            ),
            Node(
                func=create_metrics_summary_plot,
                inputs=["y_test", "y_preds_proba"],
                outputs="reporting_metrics_summary",
                name="create_metrics_summary_node",
            ),
            Node(
                func=create_lift_and_gain_charts,
                inputs=["y_test", "y_preds_proba"],
                outputs="reporting_lift_and_gain_charts",
                name="create_lift_and_gain_charts_node",
            ),
        ]
    )
