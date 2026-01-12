import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, precision_recall_curve

def create_classification_report(y_test: pd.Series, y_probs: np.ndarray, threshold: float = 0.6):
    y_preds = (y_probs > threshold).astype(int)
    report = classification_report(y_test, y_preds)
    print(report)
    return report

def create_pr_curve(y_test: pd.Series, y_probs: np.ndarray):
    precision, recall, thresholds = precision_recall_curve(y_test, y_probs)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(thresholds, precision[:-1], color="blue", label="precision")
    ax.plot(thresholds, recall[:-1], color="red", label="recall")
    ax.set_title("Precision-Recall vs Threshold")
    ax.set_xlabel("Threshold")
    ax.legend()
    return fig

def create_lift_and_gain_charts(y_test: pd.Series, y_probs: np.ndarray):
    df = pd.DataFrame({'actual': y_test, 'prob': y_probs})
    df = df.sort_values(by='prob', ascending=False).reset_index(drop=True)
    
    df['cumulative_actual'] = df['actual'].cumsum()
    total_positives = df['actual'].sum()
    total_records = len(df)
    
    df['percent_records'] = (df.index + 1) / total_records
    df['cumulative_gain'] = df['cumulative_actual'] / total_positives
    df['lift'] = df['cumulative_gain'] / df['percent_records']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    ax1.plot(df['percent_records'], df['cumulative_gain'], color='blue')
    ax1.plot([0, 1], [0, 1], 'r--')
    ax1.set_title('Cumulative Gains')
    ax1.set_xlabel('% Records')
    ax1.set_ylabel('% Positive Responses')

    ax2.plot(df['percent_records'], df['lift'], color='green')
    ax2.axhline(y=1, color='r', linestyle='--')
    ax2.set_title('Lift Curve')
    ax2.set_xlabel('% Records')
    ax2.set_ylabel('Lift')

    plt.tight_layout()
    return fig
