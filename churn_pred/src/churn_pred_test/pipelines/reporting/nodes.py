import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import (
    classification_report,
    precision_recall_curve,
    confusion_matrix,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
)


def create_classification_report(y_test: pd.Series, y_probs: np.ndarray, threshold: float = 0.5):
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


def create_confusion_matrix_plot(y_test: pd.Series, y_probs: np.ndarray, threshold: float = 0.5):
    """
    Create an annotated confusion matrix heatmap with key metrics.
    """
    y_preds = (y_probs > threshold).astype(int)
    cm = confusion_matrix(y_test, y_preds)

    fig, ax = plt.subplots(figsize=(8, 6))

    # Create heatmap
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    ax.figure.colorbar(im, ax=ax)

    # Labels
    classes = ['Not Churned (0)', 'Churned (1)']
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=classes,
        yticklabels=classes,
        title=f'Confusion Matrix (threshold={threshold})',
        ylabel='Actual',
        xlabel='Predicted'
    )

    # Rotate tick labels
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Add text annotations with counts and percentages
    total = cm.sum()
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = cm[i, j] / total * 100
            ax.text(j, i, f'{cm[i, j]}\n({pct:.1f}%)',
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=12, fontweight='bold')

    # Add metrics summary below
    tn, fp, fn, tp = cm.ravel()
    accuracy = (tp + tn) / total
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    metrics_text = (
        f'Accuracy: {accuracy:.1%}  |  '
        f'Precision: {precision:.1%}  |  '
        f'Recall: {recall:.1%}  |  '
        f'Specificity: {specificity:.1%}'
    )
    fig.text(0.5, 0.02, metrics_text, ha='center', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))

    plt.tight_layout(rect=[0, 0.08, 1, 1])
    return fig


def create_metrics_summary_plot(y_test: pd.Series, y_probs: np.ndarray):
    """
    Create a comprehensive metrics visualization showing performance across thresholds
    and key metrics at the optimal threshold.
    """
    fig = plt.figure(figsize=(14, 10))

    # Calculate metrics at different thresholds
    thresholds = np.linspace(0.1, 0.9, 50)
    metrics_data = {
        'threshold': thresholds,
        'precision': [],
        'recall': [],
        'f1': [],
        'accuracy': []
    }

    for thresh in thresholds:
        y_pred = (y_probs >= thresh).astype(int)
        metrics_data['precision'].append(precision_score(y_test, y_pred, zero_division=0))
        metrics_data['recall'].append(recall_score(y_test, y_pred, zero_division=0))
        metrics_data['f1'].append(f1_score(y_test, y_pred, zero_division=0))
        metrics_data['accuracy'].append(accuracy_score(y_test, y_pred))

    # Find optimal threshold (max F1)
    optimal_idx = np.argmax(metrics_data['f1'])
    optimal_threshold = thresholds[optimal_idx]

    # Plot 1: Metrics vs Threshold
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.plot(thresholds, metrics_data['precision'], 'b-', label='Precision', linewidth=2)
    ax1.plot(thresholds, metrics_data['recall'], 'r-', label='Recall', linewidth=2)
    ax1.plot(thresholds, metrics_data['f1'], 'g-', label='F1 Score', linewidth=2)
    ax1.plot(thresholds, metrics_data['accuracy'], 'm--', label='Accuracy', linewidth=2, alpha=0.7)
    ax1.axvline(x=optimal_threshold, color='gray', linestyle=':', linewidth=2,
                label=f'Optimal Threshold ({optimal_threshold:.2f})')
    ax1.set_xlabel('Threshold', fontsize=11)
    ax1.set_ylabel('Score', fontsize=11)
    ax1.set_title('Metrics vs Classification Threshold', fontsize=12, fontweight='bold')
    ax1.legend(loc='best', fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0.1, 0.9])
    ax1.set_ylim([0, 1.05])

    # Plot 2: ROC-AUC Score Display
    ax2 = fig.add_subplot(2, 2, 2)
    roc_auc = roc_auc_score(y_test, y_probs)

    # Create a gauge-like visualization
    colors = ['#ff4444', '#ffaa00', '#aaff00', '#44ff44']
    boundaries = [0, 0.6, 0.7, 0.8, 1.0]

    for i, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        ax2.barh(0, end - start, left=start, height=0.4, color=colors[i], alpha=0.3)

    ax2.barh(0, roc_auc, height=0.4, color='#2196F3', alpha=0.8)
    ax2.axvline(x=roc_auc, color='#1565C0', linewidth=3)
    ax2.text(roc_auc, 0.35, f'{roc_auc:.4f}', ha='center', va='bottom', fontsize=14, fontweight='bold')

    ax2.set_xlim([0, 1])
    ax2.set_ylim([-0.5, 0.8])
    ax2.set_xlabel('Score', fontsize=11)
    ax2.set_title('ROC-AUC Score', fontsize=12, fontweight='bold')
    ax2.set_yticks([])

    # Add reference labels
    ax2.text(0.3, -0.35, 'Poor\n(<0.6)', ha='center', fontsize=9, color='#ff4444')
    ax2.text(0.65, -0.35, 'Fair\n(0.6-0.7)', ha='center', fontsize=9, color='#ffaa00')
    ax2.text(0.75, -0.35, 'Good\n(0.7-0.8)', ha='center', fontsize=9, color='#aaff00')
    ax2.text(0.9, -0.35, 'Excellent\n(>0.8)', ha='center', fontsize=9, color='#44ff44')

    # Plot 3: Metrics at Optimal Threshold (Bar chart)
    ax3 = fig.add_subplot(2, 2, 3)
    y_pred_optimal = (y_probs >= optimal_threshold).astype(int)

    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    metric_values = [
        accuracy_score(y_test, y_pred_optimal),
        precision_score(y_test, y_pred_optimal, zero_division=0),
        recall_score(y_test, y_pred_optimal, zero_division=0),
        f1_score(y_test, y_pred_optimal, zero_division=0)
    ]

    bars = ax3.bar(metric_names, metric_values, color=['#2196F3', '#4CAF50', '#FF9800', '#9C27B0'],
                   edgecolor='black', linewidth=1.2)

    for bar, val in zip(bars, metric_values):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{val:.1%}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    ax3.set_ylim([0, 1.15])
    ax3.set_ylabel('Score', fontsize=11)
    ax3.set_title(f'Metrics at Optimal Threshold ({optimal_threshold:.2f})', fontsize=12, fontweight='bold')
    ax3.grid(axis='y', alpha=0.3)

    # Plot 4: Class Distribution and Predictions
    ax4 = fig.add_subplot(2, 2, 4)

    y_pred_optimal = (y_probs >= optimal_threshold).astype(int)

    actual_counts = pd.Series(y_test).value_counts().sort_index()
    pred_counts = pd.Series(y_pred_optimal).value_counts().sort_index()

    x = np.arange(2)
    width = 0.35

    bars1 = ax4.bar(x - width/2, [actual_counts.get(0, 0), actual_counts.get(1, 0)],
                    width, label='Actual', color='#2196F3', edgecolor='black')
    bars2 = ax4.bar(x + width/2, [pred_counts.get(0, 0), pred_counts.get(1, 0)],
                    width, label='Predicted', color='#FF9800', edgecolor='black')

    ax4.set_xticks(x)
    ax4.set_xticklabels(['Not Churned (0)', 'Churned (1)'])
    ax4.set_ylabel('Count', fontsize=11)
    ax4.set_title('Actual vs Predicted Distribution', fontsize=12, fontweight='bold')
    ax4.legend()
    ax4.grid(axis='y', alpha=0.3)

    # Add count labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2, height, f'{int(height)}',
                    ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    return fig


def create_lift_and_gain_charts(y_test: pd.Series, y_probs: np.ndarray):
    """
    Create insightful lift and cumulative gain charts with decile analysis.
    """
    df = pd.DataFrame({'actual': y_test.values, 'prob': y_probs})
    df = df.sort_values(by='prob', ascending=False).reset_index(drop=True)

    df['cumulative_actual'] = df['actual'].cumsum()
    total_positives = df['actual'].sum()
    total_records = len(df)
    base_rate = total_positives / total_records

    df['percent_records'] = (df.index + 1) / total_records
    df['cumulative_gain'] = df['cumulative_actual'] / total_positives
    df['lift'] = df['cumulative_gain'] / df['percent_records']

    # Calculate decile metrics
    n_deciles = 10
    decile_size = total_records // n_deciles
    decile_metrics = []

    for i in range(n_deciles):
        start_idx = i * decile_size
        end_idx = (i + 1) * decile_size if i < n_deciles - 1 else total_records
        decile_df = df.iloc[start_idx:end_idx]

        decile_positives = decile_df['actual'].sum()
        decile_rate = decile_positives / len(decile_df)
        cumulative_positives = df.iloc[:end_idx]['actual'].sum()
        cumulative_gain = cumulative_positives / total_positives
        lift = decile_rate / base_rate

        decile_metrics.append({
            'decile': i + 1,
            'positives': decile_positives,
            'response_rate': decile_rate,
            'cumulative_gain': cumulative_gain,
            'lift': lift
        })

    decile_df = pd.DataFrame(decile_metrics)

    # Create figure with 4 subplots
    fig = plt.figure(figsize=(16, 12))

    # Plot 1: Cumulative Gains Chart
    ax1 = fig.add_subplot(2, 2, 1)
    ax1.fill_between(df['percent_records'] * 100, df['cumulative_gain'] * 100,
                     alpha=0.3, color='#2196F3')
    ax1.plot(df['percent_records'] * 100, df['cumulative_gain'] * 100,
             color='#1565C0', linewidth=2.5, label='Model')
    ax1.plot([0, 100], [0, 100], 'r--', linewidth=2, label='Random (Baseline)')
    ax1.plot([0, base_rate * 100, 100], [0, 100, 100], 'g--', linewidth=2,
             label='Perfect Model', alpha=0.7)

    # Add key insight annotations
    key_percentiles = [10, 20, 30, 50]
    for pct in key_percentiles:
        idx = int(len(df) * pct / 100) - 1
        gain = df.iloc[idx]['cumulative_gain'] * 100
        ax1.scatter([pct], [gain], color='#1565C0', s=80, zorder=5)
        ax1.annotate(f'Top {pct}%\ncaptures {gain:.0f}%',
                    xy=(pct, gain), xytext=(pct + 5, gain - 8),
                    fontsize=9, ha='left',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

    ax1.set_xlabel('% of Customers Contacted (sorted by probability)', fontsize=11)
    ax1.set_ylabel('% of Churners Captured', fontsize=11)
    ax1.set_title('Cumulative Gains Chart', fontsize=13, fontweight='bold')
    ax1.legend(loc='lower right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim([0, 100])
    ax1.set_ylim([0, 105])

    # Plot 2: Lift Chart
    ax2 = fig.add_subplot(2, 2, 2)
    ax2.fill_between(df['percent_records'] * 100, df['lift'], 1,
                     where=(df['lift'] > 1), alpha=0.3, color='#4CAF50', interpolate=True)
    ax2.fill_between(df['percent_records'] * 100, df['lift'], 1,
                     where=(df['lift'] <= 1), alpha=0.3, color='#f44336', interpolate=True)
    ax2.plot(df['percent_records'] * 100, df['lift'], color='#2E7D32', linewidth=2.5, label='Model Lift')
    ax2.axhline(y=1, color='red', linestyle='--', linewidth=2, label='No Lift (Random)')

    # Annotate first few deciles
    for i in range(min(3, n_deciles)):
        pct = (i + 1) * 10
        lift_val = decile_df.iloc[i]['lift']
        ax2.scatter([pct], [lift_val], color='#2E7D32', s=80, zorder=5)
        ax2.annotate(f'{lift_val:.2f}x', xy=(pct, lift_val), xytext=(pct + 2, lift_val + 0.1),
                    fontsize=10, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8))

    ax2.set_xlabel('% of Customers Contacted', fontsize=11)
    ax2.set_ylabel('Lift (vs Random)', fontsize=11)
    ax2.set_title('Lift Chart', fontsize=13, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim([0, 100])

    # Plot 3: Decile Response Rate
    ax3 = fig.add_subplot(2, 2, 3)
    colors = ['#1a5276' if x > base_rate else '#c0392b' for x in decile_df['response_rate']]
    bars = ax3.bar(decile_df['decile'], decile_df['response_rate'] * 100,
                   color=colors, edgecolor='black', linewidth=1)
    ax3.axhline(y=base_rate * 100, color='red', linestyle='--', linewidth=2,
                label=f'Overall Rate: {base_rate*100:.1f}%')

    # Add value labels on bars
    for bar, rate in zip(bars, decile_df['response_rate']):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2, height + 1, f'{rate*100:.1f}%',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax3.set_xlabel('Decile (1=Highest Risk)', fontsize=11)
    ax3.set_ylabel('Churn Rate (%)', fontsize=11)
    ax3.set_title('Churn Rate by Decile', fontsize=13, fontweight='bold')
    ax3.legend(loc='upper right', fontsize=10)
    ax3.grid(axis='y', alpha=0.3)
    ax3.set_xticks(range(1, 11))

    # Plot 4: Decile Analysis Table as visual
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.axis('off')

    # Create table data
    table_data = []
    for _, row in decile_df.iterrows():
        table_data.append([
            f"{int(row['decile'])}",
            f"{int(row['positives'])}",
            f"{row['response_rate']*100:.1f}%",
            f"{row['cumulative_gain']*100:.1f}%",
            f"{row['lift']:.2f}x"
        ])

    columns = ['Decile', 'Churners', 'Churn Rate', 'Cum. Gain', 'Lift']

    table = ax4.table(cellText=table_data, colLabels=columns,
                      loc='center', cellLoc='center',
                      colColours=['#2196F3'] * 5)
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.8)

    # Style header row
    for i in range(len(columns)):
        table[(0, i)].set_text_props(color='white', fontweight='bold')

    # Color code lift column
    for i in range(1, len(table_data) + 1):
        lift_val = decile_df.iloc[i-1]['lift']
        if lift_val > 1.5:
            table[(i, 4)].set_facecolor('#c8e6c9')
        elif lift_val < 1:
            table[(i, 4)].set_facecolor('#ffcdd2')

    ax4.set_title('Decile Analysis Summary', fontsize=13, fontweight='bold', pad=20)

    # Add insight text
    top_decile_gain = decile_df.iloc[0]['cumulative_gain'] * 100
    top_2_decile_gain = decile_df.iloc[1]['cumulative_gain'] * 100
    insight_text = (
        f"Key Insights:\n"
        f"- Top 10% of customers (by risk score) contain {top_decile_gain:.0f}% of all churners\n"
        f"- Top 20% of customers contain {top_2_decile_gain:.0f}% of all churners\n"
        f"- Overall churn rate: {base_rate*100:.1f}%"
    )
    fig.text(0.75, 0.08, insight_text, ha='center', va='top', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    plt.tight_layout(rect=[0, 0.12, 1, 1])
    return fig
