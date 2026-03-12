# plot_results.py
"""
Plotting script for one-sided benchmark results.

Generates visualizations comparing models and pooling methods (mean vs CLS):
1. ROC Curves (all models × pooling methods)
2. Confusion Matrices
3. Model + Pooling Comparison Bar Chart
4. Mean vs CLS Comparison (paired bars per model)
5. Precision-Recall Curves
6. Performance Summary Table
7. Score Distributions (impairment probability by class)
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve, auc, confusion_matrix, precision_recall_curve,
    accuracy_score, f1_score, roc_auc_score,
)
import joblib

import config
from models import MODEL_REGISTRY


plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _run_label(model_name: str, pooling: str) -> str:
    return f"{model_name} [{pooling}]"


def load_predictions(model_id: str, pooling: str):
    """Load saved predictions for a (model, pooling) run."""
    safe_name = model_id.replace("/", "__")
    pred_path = os.path.join(
        config.OUTPUT_DIR, "predictions",
        f"{safe_name}_{pooling}_predictions.npz"
    )
    if not os.path.exists(pred_path):
        print(f"Warning: Predictions not found at {pred_path}")
        return None

    data = np.load(pred_path, allow_pickle=True)
    result = {key: data[key] for key in data.files}

    # Normalise key names
    result.setdefault('y_test',      result.get('y_test_true'))
    result.setdefault('y_test_pred', result.get('y_test_pred'))
    result.setdefault('y_test_prob', result.get('scores_test'))
    return result


def _all_runs():
    """Yield (entry, pooling) for every combination to plot."""
    for entry in MODEL_REGISTRY:
        for pooling in config.POOLING_METHODS:
            yield entry, pooling


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 1: ROC Curves
# ─────────────────────────────────────────────────────────────────────────────
def plot_roc_curves(save_path: str = None):
    n_runs = len(MODEL_REGISTRY) * len(config.POOLING_METHODS)
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, n_runs))

    for i, (entry, pooling) in enumerate(_all_runs()):
        preds = load_predictions(entry["model_id"], pooling)
        if preds is None:
            continue
        fpr, tpr, _ = roc_curve(preds['y_test'], preds['y_test_prob'])
        roc_auc = auc(fpr, tpr)
        label = _run_label(entry["model_name"], pooling)
        style = "-" if pooling == "mean" else "--"
        ax.plot(fpr, tpr, color=colors[i], lw=2, linestyle=style,
                label=f'{label} (AUC={roc_auc:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', lw=1, label='Random (AUC=0.500)')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curves — One-Sided (Test Set)', fontsize=14)
    ax.legend(loc='lower right', fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 2: Confusion Matrices
# ─────────────────────────────────────────────────────────────────────────────
def plot_confusion_matrices(save_path: str = None):
    runs = list(_all_runs())
    n_cols = 2
    n_rows = (len(runs) + 1) // 2

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 5 * n_rows))
    axes = axes.flatten() if len(runs) > 1 else [axes]

    for i, (entry, pooling) in enumerate(runs):
        preds = load_predictions(entry["model_id"], pooling)
        if preds is None:
            continue
        cm = confusion_matrix(preds['y_test'], preds['y_test_pred'])
        label = _run_label(entry["model_name"], pooling)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                    xticklabels=['NC (0)', 'Impaired (1)'],
                    yticklabels=['NC (0)', 'Impaired (1)'])
        axes[i].set_xlabel('Predicted', fontsize=10)
        axes[i].set_ylabel('Actual', fontsize=10)
        axes[i].set_title(label, fontsize=11)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle('Confusion Matrices — Test Set', fontsize=14, y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 3: Overall Model + Pooling Comparison Bar Chart
# ─────────────────────────────────────────────────────────────────────────────
def plot_model_comparison(save_path: str = None):
    rows = []
    for entry, pooling in _all_runs():
        preds = load_predictions(entry["model_id"], pooling)
        if preds is None:
            continue
        acc       = accuracy_score(preds['y_test'], preds['y_test_pred'])
        f1        = f1_score(preds['y_test'], preds['y_test_pred'])
        auc_score = roc_auc_score(preds['y_test'], preds['y_test_prob'])
        rows.append({
            'Run':      _run_label(entry["model_name"], pooling),
            'Accuracy': acc,
            'F1 Score': f1,
            'AUC':      auc_score,
        })

    df = pd.DataFrame(rows)
    x = np.arange(len(df))
    width = 0.25
    metrics = ['Accuracy', 'F1 Score', 'AUC']
    colors  = ['#2ecc71', '#3498db', '#e74c3c']

    fig, ax = plt.subplots(figsize=(max(12, len(df) * 1.5), 6))
    for i, (metric, color) in enumerate(zip(metrics, colors)):
        bars = ax.bar(x + i * width, df[metric].values, width, label=metric,
                      color=color, alpha=0.8)
        for bar, val in zip(bars, df[metric].values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f'{val:.3f}', ha='center', va='bottom', fontsize=8)

    ax.set_xlabel('Model [pooling]', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Comparison — One-Sided (Test Set)', fontsize=14)
    ax.set_xticks(x + width)
    ax.set_xticklabels(df['Run'], rotation=20, ha='right', fontsize=9)
    ax.legend(loc='lower right')
    ax.set_ylim([0, 1.15])
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 4: Mean vs CLS Head-to-Head (one group per model)
# ─────────────────────────────────────────────────────────────────────────────
def plot_pooling_comparison(save_path: str = None):
    """Side-by-side comparison of mean vs CLS pooling per model."""
    if len(config.POOLING_METHODS) < 2:
        print("Only one pooling method configured — skipping pooling comparison plot.")
        return None

    model_names = [e["model_name"] for e in MODEL_REGISTRY]
    x = np.arange(len(model_names))
    width = 0.35

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)
    metrics = ['Accuracy', 'F1 Score', 'AUC']
    metric_keys = ['accuracy', 'f1', 'auc']

    # Build data dict: {pooling: {metric: [values per model]}}
    data = {}
    for pooling in config.POOLING_METHODS:
        data[pooling] = {m: [] for m in metric_keys}
        for entry in MODEL_REGISTRY:
            preds = load_predictions(entry["model_id"], pooling)
            if preds is None:
                data[pooling]['accuracy'].append(0)
                data[pooling]['f1'].append(0)
                data[pooling]['auc'].append(0)
            else:
                data[pooling]['accuracy'].append(accuracy_score(preds['y_test'], preds['y_test_pred']))
                data[pooling]['f1'].append(f1_score(preds['y_test'], preds['y_test_pred']))
                data[pooling]['auc'].append(roc_auc_score(preds['y_test'], preds['y_test_prob']))

    pooling_colors = {'mean': '#3498db', 'cls': '#e74c3c'}
    other_colors   = plt.cm.Set2(np.linspace(0, 1, len(config.POOLING_METHODS)))

    for ax_i, (ax, metric_label, metric_key) in enumerate(zip(axes, metrics, metric_keys)):
        offsets = np.linspace(-width / 2, width / 2, len(config.POOLING_METHODS))
        for j, pooling in enumerate(config.POOLING_METHODS):
            color = pooling_colors.get(pooling, other_colors[j])
            bars  = ax.bar(x + offsets[j], data[pooling][metric_key],
                           width / len(config.POOLING_METHODS) * 1.8,
                           label=pooling, color=color, alpha=0.85)
            for bar, val in zip(bars, data[pooling][metric_key]):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=8)

        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=15, ha='right', fontsize=9)
        ax.set_ylabel(metric_label, fontsize=11)
        ax.set_title(metric_label, fontsize=12)
        ax.set_ylim([0, 1.1])
        ax.legend(title='Pooling', fontsize=9)
        ax.grid(True, alpha=0.3, axis='y')

    plt.suptitle('Mean Pooling vs CLS Token — Head-to-Head (Test Set)', fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 5: Precision-Recall Curves
# ─────────────────────────────────────────────────────────────────────────────
def plot_precision_recall_curves(save_path: str = None):
    n_runs = len(MODEL_REGISTRY) * len(config.POOLING_METHODS)
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = plt.cm.tab10(np.linspace(0, 1, n_runs))

    last_preds = None
    for i, (entry, pooling) in enumerate(_all_runs()):
        preds = load_predictions(entry["model_id"], pooling)
        if preds is None:
            continue
        last_preds = preds
        precision, recall, _ = precision_recall_curve(preds['y_test'], preds['y_test_prob'])
        pr_auc = auc(recall, precision)
        label  = _run_label(entry["model_name"], pooling)
        style  = "-" if pooling == "mean" else "--"
        ax.plot(recall, precision, color=colors[i], lw=2, linestyle=style,
                label=f'{label} (AP={pr_auc:.3f})')

    if last_preds is not None:
        baseline = np.sum(last_preds['y_test']) / len(last_preds['y_test'])
        ax.axhline(y=baseline, color='k', linestyle='--', lw=1,
                   label=f'Baseline (AP={baseline:.3f})')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curves — One-Sided (Test Set)', fontsize=14)
    ax.legend(loc='lower left', fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 6: Performance Summary Table
# ─────────────────────────────────────────────────────────────────────────────
def create_summary_table(save_path: str = None):
    rows = []
    for entry, pooling in _all_runs():
        preds = load_predictions(entry["model_id"], pooling)
        if preds is None:
            continue
        y_test = preds['y_test']
        y_pred = preds['y_test_pred']
        y_prob = preds['y_test_prob']

        acc = accuracy_score(y_test, y_pred)
        f1  = f1_score(y_test, y_pred)
        cm  = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        ppv         = tp / (tp + fp) if (tp + fp) > 0 else 0
        npv         = tn / (tn + fn) if (tn + fn) > 0 else 0
        auc_score   = roc_auc_score(y_test, y_prob)

        rows.append({
            'Model':       entry["model_name"],
            'Pooling':     pooling,
            'Accuracy':    f'{acc:.3f}',
            'F1 Score':    f'{f1:.3f}',
            'AUC':         f'{auc_score:.3f}',
            'Sensitivity': f'{sensitivity:.3f}',
            'Specificity': f'{specificity:.3f}',
            'PPV':         f'{ppv:.3f}',
            'NPV':         f'{npv:.3f}',
        })

    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(16, 2 + 0.5 * len(df)))
    ax.axis('off')
    table = ax.table(
        cellText=df.values, colLabels=df.columns,
        cellLoc='center', loc='center',
        colColours=['#f0f0f0'] * len(df.columns)
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)
    plt.title('Performance Summary — One-Sided (Test Set)', fontsize=14, pad=20)

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        csv_path = save_path.replace('.png', '.csv')
        df.to_csv(csv_path, index=False)
        print(f"Saved: {csv_path}")

    return fig, df


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 7: Score Distributions
# ─────────────────────────────────────────────────────────────────────────────
def plot_score_distributions(save_path: str = None):
    runs   = list(_all_runs())
    n_cols = 2
    n_rows = (len(runs) + 1) // 2

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 5 * n_rows))
    axes = axes.flatten() if len(runs) > 1 else [axes]

    for i, (entry, pooling) in enumerate(runs):
        preds = load_predictions(entry["model_id"], pooling)
        if preds is None:
            continue
        y_test = preds['y_test']
        scores = preds['y_test_prob']

        scores_nc       = scores[y_test == 0]
        scores_impaired = scores[y_test == 1]
        label           = _run_label(entry["model_name"], pooling)

        axes[i].hist(scores_nc, bins=20, alpha=0.6, color='#3498db',
                     label=f'NC (n={len(scores_nc)})', density=True)
        axes[i].hist(scores_impaired, bins=20, alpha=0.6, color='#e74c3c',
                     label=f'Impaired (n={len(scores_impaired)})', density=True)
        axes[i].axvline(x=0.5, color='black', linestyle='--', lw=2, label='Threshold (0.5)')
        axes[i].axvline(x=np.mean(scores_nc),       color='#3498db', lw=2, alpha=0.8)
        axes[i].axvline(x=np.mean(scores_impaired), color='#e74c3c', lw=2, alpha=0.8)

        axes[i].set_xlabel('Impairment Score (0=NC, 1=Impaired)', fontsize=10)
        axes[i].set_ylabel('Density', fontsize=10)
        axes[i].set_title(label, fontsize=11)
        axes[i].legend(loc='upper center', fontsize=9)
        axes[i].set_xlim([0, 1])
        axes[i].text(0.02, 0.95, f'NC mean: {np.mean(scores_nc):.3f}',
                     transform=axes[i].transAxes, fontsize=9, va='top',
                     color='#3498db', fontweight='bold')
        axes[i].text(0.02, 0.88, f'Impaired mean: {np.mean(scores_impaired):.3f}',
                     transform=axes[i].transAxes, fontsize=9, va='top',
                     color='#e74c3c', fontweight='bold')

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    plt.suptitle('Impairment Score Distributions by Class (Test Set)', fontsize=14, y=1.02)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def generate_all_plots():
    plots_dir = os.path.join(config.OUTPUT_DIR, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    print("=" * 70)
    print("GENERATING EVALUATION PLOTS (one-sided)")
    print("=" * 70)

    print("\n1. ROC Curves...")
    plot_roc_curves(os.path.join(plots_dir, "roc_curves.png"))

    print("\n2. Confusion Matrices...")
    plot_confusion_matrices(os.path.join(plots_dir, "confusion_matrices.png"))

    print("\n3. Model Comparison...")
    plot_model_comparison(os.path.join(plots_dir, "model_comparison.png"))

    print("\n4. Mean vs CLS Head-to-Head...")
    plot_pooling_comparison(os.path.join(plots_dir, "pooling_comparison.png"))

    print("\n5. Precision-Recall Curves...")
    plot_precision_recall_curves(os.path.join(plots_dir, "precision_recall_curves.png"))

    print("\n6. Summary Table...")
    create_summary_table(os.path.join(plots_dir, "summary_table.png"))

    print("\n7. Score Distributions...")
    plot_score_distributions(os.path.join(plots_dir, "score_distributions.png"))

    print("\n" + "=" * 70)
    print(f"All plots saved to: {plots_dir}")
    print("=" * 70)
    plt.show()


if __name__ == "__main__":
    generate_all_plots()
