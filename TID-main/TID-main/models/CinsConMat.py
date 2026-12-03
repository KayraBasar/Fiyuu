import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def CinsRocRecPrec(conMat):
    """Çok sınıflı (10+ sınıf destekli) Precision, Recall, F1 ve yaklaşık ROC hesabı."""
    num_classes = conMat.shape[0]

    precision = []
    recall = []
    f1_list = []
    tpr = []
    fpr = []

    for i in range(num_classes):
        tp = conMat[i, i]
        fn = conMat[i, :].sum() - tp
        fp = conMat[:, i].sum() - tp
        tn = conMat.sum() - (tp + fn + fp)

        precision_i = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall_i = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score_i = (
            2 * (precision_i * recall_i) / (precision_i + recall_i)
            if (precision_i + recall_i) > 0
            else 0.0
        )

        precision.append(precision_i)
        recall.append(recall_i)
        f1_list.append(f1_score_i)

        tpr_i = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr_i = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        tpr.append(tpr_i)
        fpr.append(fpr_i)

    macro_precision = float(np.mean(precision)) if precision else 0.0
    macro_recall = float(np.mean(recall)) if recall else 0.0
    macro_f1 = float(np.mean(f1_list)) if f1_list else 0.0

    total_sum = float(np.sum(conMat))
    micro_precision = float(np.sum(conMat.diagonal()) / total_sum) if total_sum > 0 else 0.0
    micro_recall = micro_precision
    micro_f1 = micro_precision

    support = conMat.sum(axis=1)
    if np.sum(support) > 0:
        weighted_precision = float(np.average(precision, weights=support))
        weighted_recall = float(np.average(recall, weights=support))
        weighted_f1 = float(np.average(f1_list, weights=support))
    else:
        weighted_precision = weighted_recall = weighted_f1 = 0.0

    print(f"Precision (Macro): {macro_precision:.2f}")
    print(f"Recall (Macro): {macro_recall:.2f}")
    print(f"F1-Score (Macro): {macro_f1:.2f}")

    print(f"Precision (Micro): {micro_precision:.2f}")
    print(f"Recall (Micro): {micro_recall:.2f}")
    print(f"F1-Score (Micro): {micro_f1:.2f}")

    print(f"Precision (Weighted): {weighted_precision:.2f}")
    print(f"Recall (Weighted): {weighted_recall:.2f}")
    print(f"F1-Score (Weighted): {weighted_f1:.2f}")

    # Thread-safe Figure ve dinamik renk paleti (10+ ıslık sınıfı için IndexError önlenir)
    fig = Figure(figsize=(7, 5.5), dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)

    import matplotlib as mpl

    cmap = mpl.colormaps["tab20"]
    for i in range(num_classes):
        ax.scatter(fpr[i], tpr[i], color=cmap(i % 20), s=55, label=f"Class {i}")

    ax.plot([0, 1], [0, 1], "k--", lw=1.5)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Approximate ROC Points from Confusion Matrix")
    ax.legend(loc="lower right", fontsize=8, ncol=2 if num_classes > 8 else 1)
    fig.tight_layout()
    return fig
