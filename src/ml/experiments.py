"""Çoklu K Öznitelik Tarama (Multi-K Sweep) Deney Motoru (Yönerge Bölüm 10)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.model_selection import train_test_split

from src.config_manager import DATASET_DIR, PROJECT_ROOT, ConfigManager
from src.ml.features import FEATURE_NAMES, PATTERN_FEATURE_NAMES
from src.ml.trainer import (
    SEED,
    evaluate_tid_classifiers_on_split,
    extract_features_for_split,
    normalize_features,
    prepare_valid_dataframe,
    run_tid_feature_selection,
    set_seed,
)
from utils.io_helpers import get_timestamp


def run_multi_k_sweep(
    k_values: Sequence[int] = (6, 9, 12, 15, 18),
    config: ConfigManager | None = None,
    dataset_dir: Path = DATASET_DIR,
    results_base_dir: Path = PROJECT_ROOT,
    scm_dl_epochs: int = 100,
    boruta_max_iter: int = 35,
    test_size: float = 0.20,
    use_augmentation: bool = True,
    pitch_invariant_only: bool = True,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Tek sabit sızıntısız eğitim/test ayrımı üzerinde birden fazla `K` için 9×5 taraması yapar."""

    def notify(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    if config is None:
        config = ConfigManager()

    set_seed(SEED)
    sr = int(config.settings.get("sample_rate", 22050))
    duration_sec = float(config.settings.get("record_duration_sec", 2.0))
    active_features = PATTERN_FEATURE_NAMES if pitch_invariant_only else FEATURE_NAMES

    valid_ks = [int(k) for k in k_values if 3 <= int(k) <= len(active_features)]
    if not valid_ks:
        raise ValueError("Geçerli K değeri bulunamadı (3 <= K <= toplam öznitelik sayısı).")

    df_valid, labels_ordered, _ = prepare_valid_dataframe(config, dataset_dir)
    train_df, test_df = train_test_split(
        df_valid,
        test_size=test_size,
        stratify=df_valid["branch_id"],
        random_state=SEED,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    rng = np.random.default_rng(SEED)
    notify("Çoklu K Taraması: Öznitelikler tek seferde çıkarılıyor...")
    X_train, y_train, _, _ = extract_features_for_split(
        train_df, active_features, sr, duration_sec, "train", use_augmentation, rng
    )
    X_test, y_test, _, _ = extract_features_for_split(
        test_df, active_features, sr, duration_sec, "test", False, None
    )

    X_train_norm, scaler = normalize_features(X_train)
    X_test_norm = np.clip(scaler.transform(X_test), 0.0, 1.0).astype(np.float32)
    X_train_norm = X_train_norm.astype(np.float32)

    timestamp = get_timestamp()
    sweep_dir = results_base_dir / "Results_Sweep"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = str(sweep_dir / f"Figures_{timestamp}")

    all_rows: list[dict[str, Any]] = []
    for k in valid_ks:
        notify(f"[Multi-K Sweep] K={k} için 9 öznitelik seçici ve 5 sınıflandırıcı çalıştırılıyor...")
        selected_features = run_tid_feature_selection(
            X_train_norm,
            y_train,
            active_features,
            k=k,
            figures_dir=fig_dir,
            boruta_max_iter=boruta_max_iter,
        )
        entries, _, _ = evaluate_tid_classifiers_on_split(
            X_train_norm=X_train_norm,
            y_train=y_train,
            X_test_norm=X_test_norm,
            y_test=y_test,
            selected_features=selected_features,
            active_features=active_features,
            labels_ordered=labels_ordered,
            k=k,
            scm_dl_epochs=scm_dl_epochs,
            save_artifacts=False,
        )
        for e in entries:
            all_rows.append(
                {
                    "K": k,
                    "Classifier": e["classifier"],
                    "FeatureSelector": e["feature_selector"],
                    "Test_Accuracy": e["test_accuracy"],
                    "Macro_Precision": e["test_precision_macro"],
                    "Macro_Recall": e["test_recall_macro"],
                    "Macro_F1": e["test_f1_macro"],
                    "Weighted_F1": e["test_f1_weighted"],
                    "Inference_ms": e["inference_ms"],
                }
            )

    df_sweep = pd.DataFrame(all_rows)
    csv_path = sweep_dir / f"multi_k_summary_{timestamp}.csv"
    df_sweep.to_csv(csv_path, sep=";", index=False)

    # K değerine göre sınıflandırıcıların en iyi Macro-F1 ve Accuracy eğrisini çiz
    fig = Figure(figsize=(10, 5.5), dpi=120)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    grouped = (
        df_sweep.groupby(["K", "Classifier"])["Macro_F1"].max().reset_index()
    )
    for clf_name in ["SCM_DL", "RFC", "ETC", "SVC", "DTC"]:
        sub = grouped[grouped["Classifier"] == clf_name].sort_values("K")
        if not sub.empty:
            ax.plot(
                sub["K"],
                sub["Macro_F1"] * 100.0,
                marker="o",
                linewidth=2.2 if clf_name == "SCM_DL" else 1.6,
                label=clf_name,
            )
    ax.set_title("Seçilen Öznitelik Sayısına (K) Göre En İyi Macro-F1 (%) Performansı")
    ax.set_xlabel("Seçilen Öznitelik Sayısı (K)")
    ax.set_ylabel("En İyi Test Macro-F1 (%)")
    ax.set_xticks(valid_ks)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="best")
    fig.tight_layout()
    plot_path = sweep_dir / f"accuracy_f1_vs_k_{timestamp}.png"
    fig.savefig(plot_path)

    best_row = df_sweep.sort_values(["Macro_F1", "Test_Accuracy"], ascending=False).iloc[0].to_dict()
    return {
        "k_values": valid_ks,
        "csv_path": str(csv_path),
        "plot_path": str(plot_path),
        "best": best_row,
        "total_runs": len(df_sweep),
    }
