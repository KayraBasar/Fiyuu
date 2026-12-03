"""Yerel veri seti yükleme, katı eğitim/test ayrımı ve çoklu ML model karşılaştırması."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config_manager import DATASET_DIR, MODELS_DIR, ConfigManager
from src.ml.features import (
    FEATURE_NAMES,
    augment_training_audio,
    extract_feature_dict,
    fix_audio_length,
)

ACTIVE_MODEL_PATH = MODELS_DIR / "active_model.joblib"
ALL_MODELS_PATH = MODELS_DIR / "all_models.joblib"
REPORT_PATH = MODELS_DIR / "training_report.json"
FEATURES_CSV_PATH = DATASET_DIR / "features_dataset.csv"


def build_candidate_pipelines(n_train_samples: int) -> dict[str, Pipeline]:
    """Her biri kendi `StandardScaler` adımını içeren aday ML boru hatlarını döndürür."""
    k_neighbors = max(1, min(5, n_train_samples // 2))
    return {
        "Dummy_Baseline": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "Logistic_Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1200, C=1.0, class_weight="balanced", random_state=42
                    ),
                ),
            ]
        ),
        "KNN": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=k_neighbors, weights="distance")),
            ]
        ),
        "SVM_RBF": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        C=5.0,
                        gamma="scale",
                        probability=True,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Random_Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=250,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Extra_Trees": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    ExtraTreesClassifier(
                        n_estimators=250,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "MLP_NeuralNet": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    MLPClassifier(
                        hidden_layer_sizes=(128, 64),
                        activation="relu",
                        alpha=1e-3,
                        max_iter=600,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }


def scan_wav_records(
    config: ConfigManager,
    dataset_dir: Path = DATASET_DIR,
) -> list[dict[str, Any]]:
    """Kayıtlı tüm WAV dosyalarını tarar ve üst-veri listesi döndürür."""
    records: list[dict[str, Any]] = []
    for cmd in config.commands:
        folder = dataset_dir / cmd["id"]
        if not folder.exists():
            continue
        for wav_path in sorted(folder.glob("*.wav")):
            records.append(
                {
                    "file_path": wav_path,
                    "label": cmd["id"],
                    "command_name": cmd["name"],
                    "is_background": bool(cmd.get("is_background", False)),
                }
            )
    return records


def train_and_compare_models(
    config: ConfigManager | None = None,
    dataset_dir: Path = DATASET_DIR,
    models_dir: Path = MODELS_DIR,
    test_size: float = 0.20,
    use_augmentation: bool = True,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Veri setini eğitim/test olarak ayırır, öznitelikleri çıkarır ve 7 modeli karşılaştırır.

    ML Best Practices kuralı gereği:
    1. Veri seti ÖNCE Stratified Train/Test olarak bölünür.
    2. Veri çoğaltma (augmentation) YALNIZCA eğitim (train) seslerine uygulanır.
    3. Ölçekleme (`StandardScaler`) her modelin `Pipeline` nesnesi içinde yalnızca eğitim verisine fit edilir.
    """

    def notify(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    if config is None:
        config = ConfigManager()

    sr = int(config.settings.get("sample_rate", 22050))
    duration_sec = float(config.settings.get("record_duration_sec", 2.0))

    notify("Veri seti klasörleri taranıyor...")
    records = scan_wav_records(config, dataset_dir=dataset_dir)
    if not records:
        raise ValueError(
            "Veri setinde henüz hiç .wav kaydı bulunamadı. Önce Kayıt Stüdyosu'ndan kayıt alın."
        )

    df_meta = pd.DataFrame(records)
    class_counts = df_meta["label"].value_counts()
    valid_classes = class_counts[class_counts >= 4].index.tolist()

    if len(valid_classes) < 2:
        raise ValueError(
            "Eğitim ve doğrulama ayrımı için en az 2 farklı sınıfta en az 4'er kayıt bulunmalıdır."
        )

    df_valid = df_meta[df_meta["label"].isin(valid_classes)].reset_index(drop=True)
    labels_ordered = [c["id"] for c in config.commands if c["id"] in valid_classes]

    # KATI KURAL: Öznitelik ölçekleme ve veri çoğaltmadan ÖNCE Train/Test bölünmesi!
    train_df, test_df = train_test_split(
        df_valid,
        test_size=test_size,
        stratify=df_valid["label"],
        random_state=42,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    rng = np.random.default_rng(42)
    raw_csv_rows: list[dict[str, Any]] = []
    X_train_list: list[list[float]] = []
    y_train_list: list[str] = []

    notify(f"Eğitim verisi öznitelikleri çıkarılıyor ({len(train_df)} ham kayıt)...")
    for _, row in train_df.iterrows():
        wav_path: Path = row["file_path"]
        y_audio, file_sr = sf.read(str(wav_path), dtype="float32")
        if y_audio.ndim > 1:
            y_audio = np.mean(y_audio, axis=1)
        if file_sr != sr:
            import librosa

            y_audio = librosa.resample(y_audio, orig_sr=file_sr, target_sr=sr)
        y_audio = fix_audio_length(y_audio, sr=sr, duration_sec=duration_sec)

        feat_dict = extract_feature_dict(y_audio, sr=sr, duration_sec=duration_sec)
        X_train_list.append([feat_dict[f] for f in FEATURE_NAMES])
        y_train_list.append(row["label"])

        raw_csv_rows.append(
            {
                "file_name": wav_path.name,
                "label": row["label"],
                "command_name": row["command_name"],
                "split": "train",
                **feat_dict,
            }
        )

        if use_augmentation:
            for aug_audio in augment_training_audio(y_audio, sr=sr, rng=rng):
                aug_dict = extract_feature_dict(
                    aug_audio, sr=sr, duration_sec=duration_sec
                )
                X_train_list.append([aug_dict[f] for f in FEATURE_NAMES])
                y_train_list.append(row["label"])

    X_test_list: list[list[float]] = []
    y_test_list: list[str] = []

    notify(f"Test verisi öznitelikleri çıkarılıyor ({len(test_df)} kayıt)...")
    for _, row in test_df.iterrows():
        wav_path = row["file_path"]
        y_audio, file_sr = sf.read(str(wav_path), dtype="float32")
        if y_audio.ndim > 1:
            y_audio = np.mean(y_audio, axis=1)
        if file_sr != sr:
            import librosa

            y_audio = librosa.resample(y_audio, orig_sr=file_sr, target_sr=sr)
        y_audio = fix_audio_length(y_audio, sr=sr, duration_sec=duration_sec)

        feat_dict = extract_feature_dict(y_audio, sr=sr, duration_sec=duration_sec)
        X_test_list.append([feat_dict[f] for f in FEATURE_NAMES])
        y_test_list.append(row["label"])

        raw_csv_rows.append(
            {
                "file_name": wav_path.name,
                "label": row["label"],
                "command_name": row["command_name"],
                "split": "test",
                **feat_dict,
            }
        )

    # Notebook ve keşifsel veri analizi (EDA) için ölçeklenmemiş öznitelik tablosunu kaydet
    dataset_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(raw_csv_rows).to_csv(dataset_dir / "features_dataset.csv", index=False)

    X_train = np.asarray(X_train_list, dtype=np.float32)
    y_train = np.asarray(y_train_list)
    X_test = np.asarray(X_test_list, dtype=np.float32)
    y_test = np.asarray(y_test_list)

    min_train_per_class = int(pd.Series(y_train).value_counts().min())
    cv_splits = max(2, min(5, min_train_per_class))
    skf = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)

    candidates = build_candidate_pipelines(n_train_samples=len(X_train))
    results: list[dict[str, Any]] = []
    fitted_bundles: dict[str, dict[str, Any]] = {}

    for model_name, pipeline in candidates.items():
        notify(f"Model eğitiliyor ve doğrulanıyor: {model_name} ...")
        cv_scores = cross_val_score(
            pipeline, X_train, y_train, cv=skf, scoring="f1_macro"
        )
        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_time_sec = time.perf_counter() - t0

        t_inf0 = time.perf_counter()
        y_pred = pipeline.predict(X_test)
        inf_ms_per_sample = ((time.perf_counter() - t_inf0) * 1000.0) / max(
            1, len(X_test)
        )

        acc = float(accuracy_score(y_test, y_pred))
        f1_mac = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        f1_w = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        cm = confusion_matrix(y_test, y_pred, labels=labels_ordered).tolist()
        cls_rep = classification_report(
            y_test, y_pred, labels=labels_ordered, output_dict=True, zero_division=0
        )

        entry = {
            "model_name": model_name,
            "is_baseline": model_name == "Dummy_Baseline",
            "cv_f1_macro_mean": float(np.mean(cv_scores)),
            "cv_f1_macro_std": float(np.std(cv_scores)),
            "test_accuracy": acc,
            "test_f1_macro": f1_mac,
            "test_f1_weighted": f1_w,
            "train_time_sec": round(train_time_sec, 4),
            "inference_ms": round(inf_ms_per_sample, 4),
            "confusion_matrix": cm,
            "classification_report": cls_rep,
        }
        results.append(entry)
        fitted_bundles[model_name] = {
            "model_name": model_name,
            "pipeline": pipeline,
            "feature_names": FEATURE_NAMES,
            "classes": labels_ordered,
            "sample_rate": sr,
            "duration_sec": duration_sec,
            "metrics": entry,
        }

    # En iyi modeli (Dummy hariç) Macro-F1 -> CV Macro-F1 -> Accuracy sırasıyla seç
    non_dummy = [r for r in results if not r["is_baseline"]]
    non_dummy.sort(
        key=lambda r: (
            r["test_f1_macro"],
            r["cv_f1_macro_mean"],
            r["test_accuracy"],
            -r["inference_ms"],
        ),
        reverse=True,
    )
    best_model_name = non_dummy[0]["model_name"]

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted_bundles, models_dir / "all_models.joblib")
    joblib.dump(fitted_bundles[best_model_name], models_dir / "active_model.joblib")

    report = {
        "best_model": best_model_name,
        "active_model": best_model_name,
        "num_classes": len(labels_ordered),
        "classes": labels_ordered,
        "num_raw_samples": int(len(df_valid)),
        "num_train_samples_effective": int(len(X_train)),
        "num_test_samples": int(len(X_test)),
        "use_augmentation": use_augmentation,
        "models": results,
    }
    with (models_dir / "training_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    notify(f"Eğitim tamamlandı! Seçilen en iyi model: {best_model_name}")
    return report


def set_active_model(
    model_name: str,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Kaydedilmiş aday modeller arasından istenen modeli canlı kullanım için aktif eder."""
    all_path = models_dir / "all_models.joblib"
    report_path = models_dir / "training_report.json"
    if not all_path.exists():
        raise FileNotFoundError("Önce modelleri eğitmeniz gerekiyor.")

    bundles: dict[str, dict[str, Any]] = joblib.load(all_path)
    if model_name not in bundles:
        raise KeyError(f"Model bulunamadı: {model_name}")

    joblib.dump(bundles[model_name], models_dir / "active_model.joblib")
    if report_path.exists():
        with report_path.open("r", encoding="utf-8") as f:
            rep = json.load(f)
        rep["active_model"] = model_name
        with report_path.open("w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
    return bundles[model_name]["metrics"]
