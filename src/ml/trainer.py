"""TID-main (SCM-DL + 9 Öznitelik Seçici + 5 Sınıflandırıcı) ile Fiyuu Ses Hattı Entegrasyonu."""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import LeaveOneGroupOut, train_test_split

from src.config_manager import DATASET_DIR, MODELS_DIR, PROJECT_ROOT, ConfigManager
from src.ml.features import (
    FEATURE_NAMES,
    PATTERN_FEATURE_NAMES,
    augment_training_audio,
    extract_feature_dict,
    fix_audio_length,
)

# Hocanın TID-main paket dizinini Python yoluna ekle
TID_ROOT = PROJECT_ROOT / "TID-main" / "TID-main"
if str(TID_ROOT) not in sys.path:
    sys.path.insert(0, str(TID_ROOT))

from classifiers.factory import create_scm_dl_model, get_sklearn_classifiers  # noqa: E402
from config import LASSO_ALPHA, SEED  # noqa: E402
from data.loader import save_splits  # noqa: E402
from data.preprocessing import normalize_features  # noqa: E402
from evaluation.metrics import confusion_analysis  # noqa: E402
from evaluation.visualization import plot_feature_ranks  # noqa: E402
from feature_selection.boruta_selector import boruta_select  # noqa: E402
from feature_selection.lasso_selector import lasso_select  # noqa: E402
from feature_selection.rfe_selector import rfe_select_all  # noqa: E402
from feature_selection.statistical import select_kbest_all  # noqa: E402
from utils.io_helpers import create_results_dirs, get_timestamp  # noqa: E402
from utils.seed import set_seed  # noqa: E402

ACTIVE_MODEL_PATH = MODELS_DIR / "active_model.joblib"
ALL_MODELS_PATH = MODELS_DIR / "tid_registry.joblib"
REPORT_PATH = MODELS_DIR / "training_report.json"
FEATURES_CSV_PATH = DATASET_DIR / "features_dataset.csv"
TID_DATASET_DIR = PROJECT_ROOT / "DataSetFiyuu"

_PARTICIPANT_RE = re.compile(
    r"^(?P<pid>(?:[psu]\d+|user[_-]?\d+|participant[_-]?\d+))_",
    re.IGNORECASE,
)


def infer_participant_id(wav_path: Path) -> str:
    """Dosya adından katılımcı kimliğini çıkarır (örn. `P01_...` -> `P01`, yoksa `P01`)."""
    m = _PARTICIPANT_RE.match(wav_path.stem)
    if m:
        return m.group("pid").upper().replace("-", "").replace("_", "")
    return "P01"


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
                    "participant_id": infer_participant_id(wav_path),
                }
            )
    return records


def load_wav_fixed(wav_path: Path, sr: int = 22050, duration_sec: float = 2.0) -> np.ndarray:
    """WAV dosyasını mono float32 formatında okur ve sabit uzunluğa hizalar."""
    y_audio, file_sr = sf.read(str(wav_path), dtype="float32")
    if y_audio.ndim > 1:
        y_audio = np.mean(y_audio, axis=1)
    if file_sr != sr:
        import librosa

        y_audio = librosa.resample(y_audio, orig_sr=file_sr, target_sr=sr)
    return fix_audio_length(y_audio, sr=sr, duration_sec=duration_sec)


def extract_features_for_split(
    split_df: pd.DataFrame,
    active_features: list[str],
    sr: int,
    duration_sec: float,
    split_name: str,
    use_augmentation: bool = False,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], list[dict[str, Any]]]:
    """Bir veri bölümü (`train` veya `test`) için öznitelik matrisi ve CSV satırları üretir."""
    X_rows: list[list[float]] = []
    y_rows: list[int] = []
    raw_csv_rows: list[dict[str, Any]] = []
    tid_rows: list[dict[str, Any]] = []

    for _, row in split_df.iterrows():
        wav_path: Path = row["file_path"]
        y_audio = load_wav_fixed(wav_path, sr=sr, duration_sec=duration_sec)
        feat_dict = extract_feature_dict(y_audio, sr=sr, duration_sec=duration_sec)
        b_id = int(row["branch_id"])

        X_rows.append([feat_dict[f] for f in active_features])
        y_rows.append(b_id)

        raw_csv_rows.append(
            {
                "file_name": wav_path.name,
                "participant_id": row["participant_id"],
                "label": row["label"],
                "command_name": row["command_name"],
                "Branch": b_id,
                "split": split_name,
                **feat_dict,
            }
        )
        tid_rows.append({**{f: feat_dict[f] for f in active_features}, "Branch": b_id})

        if use_augmentation:
            for aug_audio in augment_training_audio(y_audio, sr=sr, rng=rng):
                aug_dict = extract_feature_dict(aug_audio, sr=sr, duration_sec=duration_sec)
                X_rows.append([aug_dict[f] for f in active_features])
                y_rows.append(b_id)

    return (
        np.asarray(X_rows, dtype=np.float32),
        np.asarray(y_rows, dtype=np.int32),
        raw_csv_rows,
        tid_rows,
    )


def run_tid_feature_selection(
    X_normalized: np.ndarray,
    y_train: np.ndarray,
    columns: list[str],
    k: int,
    figures_dir: str,
    boruta_max_iter: int = 50,
    notify: Callable[[str], None] | None = None,
) -> dict[str, list[int]]:
    """TID-main içerisindeki 9 öznitelik seçme yönteminin tamamını çalıştırır."""
    selected: dict[str, list[int]] = {}

    if notify:
        notify("TID Öznitelik Seçimi [1/4]: SelectKBest (chi2, ANOVA, MI)...")
    kbest_res = select_kbest_all(
        X_normalized, y_train, columns, k, figures_dir, plot_feature_ranks
    )
    for m_name, idxs in kbest_res.items():
        selected[m_name] = [int(i) for i in idxs]

    if notify:
        notify("TID Öznitelik Seçimi [2/4]: Lasso L1 seçimi...")
    lasso_idxs = lasso_select(
        X_normalized, y_train, columns, k, LASSO_ALPHA, figures_dir, plot_feature_ranks
    )
    selected["LassoKBest"] = [int(i) for i in lasso_idxs]

    if notify:
        notify("TID Öznitelik Seçimi [3/4]: Boruta (Random Forest Shadow)...")
    boruta_idxs = boruta_select(
        X_normalized,
        y_train,
        columns,
        k,
        figures_dir,
        plot_feature_ranks,
        max_iter=boruta_max_iter,
    )
    selected["BorutaKBest_RF"] = [int(i) for i in boruta_idxs]

    if notify:
        notify("TID Öznitelik Seçimi [4/4]: RFE (RFC, ETC, SVC, DTC)...")
    rfe_res = rfe_select_all(
        X_normalized, y_train, columns, k, figures_dir, plot_feature_ranks
    )
    for m_name, idxs in rfe_res.items():
        selected[m_name] = [int(i) for i in idxs]

    return selected


def _write_tid_feature_stats(
    selected_features: dict[str, list[int]],
    columns: list[str],
    results_file: str,
) -> tuple[list[int], list[int]]:
    """TID-main formatında Ortak (Intersection) ve Bileşke (Union) öznitelik kümelerini yazar."""
    shared_set: set[int] | None = None
    union_set: set[int] = set()

    with open(results_file, "a", encoding="utf-8") as f:
        f.write("===== SELECTED FEATURES with THEIR SELECTION METHOD ======\n")
        for key, indices in selected_features.items():
            idx_set = set(indices)
            shared_set = idx_set if shared_set is None else (shared_set & idx_set)
            union_set |= idx_set
            feat_names = [columns[i] for i in indices]
            f.write(f"Selected Features of {key}: {indices} -> {feat_names}\n")

        shared_list = sorted(shared_set or set())
        union_list = sorted(union_set)
        f.write(f"Ortak   Feature Set: {shared_list}\n")
        f.write(f"Bileske Feature Set: {union_list}\n")

    return shared_list, union_list


def evaluate_tid_classifiers_on_split(
    X_train_norm: np.ndarray,
    y_train: np.ndarray,
    X_test_norm: np.ndarray,
    y_test: np.ndarray,
    selected_features: dict[str, list[int]],
    active_features: list[str],
    labels_ordered: list[str],
    k: int,
    scm_dl_epochs: int = 120,
    confusions_dir: str | None = None,
    results_file: str | None = None,
    scm_weights_dir: Path | None = None,
    scaler: Any = None,
    sr: int = 22050,
    duration_sec: float = 2.0,
    save_artifacts: bool = True,
    notify: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, list[float]]]:
    """5 TID sınıflandırıcısını (`RFC, ETC, SVC, DTC, SCM_DL`) verilen 9 seçici kümesinde eğitir."""
    num_classes = len(labels_ordered)
    int_labels_all = list(range(num_classes))
    classifier_names = ["RFC", "ETC", "SVC", "DTC", "SCM_DL"]
    result_matrix: dict[str, list[float]] = {c: [] for c in classifier_names}
    combo_entries: list[dict[str, Any]] = []
    registry_combos: dict[str, dict[str, Any]] = {}

    if results_file:
        with open(results_file, "a", encoding="utf-8") as f:
            f.write("Classifier:        FeatureSelector:      Accuracy:\n")

    for clf_name in classifier_names:
        for method_name, feat_indices in selected_features.items():
            combo_id = f"{clf_name} | {method_name}"
            if notify:
                notify(f"TID Eğitiliyor: {combo_id} (k={k})...")

            X_tr_sub = X_train_norm[:, feat_indices]
            X_te_sub = X_test_norm[:, feat_indices]
            is_dl = clf_name == "SCM_DL"

            t0 = time.perf_counter()
            if is_dl:
                dl_model = create_scm_dl_model(
                    input_dim=k,
                    output_dim=num_classes,
                    epochs=scm_dl_epochs,
                    batch_size=min(32, max(4, len(X_tr_sub) // 2)),
                    verbose=0,
                )
                dl_model.train(X_tr_sub, y_train)
                train_sec = time.perf_counter() - t0

                t_inf = time.perf_counter()
                y_prob = dl_model.predict(X_te_sub)
                inf_ms = ((time.perf_counter() - t_inf) * 1000.0) / max(1, len(X_te_sub))
                y_pred_int = np.argmax(y_prob, axis=1).astype(np.int32)

                stored_model_ref: Any = None
                if save_artifacts and scm_weights_dir is not None:
                    scm_weights_dir.mkdir(parents=True, exist_ok=True)
                    keras_path = scm_weights_dir / f"SCM_DL_{method_name}.keras"
                    dl_model.model.save(str(keras_path))
                    stored_model_ref = str(keras_path)
            else:
                fresh_map = dict((n, m) for m, n in get_sklearn_classifiers())
                sk_model = fresh_map[clf_name]
                sk_model.fit(X_tr_sub, y_train)
                train_sec = time.perf_counter() - t0

                t_inf = time.perf_counter()
                y_pred_int = sk_model.predict(X_te_sub).astype(np.int32)
                inf_ms = ((time.perf_counter() - t_inf) * 1000.0) / max(1, len(X_te_sub))
                stored_model_ref = sk_model

            if save_artifacts and confusions_dir is not None:
                cm = confusion_analysis(
                    y_test,
                    y_pred_int,
                    f"{clf_name}_{method_name}",
                    confusions_dir,
                    is_dl_model=False,
                    labels=int_labels_all,
                )
            else:
                from sklearn.metrics import confusion_matrix

                cm = confusion_matrix(y_test, y_pred_int, labels=int_labels_all)

            acc = float(accuracy_score(y_test, y_pred_int))
            prec_mac = float(precision_score(y_test, y_pred_int, average="macro", zero_division=0))
            rec_mac = float(recall_score(y_test, y_pred_int, average="macro", zero_division=0))
            f1_mac = float(f1_score(y_test, y_pred_int, average="macro", zero_division=0))
            f1_w = float(f1_score(y_test, y_pred_int, average="weighted", zero_division=0))
            cls_rep = classification_report(
                y_test,
                y_pred_int,
                labels=int_labels_all,
                target_names=labels_ordered,
                output_dict=True,
                zero_division=0,
            )

            result_matrix[clf_name].append(acc)
            if results_file:
                with open(results_file, "a", encoding="utf-8") as f:
                    f.write(
                        f"Classifier: {clf_name}  FeatureSelector: {method_name},  "
                        f"Accuracy: {acc:.4f}, Macro-F1: {f1_mac:.4f}\n"
                    )

            sel_names = [active_features[i] for i in feat_indices]
            entry = {
                "model_name": combo_id,
                "classifier": clf_name,
                "feature_selector": method_name,
                "is_dl": is_dl,
                "is_baseline": False,
                "num_selected_features": k,
                "selected_indices": feat_indices,
                "selected_feature_names": sel_names,
                "cv_f1_macro_mean": f1_mac,
                "cv_f1_macro_std": 0.0,
                "test_accuracy": acc,
                "test_precision_macro": prec_mac,
                "test_recall_macro": rec_mac,
                "test_f1_macro": f1_mac,
                "test_f1_weighted": f1_w,
                "train_time_sec": round(train_sec, 4),
                "inference_ms": round(inf_ms, 4),
                "confusion_matrix": cm.tolist(),
                "classification_report": cls_rep,
            }
            combo_entries.append(entry)

            if save_artifacts:
                registry_combos[combo_id] = {
                    "model_name": combo_id,
                    "classifier": clf_name,
                    "feature_selector": method_name,
                    "model_type": "scm_dl" if is_dl else "sklearn",
                    "keras_model_path": stored_model_ref if is_dl else None,
                    "sklearn_model": None if is_dl else stored_model_ref,
                    "scaler": scaler,
                    "feature_names": active_features,
                    "selected_indices": feat_indices,
                    "selected_feature_names": sel_names,
                    "classes": labels_ordered,
                    "sample_rate": sr,
                    "duration_sec": duration_sec,
                    "metrics": entry,
                }

    return combo_entries, registry_combos, result_matrix


def prepare_valid_dataframe(
    config: ConfigManager,
    dataset_dir: Path,
) -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    """Geçerli sınıfları (>=4 örnek) ve `branch_id` kodlamasını döndürür."""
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
            "Eğitim ve test ayrımı için en az 2 farklı sınıfta en az 4'er .wav kaydı bulunmalıdır."
        )

    labels_ordered = [c["id"] for c in config.commands if c["id"] in valid_classes]
    label_to_int = {lbl: idx for idx, lbl in enumerate(labels_ordered)}

    df_valid = df_meta[df_meta["label"].isin(valid_classes)].copy()
    df_valid["branch_id"] = df_valid["label"].map(label_to_int)
    df_valid = df_valid.reset_index(drop=True)
    return df_valid, labels_ordered, label_to_int


def train_and_compare_models(
    config: ConfigManager | None = None,
    dataset_dir: Path = DATASET_DIR,
    models_dir: Path = MODELS_DIR,
    results_base_dir: Path = PROJECT_ROOT,
    tid_csv_dir: Path = TID_DATASET_DIR,
    num_selected_features: int = 12,
    scm_dl_epochs: int = 120,
    boruta_max_iter: int = 45,
    test_size: float = 0.20,
    use_augmentation: bool = True,
    pitch_invariant_only: bool = True,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Experiment A (Mixed-User): 9 Seçici × 5 Sınıflandırıcı (SCM-DL dahil) eğitir."""

    def notify(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    if config is None:
        config = ConfigManager()

    active_features = PATTERN_FEATURE_NAMES if pitch_invariant_only else FEATURE_NAMES
    k = int(num_selected_features)
    if k < 3 or k > len(active_features):
        raise ValueError(
            f"Seçilecek öznitelik sayısı (k) SCM_DL 3-dal mimarisi için 3 ile {len(active_features)} arasında olmalıdır."
        )

    set_seed(SEED)
    sr = int(config.settings.get("sample_rate", 22050))
    duration_sec = float(config.settings.get("record_duration_sec", 2.0))

    notify("Veri seti klasörleri taranıyor...")
    df_valid, labels_ordered, label_to_int = prepare_valid_dataframe(config, dataset_dir)
    num_classes = len(labels_ordered)

    # KATI KURAL: Ölçekleme, öznitelik seçimi ve veri çoğaltmadan ÖNCE Train/Test bölünmesi!
    train_df, test_df = train_test_split(
        df_valid,
        test_size=test_size,
        stratify=df_valid["branch_id"],
        random_state=SEED,
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    rng = np.random.default_rng(SEED)
    mode_tag = "Frekans-Bağımsız Desen" if pitch_invariant_only else "Tam Akustik"
    notify(
        f"Eğitim seslerinden {len(active_features)} ({mode_tag}) öznitelik çıkarılıyor ({len(train_df)} ham kayıt)..."
    )
    X_train, y_train, raw_train_rows, tid_train_rows = extract_features_for_split(
        train_df,
        active_features,
        sr=sr,
        duration_sec=duration_sec,
        split_name="train",
        use_augmentation=use_augmentation,
        rng=rng,
    )

    notify(f"Test seslerinden öznitelikler çıkarılıyor ({len(test_df)} kayıt)...")
    X_test, y_test, raw_test_rows, tid_test_rows = extract_features_for_split(
        test_df,
        active_features,
        sr=sr,
        duration_sec=duration_sec,
        split_name="test",
        use_augmentation=False,
        rng=None,
    )

    dataset_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(raw_train_rows + raw_test_rows).to_csv(
        dataset_dir / "features_dataset.csv", index=False
    )

    timestamp = get_timestamp()
    tid_csv_dir.mkdir(parents=True, exist_ok=True)
    tid_columns = active_features + ["Branch"]
    pd.DataFrame(tid_train_rows + tid_test_rows)[tid_columns].to_csv(
        tid_csv_dir / "FiyuuWhistle_TID.csv", index=False
    )

    save_splits(X_train, X_test, y_train, y_test, tid_columns, str(tid_csv_dir), timestamp)
    with (tid_csv_dir / "label_mapping.json").open("w", encoding="utf-8") as f:
        json.dump(
            {"idx_to_label": labels_ordered, "label_to_idx": label_to_int},
            f,
            ensure_ascii=False,
            indent=2,
        )

    results_path, figures_dir, confusions_dir, results_file = create_results_dirs(
        k, timestamp, base_dir=str(results_base_dir)
    )

    # TID MinMaxScaler normalizasyonu (yalnızca X_train üzerinde fit edilir!)
    X_train_norm, scaler = normalize_features(X_train)
    X_test_norm = np.clip(scaler.transform(X_test), 0.0, 1.0).astype(np.float32)
    X_train_norm = X_train_norm.astype(np.float32)

    selected_features = run_tid_feature_selection(
        X_train_norm,
        y_train,
        active_features,
        k=k,
        figures_dir=figures_dir,
        boruta_max_iter=boruta_max_iter,
        notify=notify,
    )
    shared_feats, union_feats = _write_tid_feature_stats(
        selected_features, active_features, results_file
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    combo_entries, registry_combos, result_matrix = evaluate_tid_classifiers_on_split(
        X_train_norm=X_train_norm,
        y_train=y_train,
        X_test_norm=X_test_norm,
        y_test=y_test,
        selected_features=selected_features,
        active_features=active_features,
        labels_ordered=labels_ordered,
        k=k,
        scm_dl_epochs=scm_dl_epochs,
        confusions_dir=confusions_dir,
        results_file=results_file,
        scm_weights_dir=models_dir / "scm_dl_weights",
        scaler=scaler,
        sr=sr,
        duration_sec=duration_sec,
        save_artifacts=True,
        notify=notify,
    )

    result_df = pd.DataFrame(result_matrix)
    result_df.insert(0, "FeatureSelector", list(selected_features.keys()), True)
    summary_csv_path = Path(results_path) / f"ResultDF_{k}_Features_{timestamp}.csv"
    result_df.to_csv(summary_csv_path, sep=";", index=False)

    combo_entries_sorted = sorted(
        combo_entries,
        key=lambda r: (
            round(r["test_f1_macro"], 6),
            round(r["test_accuracy"], 6),
            1 if r["classifier"] == "SCM_DL" else 0,
            -r["inference_ms"],
        ),
        reverse=True,
    )
    best_combo_name = combo_entries_sorted[0]["model_name"]

    joblib.dump(registry_combos, models_dir / "tid_registry.joblib")
    joblib.dump(registry_combos[best_combo_name], models_dir / "active_model.joblib")

    report = {
        "pipeline": "TID_SCM_DL",
        "experiment": "Experiment_A_Mixed_User",
        "pitch_invariant_only": pitch_invariant_only,
        "num_total_features": len(active_features),
        "active_feature_names": active_features,
        "timestamp": timestamp,
        "results_dir": str(results_path),
        "summary_csv": str(summary_csv_path),
        "best_model": best_combo_name,
        "active_model": best_combo_name,
        "num_selected_features": k,
        "scm_dl_epochs": scm_dl_epochs,
        "shared_feature_indices": shared_feats,
        "union_feature_indices": union_feats,
        "selected_features_by_method": {
            m: [active_features[i] for i in idxs] for m, idxs in selected_features.items()
        },
        "num_classes": num_classes,
        "classes": labels_ordered,
        "num_raw_samples": int(len(df_valid)),
        "num_train_samples_effective": int(len(X_train)),
        "num_test_samples": int(len(X_test)),
        "use_augmentation": use_augmentation,
        "models": combo_entries_sorted,
    }
    with (models_dir / "training_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    notify(f"TID Eğitimi tamamlandı! En iyi kombinasyon: {best_combo_name}")
    return report


def run_experiment_b_unseen_user(
    config: ConfigManager | None = None,
    dataset_dir: Path = DATASET_DIR,
    results_base_dir: Path = PROJECT_ROOT,
    num_selected_features: int = 12,
    scm_dl_epochs: int = 120,
    boruta_max_iter: int = 45,
    use_augmentation: bool = True,
    pitch_invariant_only: bool = True,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Experiment B (Yönerge 11.2): Katılımcı bazlı ayrık (Unseen-User) değerlendirme yapar.

    Test katılımcısına ait tüm kayıtlar eğitimden, ölçeklemeden ve öznitelik seçiminden
    tamamen dışlanır (`LeaveOneGroupOut` / `GroupKFold`).
    """

    def notify(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    if config is None:
        config = ConfigManager()

    set_seed(SEED)
    sr = int(config.settings.get("sample_rate", 22050))
    duration_sec = float(config.settings.get("record_duration_sec", 2.0))
    active_features = PATTERN_FEATURE_NAMES if pitch_invariant_only else FEATURE_NAMES
    k = int(num_selected_features)

    df_valid, labels_ordered, _ = prepare_valid_dataframe(config, dataset_dir)
    participants = sorted(df_valid["participant_id"].unique().tolist())

    if len(participants) < 2:
        msg = (
            "Experiment B (Unseen-User) için en az 2 farklı katılımcı (ör. P01_*, P02_*) "
            "kaydı gereklidir; şu an tek katılımcı bulundu."
        )
        notify(msg)
        return {
            "status": "skipped_single_participant",
            "experiment": "Experiment_B_Unseen_User",
            "num_participants": len(participants),
            "participants": participants,
            "message": msg,
        }

    logo = LeaveOneGroupOut()
    groups = df_valid["participant_id"].to_numpy()
    # Katılımcı sayısı 5'ten büyükse en fazla 5 fold çalıştır
    folds = list(logo.split(df_valid, df_valid["branch_id"], groups))[:5]
    rng = np.random.default_rng(SEED)
    timestamp = get_timestamp()
    out_dir = results_base_dir / f"Results_ExpB_{k}"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = str(out_dir / f"Figures_{timestamp}")

    per_fold_summaries: list[dict[str, Any]] = []
    agg_scores: dict[str, list[dict[str, float]]] = {}

    for fold_idx, (tr_idx, te_idx) in enumerate(folds, start=1):
        train_df = df_valid.iloc[tr_idx].reset_index(drop=True)
        test_df = df_valid.iloc[te_idx].reset_index(drop=True)
        held_out_pid = str(test_df["participant_id"].iloc[0])
        notify(
            f"[Exp B Fold {fold_idx}/{len(folds)}] Dışlanan katılımcı: {held_out_pid} ({len(test_df)} kayıt)..."
        )

        X_train, y_train, _, _ = extract_features_for_split(
            train_df, active_features, sr, duration_sec, "train", use_augmentation, rng
        )
        X_test, y_test, _, _ = extract_features_for_split(
            test_df, active_features, sr, duration_sec, "test", False, None
        )

        X_train_norm, scaler = normalize_features(X_train)
        X_test_norm = np.clip(scaler.transform(X_test), 0.0, 1.0).astype(np.float32)

        selected_features = run_tid_feature_selection(
            X_train_norm.astype(np.float32),
            y_train,
            active_features,
            k=k,
            figures_dir=fig_dir,
            boruta_max_iter=boruta_max_iter,
        )
        entries, _, _ = evaluate_tid_classifiers_on_split(
            X_train_norm=X_train_norm.astype(np.float32),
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

        best_fold = max(entries, key=lambda e: (e["test_f1_macro"], e["test_accuracy"]))
        per_fold_summaries.append(
            {
                "held_out_participant": held_out_pid,
                "num_test_samples": len(test_df),
                "best_model": best_fold["model_name"],
                "best_accuracy": best_fold["test_accuracy"],
                "best_macro_f1": best_fold["test_f1_macro"],
            }
        )
        for e in entries:
            agg_scores.setdefault(e["model_name"], []).append(
                {
                    "acc": e["test_accuracy"],
                    "prec": e["test_precision_macro"],
                    "rec": e["test_recall_macro"],
                    "f1": e["test_f1_macro"],
                }
            )

    summary_rows = []
    for model_name, vals in agg_scores.items():
        summary_rows.append(
            {
                "model_name": model_name,
                "mean_accuracy": float(np.mean([v["acc"] for v in vals])),
                "mean_precision_macro": float(np.mean([v["prec"] for v in vals])),
                "mean_recall_macro": float(np.mean([v["rec"] for v in vals])),
                "mean_f1_macro": float(np.mean([v["f1"] for v in vals])),
            }
        )
    summary_rows.sort(key=lambda r: (r["mean_f1_macro"], r["mean_accuracy"]), reverse=True)

    pd.DataFrame(summary_rows).to_csv(out_dir / f"ExpB_Summary_{timestamp}.csv", sep=";", index=False)
    report = {
        "status": "completed",
        "experiment": "Experiment_B_Unseen_User",
        "num_participants": len(participants),
        "participants": participants,
        "num_selected_features": k,
        "pitch_invariant_only": pitch_invariant_only,
        "best_model": summary_rows[0]["model_name"],
        "per_participant": per_fold_summaries,
        "models": summary_rows,
        "results_dir": str(out_dir),
    }
    with (out_dir / f"exp_b_report_{timestamp}.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return report


def set_active_model(
    model_name: str,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Kaydedilmiş 45 TID `(Sınıflandırıcı | Öznitelik Seçici)` kombinasyonundan isteneni aktif eder."""
    reg_path = models_dir / "tid_registry.joblib"
    report_path = models_dir / "training_report.json"
    if not reg_path.exists():
        raise FileNotFoundError("Önce TID modellerini eğitmeniz gerekiyor.")

    bundles: dict[str, dict[str, Any]] = joblib.load(reg_path)
    if model_name not in bundles:
        raise KeyError(f"Model kombinasyonu bulunamadı: {model_name}")

    joblib.dump(bundles[model_name], models_dir / "active_model.joblib")
    if report_path.exists():
        with report_path.open("r", encoding="utf-8") as f:
            rep = json.load(f)
        rep["active_model"] = model_name
        with report_path.open("w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
    return bundles[model_name]["metrics"]
