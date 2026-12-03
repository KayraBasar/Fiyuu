"""Canlı ıslık sınıflandırma motoru (TID Seçilmiş Öznitelikler + SCM-DL / Sklearn Desteği)."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np

from src.config_manager import MODELS_DIR
from src.ml.features import FEATURE_NAMES, extract_feature_dict

ACTIVE_MODEL_PATH = MODELS_DIR / "active_model.joblib"


class WhistlePredictor:
    """Eğitilmiş TID `active_model.joblib` paketini (SCM_DL Keras veya Sklearn) yükler ve canlı tahmin üretir."""

    def __init__(self, model_path: Path = ACTIVE_MODEL_PATH) -> None:
        self.model_path = model_path
        self.bundle: dict[str, Any] | None = None
        self._keras_model: Any = None
        self.reload()

    def reload(self) -> bool:
        self._keras_model = None
        if not self.model_path.exists():
            self.bundle = None
            return False

        self.bundle = joblib.load(self.model_path)
        if self.bundle.get("model_type") == "scm_dl":
            keras_path = Path(str(self.bundle["keras_model_path"]))
            if not keras_path.exists():
                self.bundle = None
                return False
            import tensorflow as tf

            self._keras_model = tf.keras.models.load_model(str(keras_path))
        return True

    @property
    def is_ready(self) -> bool:
        return self.bundle is not None

    @property
    def model_name(self) -> str:
        if self.bundle is None:
            return "Model Yüklü Değil"
        return str(self.bundle.get("model_name", "Bilinmeyen"))

    def predict_audio(
        self, y: np.ndarray, sr: int | None = None
    ) -> dict[str, Any]:
        if self.bundle is None:
            raise RuntimeError("Aktif bir eğitilmiş TID modeli bulunamadı.")

        feat_names: list[str] = self.bundle.get("feature_names", FEATURE_NAMES)
        sel_indices: list[int] = self.bundle["selected_indices"]
        scaler = self.bundle["scaler"]
        classes: list[str] = list(self.bundle["classes"])
        target_sr = int(sr or self.bundle.get("sample_rate", 22050))
        duration_sec = float(self.bundle.get("duration_sec", 2.0))

        t0 = time.perf_counter()
        feat_dict = extract_feature_dict(y, sr=target_sr, duration_sec=duration_sec)
        x_full = np.array([[feat_dict[name] for name in feat_names]], dtype=np.float32)
        x_norm = np.clip(scaler.transform(x_full), 0.0, 1.0).astype(np.float32)
        x_sub = x_norm[:, sel_indices]

        if self.bundle.get("model_type") == "scm_dl":
            # SCM-DL 3 paralel dal girişine böl (hızlı doğrudan çağrı)
            k = x_sub.shape[1]
            c = k // 3
            splits = [x_sub[:, :c], x_sub[:, c : 2 * c], x_sub[:, 2 * c :]]
            probs = np.asarray(self._keras_model(splits, training=False)[0], dtype=np.float32)
            best_idx = int(np.argmax(probs))
            pred_label = classes[best_idx]
        else:
            sk_model = self.bundle["sklearn_model"]
            if hasattr(sk_model, "predict_proba"):
                raw_probs = sk_model.predict_proba(x_sub)[0]
                probs = np.zeros(len(classes), dtype=np.float32)
                for cls_int, p_val in zip(sk_model.classes_, raw_probs):
                    probs[int(cls_int)] = float(p_val)
                best_idx = int(np.argmax(probs))
                pred_label = classes[best_idx]
            else:
                best_idx = int(sk_model.predict(x_sub)[0])
                probs = np.zeros(len(classes), dtype=np.float32)
                probs[best_idx] = 1.0
                pred_label = classes[best_idx]

        ranked_idx = np.argsort(probs)[::-1]
        top_k = [
            {"label": classes[int(i)], "prob": float(probs[int(i)])}
            for i in ranked_idx[:5]
        ]
        confidence = float(probs[best_idx])
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "predicted_label": pred_label,
            "confidence": confidence,
            "top_k": top_k,
            "latency_ms": round(latency_ms, 2),
        }
