"""Canlı ıslık sınıflandırma (Inference) motoru."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.config_manager import MODELS_DIR
from src.ml.features import FEATURE_NAMES, extract_feature_dict

ACTIVE_MODEL_PATH = MODELS_DIR / "active_model.joblib"


class WhistlePredictor:
    """Eğitilmiş `active_model.joblib` paketini yükler ve canlı tahmin üretir."""

    def __init__(self, model_path: Path = ACTIVE_MODEL_PATH) -> None:
        self.model_path = model_path
        self.bundle: dict[str, Any] | None = None
        self.reload()

    def reload(self) -> bool:
        if self.model_path.exists():
            self.bundle = joblib.load(self.model_path)
            return True
        self.bundle = None
        return False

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
            raise RuntimeError("Aktif bir eğitilmiş model bulunamadı.")

        pipeline = self.bundle["pipeline"]
        feat_names: list[str] = self.bundle.get("feature_names", FEATURE_NAMES)
        target_sr = int(sr or self.bundle.get("sample_rate", 22050))
        duration_sec = float(self.bundle.get("duration_sec", 2.0))

        t0 = time.perf_counter()
        feat_dict = extract_feature_dict(y, sr=target_sr, duration_sec=duration_sec)
        x_vec = np.array([[feat_dict[name] for name in feat_names]], dtype=np.float32)

        pred_label = str(pipeline.predict(x_vec)[0])
        clf_classes = list(pipeline.classes_)

        if hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba(x_vec)[0]
            ranked_idx = np.argsort(probs)[::-1]
            top_k = [
                {"label": str(clf_classes[i]), "prob": float(probs[i])}
                for i in ranked_idx[:5]
            ]
            confidence = float(probs[clf_classes.index(pred_label)])
        else:
            top_k = [{"label": pred_label, "prob": 1.0}]
            confidence = 1.0

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "predicted_label": pred_label,
            "confidence": confidence,
            "top_k": top_k,
            "latency_ms": round(latency_ms, 2),
        }
