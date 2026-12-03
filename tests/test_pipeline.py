"""Fiyuu uçtan uca birim ve entegrasyon doğrulama testleri."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from src.audio.dsp import (
    compute_whistle_activity,
    detect_pulses,
    extract_pitch_contour,
)
from src.config_manager import ConfigManager
from src.control.os_controller import AVAILABLE_ACTIONS, OSController
from src.ml.features import FEATURE_NAMES, extract_feature_dict, extract_feature_vector
from src.ml.predictor import WhistlePredictor
from src.ml.trainer import set_active_model, train_and_compare_models


def _make_chirp(
    sr: int, duration: float, f_start: float, f_end: float, pulses: int = 1
) -> np.ndarray:
    """Birim testleri için bilinen frekans eğrisine ve darbe sayısına sahip sinüzoidal sinyal üretir."""
    n = int(sr * duration)
    t = np.linspace(0.0, duration, n, endpoint=False)
    y = np.zeros(n, dtype=np.float32)

    active_start = int(0.2 * sr)
    active_end = int(1.6 * sr)
    span = active_end - active_start

    if pulses == 1:
        t_seg = np.linspace(0.0, span / sr, span, endpoint=False)
        freqs = np.linspace(f_start, f_end, span)
        phase = 2.0 * np.pi * np.cumsum(freqs) / sr
        env = np.hanning(span)
        y[active_start:active_end] = 0.6 * np.sin(phase) * env
    else:
        seg_len = span // (pulses * 2 - 1)
        for p in range(pulses):
            s = active_start + p * 2 * seg_len
            e = min(n, s + seg_len)
            cur_len = e - s
            phase = 2.0 * np.pi * f_start * np.arange(cur_len) / sr
            y[s:e] = 0.6 * np.sin(phase) * np.hanning(cur_len)
    return y.astype(np.float32)


def test_config_has_at_least_10_whistle_commands() -> None:
    cfg = ConfigManager()
    active_cmds = cfg.active_whistle_commands()
    assert len(active_cmds) >= 10
    assert any(c.get("is_background") for c in cfg.commands)


def test_native_c_controller_loaded() -> None:
    ctrl = OSController(auto_build=False)
    assert ctrl.is_native_c_loaded is True
    ok, _ = ctrl.execute("none")
    assert ok is True
    assert "volume_up" in AVAILABLE_ACTIONS


def test_dsp_distinguishes_rising_falling_and_pulses() -> None:
    sr = 22050
    y_rise = _make_chirp(sr, 2.0, 900.0, 2100.0, pulses=1)
    y_fall = _make_chirp(sr, 2.0, 2100.0, 900.0, pulses=1)
    y_two = _make_chirp(sr, 2.0, 1400.0, 1400.0, pulses=2)
    y_three = _make_chirp(sr, 2.0, 1500.0, 1500.0, pulses=3)

    assert compute_whistle_activity(y_rise, sr=sr)["is_whistle_like"] is True

    f_rise = extract_feature_dict(y_rise, sr=sr)
    f_fall = extract_feature_dict(y_fall, sr=sr)
    assert f_rise["f0_slope_hz"] > 400.0
    assert f_fall["f0_slope_hz"] < -400.0

    n2, _, _, _ = detect_pulses(y_two, sr=sr)
    n3, _, _, _ = detect_pulses(y_three, sr=sr)
    assert n2 == 2
    assert n3 == 3

    vec = extract_feature_vector(y_rise, sr=sr)
    assert vec.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(vec))

    _, f0_masked, _ = extract_pitch_contour(y_rise, sr=sr)
    assert np.sum(np.isfinite(f0_masked)) > 10


def test_end_to_end_training_and_inference_in_tmp(tmp_path: Path) -> None:
    cfg_file = tmp_path / "commands.json"
    cfg_file.write_text(
        """{
          "settings": {"sample_rate": 22050, "record_duration_sec": 2.0},
          "commands": [
            {"id": "yukari", "name": "Ses Aç", "whistle_hint": "up", "action": "volume_up", "is_background": false},
            {"id": "asagi", "name": "Ses Kıs", "whistle_hint": "down", "action": "volume_down", "is_background": false},
            {"id": "cift", "name": "Oynat", "whistle_hint": "2x", "action": "media_play_pause", "is_background": false},
            {"id": "arka_plan", "name": "Gürültü", "whistle_hint": "bg", "action": "none", "is_background": true}
          ]
        }""",
        encoding="utf-8",
    )
    ds_dir = tmp_path / "dataset"
    mdl_dir = tmp_path / "models"
    cfg = ConfigManager(config_path=cfg_file, dataset_dir=ds_dir, models_dir=mdl_dir)
    sr = 22050
    rng = np.random.default_rng(7)

    for i in range(6):
        sf.write(
            str(ds_dir / "yukari" / f"s_{i}.wav"),
            _make_chirp(sr, 2.0, 900 + i * 15, 2000 + i * 15, pulses=1),
            sr,
        )
        sf.write(
            str(ds_dir / "asagi" / f"s_{i}.wav"),
            _make_chirp(sr, 2.0, 2000 + i * 15, 900 + i * 15, pulses=1),
            sr,
        )
        sf.write(
            str(ds_dir / "cift" / f"s_{i}.wav"),
            _make_chirp(sr, 2.0, 1450 + i * 10, 1450 + i * 10, pulses=2),
            sr,
        )
        noise = rng.normal(0.0, 0.004, size=sr * 2).astype(np.float32)
        sf.write(str(ds_dir / "arka_plan" / f"s_{i}.wav"), noise, sr)

    ds_dir.mkdir(exist_ok=True)
    report = train_and_compare_models(
        config=cfg,
        dataset_dir=ds_dir,
        models_dir=mdl_dir,
        test_size=0.25,
        use_augmentation=False,
    )
    assert report["num_classes"] == 4
    assert (mdl_dir / "active_model.joblib").exists()
    assert (ds_dir / "features_dataset.csv").exists()

    set_active_model("Random_Forest", models_dir=mdl_dir)
    pred = WhistlePredictor(model_path=mdl_dir / "active_model.joblib")
    assert pred.is_ready
    assert pred.model_name == "Random_Forest"

    res = pred.predict_audio(_make_chirp(sr, 2.0, 920.0, 2020.0, pulses=1), sr=sr)
    assert res["predicted_label"] == "yukari"
    assert res["confidence"] > 0.5
