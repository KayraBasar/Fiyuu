"""Fiyuu × TID-main (SCM-DL + 9 Öznitelik Seçici) uçtan uca doğrulama testleri."""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np
import soundfile as sf

from src.audio.dsp import (
    compute_whistle_activity,
    detect_pulses,
    extract_pitch_contour,
)
from src.audio.external_datasets import TEST_CONFIG_PATH, extract_best_2s_window
from src.config_manager import ConfigManager
from src.control.os_controller import AVAILABLE_ACTIONS, INPUT, OSController
from src.ml.experiments import run_multi_k_sweep
from src.ml.features import (
    FEATURE_NAMES,
    PATTERN_FEATURE_NAMES,
    extract_feature_dict,
    extract_feature_vector,
)
from src.ml.predictor import WhistlePredictor
from src.ml.trainer import (
    run_experiment_b_unseen_user,
    set_active_model,
    train_and_compare_models,
)


def _make_chirp(
    sr: int, duration: float, f_start: float, f_end: float, pulses: int = 1
) -> np.ndarray:
    """Birim testleri için bilinen frekans eğrisine ve darbe sayısına sahip sinüzoidal sinyal üretir."""
    n = int(sr * duration)
    y = np.zeros(n, dtype=np.float32)

    active_start = int(0.2 * sr)
    active_end = int(1.6 * sr)
    span = active_end - active_start

    if pulses == 1:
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

    handout_cfg = ConfigManager(
        config_path=TEST_CONFIG_PATH.parent / "handout_commands.json",
        dataset_dir=TEST_CONFIG_PATH.parent.parent / "dataset",
        models_dir=TEST_CONFIG_PATH.parent.parent / "models",
    )
    assert len(handout_cfg.active_whistle_commands()) == 10

    test_cfg = ConfigManager(
        config_path=TEST_CONFIG_PATH,
        dataset_dir=TEST_CONFIG_PATH.parent.parent / "external_test_dataset",
        models_dir=TEST_CONFIG_PATH.parent.parent / "models_test",
    )
    assert len(test_cfg.active_whistle_commands()) == 8
    long_sig = np.zeros(22050 * 5, dtype=np.float32)
    long_sig[22050 * 2 : 22050 * 4] = _make_chirp(22050, 2.0, 1000.0, 1800.0, pulses=1)
    win = extract_best_2s_window(long_sig, sr=22050, target_sr=22050, window_sec=2.0)
    assert win.shape == (44100,)
    assert float(np.max(np.abs(win))) > 0.5


def test_pure_python_os_controller() -> None:
    ctrl = OSController(auto_build=False)
    assert ctrl.is_pure_python is True
    assert ctrl.is_native_c_loaded is True
    assert ctypes.sizeof(INPUT) == 40
    for req_action in (
        "volume_up",
        "volume_down",
        "media_play_pause",
        "media_next",
        "media_prev",
        "scroll_up",
        "scroll_down",
        "arrow_left",
        "arrow_right",
        "enter_select",
    ):
        assert req_action in AVAILABLE_ACTIONS
    ok, _ = ctrl.execute("none")
    assert ok is True


def test_dsp_and_pitch_invariant_pattern_features() -> None:
    sr = 22050
    y_rise_low = _make_chirp(sr, 2.0, 900.0, 1800.0, pulses=1)
    y_rise_high = _make_chirp(sr, 2.0, 1200.0, 2400.0, pulses=1)
    y_fall = _make_chirp(sr, 2.0, 2100.0, 900.0, pulses=1)
    y_two = _make_chirp(sr, 2.0, 1400.0, 1400.0, pulses=2)
    y_three = _make_chirp(sr, 2.0, 1500.0, 1500.0, pulses=3)

    assert compute_whistle_activity(y_rise_low, sr=sr)["is_whistle_like"] is True

    f_low = extract_feature_dict(y_rise_low, sr=sr)
    f_high = extract_feature_dict(y_rise_high, sr=sr)
    f_fall = extract_feature_dict(y_fall, sr=sr)

    # Aynı desenin +5 yarım-ton kaydırılmış halinde bağıl yarım-ton eğimi ve profili neredeyse özdeş kalmalı
    assert abs(f_low["rel_f0_slope_st"] - f_high["rel_f0_slope_st"]) < 0.8
    assert abs(f_low["rel_f0_bin_1"] - f_high["rel_f0_bin_1"]) < 0.6
    assert abs(f_low["rel_f0_bin_8"] - f_high["rel_f0_bin_8"]) < 0.6
    assert f_low["rel_f0_slope_st"] > 5.0
    assert f_fall["rel_f0_slope_st"] < -5.0

    n2, _, _, _ = detect_pulses(y_two, sr=sr)
    n3, _, _, _ = detect_pulses(y_three, sr=sr)
    assert n2 == 2
    assert n3 == 3

    vec_full = extract_feature_vector(y_rise_low, sr=sr)
    vec_pat = extract_feature_vector(y_rise_low, sr=sr, feature_names=PATTERN_FEATURE_NAMES)
    assert vec_full.shape == (len(FEATURE_NAMES),)
    assert vec_pat.shape == (len(PATTERN_FEATURE_NAMES),)
    assert np.all(np.isfinite(vec_full))
    assert np.all(np.isfinite(vec_pat))

    _, f0_masked, _ = extract_pitch_contour(y_rise_low, sr=sr)
    assert np.sum(np.isfinite(f0_masked)) > 10


def _populate_two_participant_dataset(tmp_path: Path) -> tuple[ConfigManager, Path]:
    cfg_file = tmp_path / "commands.json"
    cfg_file.write_text(
        """{
          "settings": {"sample_rate": 22050, "record_duration_sec": 2.0},
          "commands": [
            {"id": "yukari", "name": "Ses Aç", "whistle_hint": "up", "action": "volume_up", "is_background": false},
            {"id": "asagi", "name": "Ses Kıs", "whistle_hint": "down", "action": "volume_down", "is_background": false},
            {"id": "cift", "name": "Oynat", "whistle_hint": "2x", "action": "media_play_pause", "is_background": false},
            {"id": "uc", "name": "Enter", "whistle_hint": "3x", "action": "enter_select", "is_background": false},
            {"id": "arka_plan", "name": "Gürültü", "whistle_hint": "bg", "action": "none", "is_background": true}
          ]
        }""",
        encoding="utf-8",
    )
    ds_dir = tmp_path / "dataset"
    mdl_dir = tmp_path / "models"
    cfg = ConfigManager(config_path=cfg_file, dataset_dir=ds_dir, models_dir=mdl_dir)
    cfg.add_command("Sol", "flat", "arrow_left", is_background=False)

    sr = 22050
    rng = np.random.default_rng(7)
    for pid, f_offset in [("P01", 0.0), ("P02", 260.0)]:
        for i in range(4):
            sf.write(
                str(ds_dir / "yukari" / f"{pid}_yukari_{i}.wav"),
                _make_chirp(sr, 2.0, 900 + f_offset + i * 15, 2000 + f_offset + i * 15, pulses=1),
                sr,
            )
            sf.write(
                str(ds_dir / "asagi" / f"{pid}_asagi_{i}.wav"),
                _make_chirp(sr, 2.0, 2000 + f_offset + i * 15, 900 + f_offset + i * 15, pulses=1),
                sr,
            )
            sf.write(
                str(ds_dir / "cift" / f"{pid}_cift_{i}.wav"),
                _make_chirp(sr, 2.0, 1400 + f_offset + i * 10, 1400 + f_offset + i * 10, pulses=2),
                sr,
            )
            sf.write(
                str(ds_dir / "uc" / f"{pid}_uc_{i}.wav"),
                _make_chirp(sr, 2.0, 1650 + f_offset + i * 10, 1650 + f_offset + i * 10, pulses=3),
                sr,
            )
            sf.write(
                str(ds_dir / "sol" / f"{pid}_sol_{i}.wav"),
                _make_chirp(sr, 2.0, 1180 + f_offset + i * 8, 1180 + f_offset + i * 8, pulses=1),
                sr,
            )
            noise = rng.normal(0.0, 0.004, size=sr * 2).astype(np.float32)
            sf.write(str(ds_dir / "arka_plan" / f"{pid}_bg_{i}.wav"), noise, sr)
    return cfg, ds_dir


def test_tid_scm_dl_exp_a_exp_b_and_sweep(tmp_path: Path) -> None:
    cfg, ds_dir = _populate_two_participant_dataset(tmp_path)
    mdl_dir = tmp_path / "models"
    res_dir = tmp_path / "tid_out"
    tid_csv_dir = tmp_path / "DataSetFiyuu"
    sr = 22050

    report = train_and_compare_models(
        config=cfg,
        dataset_dir=ds_dir,
        models_dir=mdl_dir,
        results_base_dir=res_dir,
        tid_csv_dir=tid_csv_dir,
        num_selected_features=6,
        scm_dl_epochs=10,
        boruta_max_iter=8,
        test_size=0.25,
        use_augmentation=False,
        pitch_invariant_only=True,
    )
    assert report["pipeline"] == "TID_SCM_DL"
    assert report["pitch_invariant_only"] is True
    assert report["num_classes"] == 6
    assert len(report["models"]) == 45
    assert "test_precision_macro" in report["models"][0]
    assert "test_recall_macro" in report["models"][0]
    assert Path(report["summary_csv"]).exists()

    set_active_model("SCM_DL | RFE_RFC", models_dir=mdl_dir)
    pred_dl = WhistlePredictor(model_path=mdl_dir / "active_model.joblib")
    assert pred_dl.is_ready
    out_dl = pred_dl.predict_audio(_make_chirp(sr, 2.0, 920.0, 2020.0, pulses=1), sr=sr)
    assert out_dl["predicted_label"] in report["classes"]

    set_active_model("RFC | RFE_RFC", models_dir=mdl_dir)
    pred_rf = WhistlePredictor(model_path=mdl_dir / "active_model.joblib")
    # Eğitimde görmediği frekans kaymalı (+250 Hz) yükselen ıslığı deseninden tanımalı
    out_rf = pred_rf.predict_audio(_make_chirp(sr, 2.0, 1150.0, 2250.0, pulses=1), sr=sr)
    assert out_rf["predicted_label"] == "yukari"

    # Experiment B (Unseen-User / Katılımcı Ayrık Değerlendirme)
    exp_b = run_experiment_b_unseen_user(
        config=cfg,
        dataset_dir=ds_dir,
        results_base_dir=res_dir,
        num_selected_features=6,
        scm_dl_epochs=8,
        boruta_max_iter=8,
        use_augmentation=False,
        pitch_invariant_only=True,
    )
    assert exp_b["status"] == "completed"
    assert exp_b["num_participants"] == 2
    assert len(exp_b["per_participant"]) == 2
    assert len(exp_b["models"]) == 45

    # Multi-K Sweep (K ∈ {6, 9})
    sweep = run_multi_k_sweep(
        k_values=(6, 9),
        config=cfg,
        dataset_dir=ds_dir,
        results_base_dir=res_dir,
        scm_dl_epochs=8,
        boruta_max_iter=8,
        use_augmentation=False,
        pitch_invariant_only=True,
    )
    assert sweep["total_runs"] == 90
    assert Path(sweep["csv_path"]).exists()
    assert Path(sweep["plot_path"]).exists()
