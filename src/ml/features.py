"""Islık sinyallerinden öznitelik çıkarımı (Feature Engineering) ve veri çoğaltma (Augmentation)."""

from __future__ import annotations

import librosa
import numpy as np

from src.audio.dsp import (
    compute_whistle_activity,
    detect_pulses,
    extract_pitch_contour,
    normalize_audio,
)

N_MFCC = 13

BASE_FEATURE_NAMES: list[str] = [
    # 1. Enerji ve Ritim (Pulse) Öznitelikleri (10)
    "raw_rms",
    "raw_peak",
    "num_pulses",
    "active_duration_sec",
    "active_ratio",
    "first_pulse_sec",
    "last_pulse_sec",
    "pulse_ratio_last_first",
    "rms_env_std",
    "temporal_centroid_norm",
    # 2. Perde Eğrisi / f0 Dinamikleri (13)
    "voiced_ratio",
    "f0_mean_hz",
    "f0_std_hz",
    "f0_min_hz",
    "f0_max_hz",
    "f0_range_hz",
    "f0_iqr_hz",
    "f0_slope_hz",
    "f0_curvature_hz",
    "f0_start_third_hz",
    "f0_mid_third_hz",
    "f0_end_third_hz",
    "f0_delta_end_start_hz",
    "f0_vibrato_rate",
    # 3. Spektral Tonalite ve Şekil (9)
    "whistle_band_ratio",
    "spectral_crest",
    "spectral_flatness_mean",
    "spectral_flatness_min",
    "spectral_centroid_mean",
    "spectral_centroid_std",
    "spectral_bandwidth_mean",
    "spectral_rolloff_mean",
    "zcr_mean",
]

MFCC_FEATURE_NAMES: list[str] = (
    [f"mfcc_{i}_mean" for i in range(1, N_MFCC + 1)]
    + [f"mfcc_{i}_std" for i in range(1, N_MFCC + 1)]
    + [f"mfcc_delta_{i}_mean" for i in range(1, N_MFCC + 1)]
    + [f"mfcc_delta_{i}_std" for i in range(1, N_MFCC + 1)]
)

FEATURE_NAMES: list[str] = BASE_FEATURE_NAMES + MFCC_FEATURE_NAMES


def fix_audio_length(y: np.ndarray, sr: int = 22050, duration_sec: float = 2.0) -> np.ndarray:
    """Ses dizisini sabit örnek uzunluğuna kırpar veya sıfır-dolgular (pad)."""
    target_len = int(round(sr * duration_sec))
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if y.size > target_len:
        return y[:target_len]
    if y.size < target_len:
        return np.pad(y, (0, target_len - y.size))
    return y


def extract_feature_dict(
    y: np.ndarray,
    sr: int = 22050,
    duration_sec: float = 2.0,
) -> dict[str, float]:
    """Tek bir ses penceresinden 85 boyutlu yorumlanabilir akustik öznitelik sözlüğü çıkarır."""
    y_fixed = fix_audio_length(y, sr=sr, duration_sec=duration_sec)
    wad = compute_whistle_activity(y_fixed, sr=sr)

    y_norm = normalize_audio(y_fixed, min_peak=0.012)
    hop_length = 256
    frame_length = 1024

    # 1. Ritim / Darbe (Pulse) Analizi
    num_pulses, pulse_durs, active_mask, rms_env = detect_pulses(
        y_norm, sr=sr, frame_length=frame_length, hop_length=hop_length
    )
    active_duration_sec = float(sum(pulse_durs))
    total_frames = max(1, rms_env.size)
    active_ratio = float(np.sum(active_mask)) / float(total_frames)

    first_pulse_sec = float(pulse_durs[0]) if pulse_durs else 0.0
    last_pulse_sec = float(pulse_durs[-1]) if pulse_durs else 0.0
    pulse_ratio_last_first = (
        last_pulse_sec / (first_pulse_sec + 1e-4) if len(pulse_durs) >= 2 else 1.0
    )
    rms_env_std = float(np.std(rms_env)) if rms_env.size else 0.0

    if np.sum(rms_env) > 1e-6:
        idx_norm = np.linspace(0.0, 1.0, rms_env.size)
        temporal_centroid_norm = float(np.sum(idx_norm * rms_env) / np.sum(rms_env))
    else:
        temporal_centroid_norm = 0.5

    # 2. Perde Eğrisi (f0 Pitch Contour) Analizi - Başlangıç kaymasına duyarsız (shift-invariant)
    _, f0_masked, valid_mask = extract_pitch_contour(
        y_norm, sr=sr, frame_length=frame_length, hop_length=hop_length
    )
    valid_f0 = f0_masked[np.isfinite(f0_masked)]
    voiced_ratio = float(valid_f0.size) / float(max(1, f0_masked.size))

    if valid_f0.size >= 3:
        f0_mean_hz = float(np.mean(valid_f0))
        f0_std_hz = float(np.std(valid_f0))
        f0_min_hz = float(np.min(valid_f0))
        f0_max_hz = float(np.max(valid_f0))
        f0_range_hz = f0_max_hz - f0_min_hz
        q75, q25 = np.percentile(valid_f0, [75, 25])
        f0_iqr_hz = float(q75 - q25)

        t_rel = np.linspace(0.0, 1.0, valid_f0.size)
        poly1 = np.polyfit(t_rel, valid_f0, deg=1)
        f0_slope_hz = float(poly1[0])

        if valid_f0.size >= 5:
            poly2 = np.polyfit(t_rel, valid_f0, deg=2)
            f0_curvature_hz = float(poly2[0])
        else:
            f0_curvature_hz = 0.0

        splits = np.array_split(valid_f0, 3)
        f0_start_third_hz = float(np.mean(splits[0]))
        f0_mid_third_hz = float(np.mean(splits[1]))
        f0_end_third_hz = float(np.mean(splits[2]))
        f0_delta_end_start_hz = f0_end_third_hz - f0_start_third_hz

        diffs = np.diff(valid_f0)
        sign_changes = np.sum(np.diff(np.sign(diffs)) != 0)
        f0_vibrato_rate = float(sign_changes) / float(max(1, diffs.size))
    else:
        f0_mean_hz = 0.0
        f0_std_hz = 0.0
        f0_min_hz = 0.0
        f0_max_hz = 0.0
        f0_range_hz = 0.0
        f0_iqr_hz = 0.0
        f0_slope_hz = 0.0
        f0_curvature_hz = 0.0
        f0_start_third_hz = 0.0
        f0_mid_third_hz = 0.0
        f0_end_third_hz = 0.0
        f0_delta_end_start_hz = 0.0
        f0_vibrato_rate = 0.0

    # 3. Spektral Tonalite ve Şekil Öznitelikleri
    flatness = librosa.feature.spectral_flatness(
        y=y_norm, n_fft=frame_length, hop_length=hop_length
    )[0]
    centroid = librosa.feature.spectral_centroid(
        y=y_norm, sr=sr, n_fft=frame_length, hop_length=hop_length
    )[0]
    bandwidth = librosa.feature.spectral_bandwidth(
        y=y_norm, sr=sr, n_fft=frame_length, hop_length=hop_length
    )[0]
    rolloff = librosa.feature.spectral_rolloff(
        y=y_norm, sr=sr, n_fft=frame_length, hop_length=hop_length
    )[0]
    zcr = librosa.feature.zero_crossing_rate(
        y=y_norm, frame_length=frame_length, hop_length=hop_length
    )[0]

    # 4. MFCC ve Delta-MFCC (300 - 5500 Hz odaklı)
    mfcc = librosa.feature.mfcc(
        y=y_norm,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=frame_length,
        hop_length=hop_length,
        fmin=300.0,
        fmax=min(5500.0, sr * 0.49),
    )
    mfcc_delta = librosa.feature.delta(mfcc)

    feats: dict[str, float] = {
        "raw_rms": float(wad["rms"]),
        "raw_peak": float(wad["peak"]),
        "num_pulses": float(num_pulses),
        "active_duration_sec": active_duration_sec,
        "active_ratio": active_ratio,
        "first_pulse_sec": first_pulse_sec,
        "last_pulse_sec": last_pulse_sec,
        "pulse_ratio_last_first": float(pulse_ratio_last_first),
        "rms_env_std": rms_env_std,
        "temporal_centroid_norm": temporal_centroid_norm,
        "voiced_ratio": voiced_ratio,
        "f0_mean_hz": f0_mean_hz,
        "f0_std_hz": f0_std_hz,
        "f0_min_hz": f0_min_hz,
        "f0_max_hz": f0_max_hz,
        "f0_range_hz": f0_range_hz,
        "f0_iqr_hz": f0_iqr_hz,
        "f0_slope_hz": f0_slope_hz,
        "f0_curvature_hz": f0_curvature_hz,
        "f0_start_third_hz": f0_start_third_hz,
        "f0_mid_third_hz": f0_mid_third_hz,
        "f0_end_third_hz": f0_end_third_hz,
        "f0_delta_end_start_hz": f0_delta_end_start_hz,
        "f0_vibrato_rate": f0_vibrato_rate,
        "whistle_band_ratio": float(wad["whistle_band_ratio"]),
        "spectral_crest": float(wad["spectral_crest"]),
        "spectral_flatness_mean": float(np.mean(flatness)),
        "spectral_flatness_min": float(np.min(flatness)),
        "spectral_centroid_mean": float(np.mean(centroid)),
        "spectral_centroid_std": float(np.std(centroid)),
        "spectral_bandwidth_mean": float(np.mean(bandwidth)),
        "spectral_rolloff_mean": float(np.mean(rolloff)),
        "zcr_mean": float(np.mean(zcr)),
    }

    for i in range(N_MFCC):
        feats[f"mfcc_{i + 1}_mean"] = float(np.mean(mfcc[i]))
        feats[f"mfcc_{i + 1}_std"] = float(np.std(mfcc[i]))
        feats[f"mfcc_delta_{i + 1}_mean"] = float(np.mean(mfcc_delta[i]))
        feats[f"mfcc_delta_{i + 1}_std"] = float(np.std(mfcc_delta[i]))

    # Olası NaN/Inf değerlerini temizle
    for k, v in feats.items():
        if not np.isfinite(v):
            feats[k] = 0.0

    return feats


def extract_feature_vector(
    y: np.ndarray,
    sr: int = 22050,
    duration_sec: float = 2.0,
) -> np.ndarray:
    """`FEATURE_NAMES` sırasıyla 1D float32 numpy dizisi döndürür."""
    feat_dict = extract_feature_dict(y, sr=sr, duration_sec=duration_sec)
    return np.array([feat_dict[name] for name in FEATURE_NAMES], dtype=np.float32)


def augment_training_audio(
    y: np.ndarray,
    sr: int = 22050,
    rng: np.random.Generator | None = None,
) -> list[np.ndarray]:
    """SADECE eğitim (train) ayrımına uygulanacak gerçekçi ses çoğaltmaları üretir.

    Veri sızıntısını (data leakage) önlemek için test/doğrulama verisine ASLA uygulanmaz.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    y = np.asarray(y, dtype=np.float32)
    augmented: list[np.ndarray] = []

    # 1. Zaman kaydırma (±0.12 sn) + hafif ortam gürültüsü
    shift = int(rng.integers(-int(0.12 * sr), int(0.12 * sr) + 1))
    y_shift = np.zeros_like(y)
    if shift > 0:
        y_shift[shift:] = y[:-shift]
    elif shift < 0:
        y_shift[:shift] = y[-shift:]
    else:
        y_shift[:] = y
    noise_std = float(rng.uniform(0.001, 0.005))
    y_shift = y_shift + rng.normal(0.0, noise_std, size=y.shape).astype(np.float32)
    augmented.append(np.clip(y_shift, -1.0, 1.0))

    # 2. Mikrofon mesafesi / kazanç değişimi + hafif gürültü
    gain = float(rng.uniform(0.70, 1.25))
    noise2 = rng.normal(0.0, 0.0025, size=y.shape).astype(np.float32)
    augmented.append(np.clip(y * gain + noise2, -1.0, 1.0))

    # 3. Küçük doğal perde sapması (±0.40 yarım-ton)
    n_steps = float(rng.uniform(-0.40, 0.40))
    y_pitch = librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)
    augmented.append(np.clip(y_pitch.astype(np.float32), -1.0, 1.0))

    return augmented
