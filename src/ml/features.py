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

# Frekans-bağımsız (Pitch-Invariant) Ritim, Zarf ve Bağıl Yarım-Ton Desen Öznitelikleri
RHYTHM_FEATURE_NAMES: list[str] = [
    "raw_rms",
    "raw_peak",
    "num_pulses",
    "active_duration_sec",
    "active_ratio",
    "first_pulse_sec",
    "last_pulse_sec",
    "pulse_ratio_last_first",
    "mean_pulse_sec",
    "std_pulse_sec",
    "pause_total_sec",
    "rms_env_std",
    "temporal_centroid_norm",
]

REL_PITCH_FEATURE_NAMES: list[str] = [
    "voiced_ratio",
    *[f"rel_f0_bin_{i}" for i in range(1, 9)],
    "rel_f0_slope_st",
    "rel_f0_curvature_st",
    "rel_f0_range_st",
    "rel_f0_std_st",
    "rel_f0_iqr_st",
    "rel_f0_delta_end_start_st",
    "rel_f0_peak_pos_norm",
    "rel_f0_trough_pos_norm",
    "rel_f0_up_ratio",
    "rel_f0_down_ratio",
    "f0_vibrato_rate",
]

TONALITY_INVARIANT_FEATURE_NAMES: list[str] = [
    "whistle_band_ratio",
    "spectral_crest",
    "spectral_flatness_mean",
    "spectral_flatness_min",
    "spectral_centroid_std",
]

DYNAMIC_MFCC_FEATURE_NAMES: list[str] = (
    [f"mfcc_{i}_std" for i in range(1, N_MFCC + 1)]
    + [f"mfcc_delta_{i}_mean" for i in range(1, N_MFCC + 1)]
    + [f"mfcc_delta_{i}_std" for i in range(1, N_MFCC + 1)]
)

# Yalnızca desene (ritim, perde hareketi şekli, tonalite ve spektral dinamik) bakan küme
PATTERN_FEATURE_NAMES: list[str] = (
    RHYTHM_FEATURE_NAMES
    + REL_PITCH_FEATURE_NAMES
    + TONALITY_INVARIANT_FEATURE_NAMES
    + DYNAMIC_MFCC_FEATURE_NAMES
)

# Mutlak frekans (Hz) ve statik MFCC ortalamaları (ablation / kıyaslama için korunur)
ABSOLUTE_FREQ_FEATURE_NAMES: list[str] = [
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
    "spectral_centroid_mean",
    "spectral_bandwidth_mean",
    "spectral_rolloff_mean",
    "zcr_mean",
    *[f"mfcc_{i}_mean" for i in range(1, N_MFCC + 1)],
]

# Tam öznitelik listesi (Desen + Mutlak Frekans)
FEATURE_NAMES: list[str] = PATTERN_FEATURE_NAMES + ABSOLUTE_FREQ_FEATURE_NAMES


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
    """Tek bir ses penceresinden yorumlanabilir akustik öznitelik sözlüğü çıkarır."""
    y_fixed = fix_audio_length(y, sr=sr, duration_sec=duration_sec)
    wad = compute_whistle_activity(y_fixed, sr=sr)

    y_norm = normalize_audio(y_fixed, min_peak=0.012)
    hop_length = 256
    frame_length = 1024

    # 1. Ritim / Darbe (Pulse) ve Duraklama Analizi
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
    mean_pulse_sec = float(np.mean(pulse_durs)) if pulse_durs else 0.0
    std_pulse_sec = float(np.std(pulse_durs)) if len(pulse_durs) >= 2 else 0.0

    active_idx = np.where(active_mask)[0]
    if active_idx.size >= 2:
        total_span_sec = float((active_idx[-1] - active_idx[0] + 1) * hop_length / float(sr))
        pause_total_sec = max(0.0, total_span_sec - active_duration_sec)
    else:
        pause_total_sec = 0.0

    rms_env_std = float(np.std(rms_env)) if rms_env.size else 0.0

    if np.sum(rms_env) > 1e-6:
        idx_norm = np.linspace(0.0, 1.0, rms_env.size)
        temporal_centroid_norm = float(np.sum(idx_norm * rms_env) / np.sum(rms_env))
    else:
        temporal_centroid_norm = 0.5

    # 2. Perde Eğrisi (f0 Pitch Contour) Analizi: Mutlak Hz + Bağıl Yarım-Ton (Pitch-Invariant)
    _, f0_masked, _ = extract_pitch_contour(
        y_norm, sr=sr, frame_length=frame_length, hop_length=hop_length
    )
    valid_f0 = f0_masked[np.isfinite(f0_masked)]
    voiced_ratio = float(valid_f0.size) / float(max(1, f0_masked.size))

    rel_bins = [0.0] * 8
    rel_f0_slope_st = 0.0
    rel_f0_curvature_st = 0.0
    rel_f0_range_st = 0.0
    rel_f0_std_st = 0.0
    rel_f0_iqr_st = 0.0
    rel_f0_delta_end_start_st = 0.0
    rel_f0_peak_pos_norm = 0.5
    rel_f0_trough_pos_norm = 0.5
    rel_f0_up_ratio = 0.0
    rel_f0_down_ratio = 0.0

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

        # Bağıl yarım-ton konturu: p(t) = 12 * log2(f0(t) / median(f0))
        f0_med = float(np.median(valid_f0))
        rel_st = 12.0 * np.log2(np.maximum(valid_f0, 1e-3) / max(f0_med, 1e-3))

        # 8 eşit dilimlik normalize kontur profili
        bin_chunks = np.array_split(rel_st, 8)
        for bi, chunk in enumerate(bin_chunks):
            if chunk.size > 0:
                rel_bins[bi] = float(np.median(chunk))
            elif bi > 0:
                rel_bins[bi] = rel_bins[bi - 1]

        rel_poly1 = np.polyfit(t_rel, rel_st, deg=1)
        rel_f0_slope_st = float(rel_poly1[0])
        if rel_st.size >= 5:
            rel_poly2 = np.polyfit(t_rel, rel_st, deg=2)
            rel_f0_curvature_st = float(rel_poly2[0])

        rel_f0_range_st = float(np.max(rel_st) - np.min(rel_st))
        rel_f0_std_st = float(np.std(rel_st))
        rq75, rq25 = np.percentile(rel_st, [75, 25])
        rel_f0_iqr_st = float(rq75 - rq25)
        rel_f0_delta_end_start_st = float(np.mean(rel_bins[6:]) - np.mean(rel_bins[:2]))
        rel_f0_peak_pos_norm = float(np.argmax(rel_st)) / float(max(1, rel_st.size - 1))
        rel_f0_trough_pos_norm = float(np.argmin(rel_st)) / float(max(1, rel_st.size - 1))

        st_diffs = np.diff(rel_st)
        if st_diffs.size > 0:
            rel_f0_up_ratio = float(np.mean(st_diffs > 0.08))
            rel_f0_down_ratio = float(np.mean(st_diffs < -0.08))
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
        "mean_pulse_sec": mean_pulse_sec,
        "std_pulse_sec": std_pulse_sec,
        "pause_total_sec": pause_total_sec,
        "rms_env_std": rms_env_std,
        "temporal_centroid_norm": temporal_centroid_norm,
        "voiced_ratio": voiced_ratio,
        "rel_f0_slope_st": rel_f0_slope_st,
        "rel_f0_curvature_st": rel_f0_curvature_st,
        "rel_f0_range_st": rel_f0_range_st,
        "rel_f0_std_st": rel_f0_std_st,
        "rel_f0_iqr_st": rel_f0_iqr_st,
        "rel_f0_delta_end_start_st": rel_f0_delta_end_start_st,
        "rel_f0_peak_pos_norm": rel_f0_peak_pos_norm,
        "rel_f0_trough_pos_norm": rel_f0_trough_pos_norm,
        "rel_f0_up_ratio": rel_f0_up_ratio,
        "rel_f0_down_ratio": rel_f0_down_ratio,
        "f0_vibrato_rate": f0_vibrato_rate,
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

    for bi in range(8):
        feats[f"rel_f0_bin_{bi + 1}"] = rel_bins[bi]

    for i in range(N_MFCC):
        feats[f"mfcc_{i + 1}_mean"] = float(np.mean(mfcc[i]))
        feats[f"mfcc_{i + 1}_std"] = float(np.std(mfcc[i]))
        feats[f"mfcc_delta_{i + 1}_mean"] = float(np.mean(mfcc_delta[i]))
        feats[f"mfcc_delta_{i + 1}_std"] = float(np.std(mfcc_delta[i]))

    for k, v in feats.items():
        if not np.isfinite(v):
            feats[k] = 0.0

    return feats


def extract_feature_vector(
    y: np.ndarray,
    sr: int = 22050,
    duration_sec: float = 2.0,
    feature_names: list[str] | None = None,
) -> np.ndarray:
    """Belirtilen öznitelik sırasıyla (varsayılan `FEATURE_NAMES`) 1D float32 numpy dizisi döndürür."""
    names = FEATURE_NAMES if feature_names is None else feature_names
    feat_dict = extract_feature_dict(y, sr=sr, duration_sec=duration_sec)
    return np.array([feat_dict[name] for name in names], dtype=np.float32)


def augment_training_audio(
    y: np.ndarray,
    sr: int = 22050,
    rng: np.random.Generator | None = None,
) -> list[np.ndarray]:
    """SADECE eğitim (train) ayrımına uygulanacak gerçekçi ses çoğaltmaları üretir.

    Kalın/ince ıslık farklılıklarını görmezden gelip desene odaklanmayı öğretmek için
    geniş perde kaydırma (`±1.5` ila `±4.5` yarım-ton) içerir.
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

    # 3. Geniş yukarı perde kaydırma (+1.5 .. +4.5 yarım-ton)
    up_steps = float(rng.uniform(1.5, 4.5))
    y_up = librosa.effects.pitch_shift(y, sr=sr, n_steps=up_steps)
    augmented.append(np.clip(y_up.astype(np.float32), -1.0, 1.0))

    # 4. Geniş aşağı perde kaydırma (-4.5 .. -1.5 yarım-ton)
    down_steps = float(rng.uniform(-4.5, -1.5))
    y_down = librosa.effects.pitch_shift(y, sr=sr, n_steps=down_steps)
    augmented.append(np.clip(y_down.astype(np.float32), -1.0, 1.0))

    return augmented
