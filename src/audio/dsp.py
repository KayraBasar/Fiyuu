"""Ses ön-işleme, ıslık aktivite algılama (WAD) ve perde/ritim analizi."""

from __future__ import annotations

from typing import Any

import librosa
import numpy as np
from scipy.ndimage import binary_closing, binary_opening
from scipy.signal import butter, sosfiltfilt

WHISTLE_MIN_HZ = 480.0
WHISTLE_MAX_HZ = 4200.0


def bandpass_whistle(
    y: np.ndarray,
    sr: int = 22050,
    low_hz: float = 450.0,
    high_hz: float = 4500.0,
) -> np.ndarray:
    """İnsan ıslığı frekans bandına (450–4500 Hz) sıfır fazlı Butterworth filtre uygular."""
    if y.size < 32:
        return y.astype(np.float32, copy=True)
    nyq = 0.5 * sr
    high_clipped = min(high_hz, nyq * 0.95)
    sos = butter(4, [low_hz, high_clipped], btype="bandpass", fs=sr, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)


def normalize_audio(y: np.ndarray, min_peak: float = 0.015) -> np.ndarray:
    """Yeterli genliğe sahip sinyali tepe değerine göre [-1, 1] aralığına normalize eder."""
    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        return y
    y = y - float(np.mean(y))
    peak = float(np.max(np.abs(y)))
    if peak >= min_peak:
        return (y / (peak + 1e-8)).astype(np.float32)
    return y


def compute_whistle_activity(
    y: np.ndarray,
    sr: int = 22050,
    rms_threshold: float = 0.012,
) -> dict[str, Any]:
    """Sinyalin ıslık benzeri dar-bant tonal enerji içerip içermediğini hızlıca hesaplar."""
    y = np.asarray(y, dtype=np.float32)
    if y.size < 64:
        return {
            "rms": 0.0,
            "peak": 0.0,
            "whistle_band_ratio": 0.0,
            "spectral_crest": 0.0,
            "dominant_freq_hz": 0.0,
            "is_whistle_like": False,
        }

    rms = float(np.sqrt(np.mean(np.square(y)) + 1e-12))
    peak = float(np.max(np.abs(y)))

    win = np.hanning(y.size)
    spec_power = np.square(np.abs(np.fft.rfft(y * win)))
    freqs = np.fft.rfftfreq(y.size, d=1.0 / sr)

    total_power = float(np.sum(spec_power)) + 1e-12
    band_mask = (freqs >= WHISTLE_MIN_HZ) & (freqs <= WHISTLE_MAX_HZ)
    band_power_arr = spec_power[band_mask]
    band_freqs = freqs[band_mask]

    if band_power_arr.size == 0:
        return {
            "rms": rms,
            "peak": peak,
            "whistle_band_ratio": 0.0,
            "spectral_crest": 0.0,
            "dominant_freq_hz": 0.0,
            "is_whistle_like": False,
        }

    band_power = float(np.sum(band_power_arr))
    whistle_band_ratio = band_power / total_power
    max_idx = int(np.argmax(band_power_arr))
    max_bin_power = float(band_power_arr[max_idx])
    mean_bin_power = float(np.mean(band_power_arr)) + 1e-12
    spectral_crest = max_bin_power / mean_bin_power
    dominant_freq_hz = float(band_freqs[max_idx])

    is_whistle_like = bool(
        rms >= rms_threshold
        and whistle_band_ratio >= 0.42
        and spectral_crest >= 7.5
    )

    return {
        "rms": rms,
        "peak": peak,
        "whistle_band_ratio": whistle_band_ratio,
        "spectral_crest": spectral_crest,
        "dominant_freq_hz": dominant_freq_hz,
        "is_whistle_like": is_whistle_like,
    }


def detect_pulses(
    y: np.ndarray,
    sr: int = 22050,
    frame_length: int = 1024,
    hop_length: int = 256,
) -> tuple[int, list[float], np.ndarray, np.ndarray]:
    """Islık darbe (pulse) sayısını, sürelerini ve aktif çerçeve maskesini bulur."""
    y_filt = bandpass_whistle(y, sr=sr)
    rms_env = librosa.feature.rms(
        y=y_filt, frame_length=frame_length, hop_length=hop_length
    )[0]

    max_rms = float(np.max(rms_env)) if rms_env.size else 0.0
    if max_rms < 0.008:
        empty_mask = np.zeros_like(rms_env, dtype=bool)
        return 0, [], empty_mask, rms_env

    thresh = max(0.20 * max_rms, 0.008)
    raw_mask = rms_env >= thresh

    # Mikro boşlukları kapat (~35 ms) ve çok kısa çıtırtıları temizle (~35 ms)
    gap_frames = max(1, int(round(0.035 * sr / hop_length)))
    min_pulse_frames = max(2, int(round(0.045 * sr / hop_length)))

    mask = binary_closing(raw_mask, structure=np.ones(gap_frames, dtype=bool))
    mask = binary_opening(mask, structure=np.ones(min_pulse_frames, dtype=bool))

    # Bitişik aktif bölgeleri say
    padded = np.concatenate([[False], mask, [False]])
    diffs = np.diff(padded.astype(int))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]

    frame_sec = hop_length / float(sr)
    durations = [
        float((e - s) * frame_sec)
        for s, e in zip(starts, ends)
        if (e - s) >= min_pulse_frames
    ]
    return len(durations), durations, mask, rms_env


def extract_pitch_contour(
    y: np.ndarray,
    sr: int = 22050,
    frame_length: int = 1024,
    hop_length: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zaman ekseni (sn), f0 perde eğrisi (Hz, sessiz yerler NaN) ve aktif maskeyi döndürür."""
    y_filt = bandpass_whistle(y, sr=sr)
    _, _, active_mask, _ = detect_pulses(
        y, sr=sr, frame_length=frame_length, hop_length=hop_length
    )

    if y_filt.size < frame_length:
        y_filt = np.pad(y_filt, (0, frame_length - y_filt.size))

    f0 = librosa.yin(
        y_filt,
        fmin=WHISTLE_MIN_HZ,
        fmax=WHISTLE_MAX_HZ,
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    n_frames = min(f0.size, active_mask.size)
    f0 = f0[:n_frames].astype(np.float32)
    active_mask = active_mask[:n_frames]

    valid = (
        active_mask
        & np.isfinite(f0)
        & (f0 >= WHISTLE_MIN_HZ * 0.98)
        & (f0 <= WHISTLE_MAX_HZ * 0.98)
    )
    f0_masked = np.where(valid, f0, np.nan)
    times = librosa.frames_to_time(
        np.arange(n_frames), sr=sr, hop_length=hop_length
    )
    return times, f0_masked, valid
