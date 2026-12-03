"""Mikrofon kaydı, ses oynatma, WAV veri seti yönetimi ve canlı ıslık yakalayıcı."""

from __future__ import annotations

import queue
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
import sounddevice as sd
import soundfile as sf

from src.audio.dsp import compute_whistle_activity
from src.config_manager import DATASET_DIR


def list_input_devices() -> list[dict[str, Any]]:
    """Sistemdeki kullanılabilir mikrofon giriş cihazlarını listeler."""
    devices = []
    try:
        all_devs = sd.query_devices()
        default_in = sd.default.device[0]
        for idx, dev in enumerate(all_devs):
            if int(dev.get("max_input_channels", 0)) > 0:
                devices.append(
                    {
                        "index": idx,
                        "name": str(dev.get("name", f"Mikrofon {idx}")),
                        "is_default": idx == default_in,
                    }
                )
    except Exception:
        pass
    return devices


def record_fixed_window(
    duration_sec: float = 2.0,
    sr: int = 22050,
    device: int | None = None,
) -> np.ndarray:
    """Belirtilen süre boyunca mono float32 ses kaydı alır."""
    frames = int(round(duration_sec * sr))
    rec = sd.rec(
        frames,
        samplerate=sr,
        channels=1,
        dtype="float32",
        device=device,
    )
    sd.wait()
    return rec.reshape(-1).astype(np.float32)


def play_audio(y: np.ndarray, sr: int = 22050) -> None:
    """Ses dizisini hoparlörden oynatır (non-blocking)."""
    if y is None or y.size == 0:
        return
    sd.stop()
    sd.play(np.asarray(y, dtype=np.float32), samplerate=sr)


def save_wav_sample(
    y: np.ndarray,
    cmd_id: str,
    sr: int = 22050,
    dataset_dir: Path = DATASET_DIR,
) -> Path:
    """Kaydı `dataset/<cmd_id>/` altına 16-bit PCM WAV olarak kaydeder."""
    target_dir = dataset_dir / cmd_id
    target_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(target_dir.glob("*.wav"))
    seq = len(existing) + 1
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    out_path = target_dir / f"{cmd_id}_{stamp}_{seq:03d}.wav"
    sf.write(str(out_path), np.asarray(y, dtype=np.float32), sr, subtype="PCM_16")
    return out_path


class LiveWhistleListener:
    """Gerçek zamanlı mikrofondan halka tampon (ring buffer) ile ıslık pencereleri yakalar.

    Islık başladığında hemen kesmek yerine (2'li veya yükselen ıslığı bölmemek için),
    `0.15 sn` ön-kayıt (pre-roll) ile tam `window_sec` (örn. 2.0 sn) pencereyi ya da
    ıslık bitişinden sonraki sessizliği bekleyip eksiksiz pencereyi sınıflandırıcıya iletir.
    """

    def __init__(
        self,
        on_window_captured: Callable[[np.ndarray, dict[str, Any]], None],
        on_level_update: Callable[[float, bool, float], None] | None = None,
        sr: int = 22050,
        window_sec: float = 2.0,
        cooldown_sec: float = 1.2,
        rms_threshold: float = 0.015,
        device: int | None = None,
    ) -> None:
        self.on_window_captured = on_window_captured
        self.on_level_update = on_level_update
        self.sr = sr
        self.window_sec = window_sec
        self.cooldown_sec = cooldown_sec
        self.rms_threshold = rms_threshold
        self.device = device

        self._running = False
        self._stream: sd.InputStream | None = None
        self._thread: threading.Thread | None = None
        self._audio_q: queue.Queue[np.ndarray] = queue.Queue()

    @property
    def is_running(self) -> bool:
        return self._running

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        blocksize = int(self.sr * 0.1)  # 100 ms bloklar
        self._stream = sd.InputStream(
            samplerate=self.sr,
            channels=1,
            dtype="float32",
            blocksize=blocksize,
            device=self.device,
            callback=self._audio_callback,
        )
        self._stream.start()
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

    def _audio_callback(
        self, indata: np.ndarray, frames: int, time_info: Any, status: Any
    ) -> None:
        if self._running:
            self._audio_q.put(indata[:, 0].copy())

    def _worker_loop(self) -> None:
        win_samples = int(round(self.window_sec * self.sr))
        preroll_samples = int(round(0.18 * self.sr))
        ring_len = win_samples + preroll_samples + self.sr
        ring = np.zeros(ring_len, dtype=np.float32)

        capturing = False
        samples_since_onset = 0
        silent_chunks = 0
        cooldown_until = 0.0

        while self._running:
            try:
                chunk = self._audio_q.get(timeout=0.2)
            except queue.Empty:
                continue

            c_len = chunk.size
            ring = np.roll(ring, -c_len)
            ring[-c_len:] = chunk

            wad = compute_whistle_activity(
                chunk, sr=self.sr, rms_threshold=self.rms_threshold
            )
            if self.on_level_update is not None:
                self.on_level_update(
                    wad["rms"], wad["is_whistle_like"], wad["dominant_freq_hz"]
                )

            now = time.monotonic()
            if now < cooldown_until:
                capturing = False
                samples_since_onset = 0
                silent_chunks = 0
                continue

            if not capturing:
                if wad["is_whistle_like"]:
                    capturing = True
                    samples_since_onset = c_len
                    silent_chunks = 0
            else:
                samples_since_onset += c_len
                if wad["rms"] < self.rms_threshold * 0.65:
                    silent_chunks += 1
                else:
                    silent_chunks = 0

                target_after_onset = win_samples - preroll_samples
                # Pencere dolduğunda VEYA en az 0.7 sn geçip 0.45 sn sessizlik oluştuğunda yakala
                enough_silence = (
                    samples_since_onset >= int(0.70 * self.sr) and silent_chunks >= 4
                )
                if samples_since_onset >= target_after_onset or enough_silence:
                    total_span = samples_since_onset + preroll_samples
                    if total_span >= win_samples:
                        window = ring[-total_span : -total_span + win_samples].copy()
                    else:
                        # Erken biten ıslığı win_samples boyutunda al (sonunda doğal sessizlik ile)
                        window = ring[-win_samples:].copy()

                    full_wad = compute_whistle_activity(
                        window, sr=self.sr, rms_threshold=self.rms_threshold * 0.6
                    )
                    self.on_window_captured(window, full_wad)
                    capturing = False
                    samples_since_onset = 0
                    silent_chunks = 0
                    cooldown_until = time.monotonic() + self.cooldown_sec
