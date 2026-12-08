"""Mikrofon kaydı, ses oynatma, WAV veri seti yönetimi ve canlı ıslık yakalayıcı."""

from __future__ import annotations

import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import librosa
import numpy as np
import sounddevice as sd
import soundfile as sf

from src.audio.dsp import compute_whistle_activity
from src.config_manager import DATASET_DIR

_PS_MIC_CS = r'''
using System;
using System.Runtime.InteropServices;
[Guid("5CDF2C82-841E-4546-9722-0CF74078229A"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IAudioEndpointVolume {
    int RegisterControlChangeNotify(IntPtr p);
    int UnregisterControlChangeNotify(IntPtr p);
    int GetChannelCount(out uint pnChannelCount);
    int SetMasterVolumeLevel(float fLevelDB, ref Guid pguidEventContext);
    int SetMasterVolumeLevelScalar(float fLevel, ref Guid pguidEventContext);
    int GetMasterVolumeLevel(out float pfLevelDB);
    int GetMasterVolumeLevelScalar(out float pfLevel);
    int SetChannelVolumeLevel(uint nChannel, float fLevelDB, ref Guid pguidEventContext);
    int SetChannelVolumeLevelScalar(uint nChannel, float fLevel, ref Guid pguidEventContext);
    int GetChannelVolumeLevel(uint nChannel, out float pfLevelDB);
    int GetChannelVolumeLevelScalar(uint nChannel, out float pfLevel);
    int SetMute([MarshalAs(UnmanagedType.Bool)] bool bMute, ref Guid pguidEventContext);
    int GetMute(out bool pbMute);
}
[Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDevice {
    int Activate(ref Guid iid, int dwClsCtx, IntPtr pActivationParams, [MarshalAs(UnmanagedType.IUnknown)] out object ppInterface);
}
[Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDeviceEnumerator {
    int EnumAudioEndpoints(int dataFlow, int dwStateMask, out IntPtr ppDevices);
    int GetDefaultAudioEndpoint(int dataFlow, int role, out IMMDevice ppDevice);
}
[ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")] class MMDeviceEnumeratorComObject {}
public class FiyuuMicCtl {
    private static IAudioEndpointVolume GetVol() {
        var en = (IMMDeviceEnumerator)(new MMDeviceEnumeratorComObject());
        IMMDevice dev;
        en.GetDefaultAudioEndpoint(1, 0, out dev);
        object obj;
        Guid iid = typeof(IAudioEndpointVolume).GUID;
        dev.Activate(ref iid, 23, IntPtr.Zero, out obj);
        return (IAudioEndpointVolume)obj;
    }
    public static string GetStatus() {
        var v = GetVol();
        float lvl; bool muted;
        v.GetMasterVolumeLevelScalar(out lvl);
        v.GetMute(out muted);
        return (muted ? "1" : "0") + "|" + Math.Round(lvl * 100.0, 1).ToString(System.Globalization.CultureInfo.InvariantCulture);
    }
    public static string UnmuteAndEnsureLevel() {
        var v = GetVol();
        Guid ctx = Guid.Empty;
        v.SetMute(false, ref ctx);
        float lvl;
        v.GetMasterVolumeLevelScalar(out lvl);
        if (lvl < 0.50f) { v.SetMasterVolumeLevelScalar(0.80f, ref ctx); }
        return GetStatus();
    }
}
'''


def _run_ps_mic_ctl(method_call: str) -> dict[str, Any]:
    if sys.platform != "win32":
        return {"supported": False, "muted": False, "volume_pct": 100.0}
    try:
        cmd = f'Add-Type -TypeDefinition @"\n{_PS_MIC_CS}\n"@; [FiyuuMicCtl]::{method_call}'
        res = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", cmd],
            capture_output=True,
            text=True,
            timeout=6,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        out = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else ""
        if "|" in out:
            m_str, v_str = out.split("|", 1)
            return {
                "supported": True,
                "muted": m_str.strip() == "1",
                "volume_pct": float(v_str.strip()),
            }
    except Exception:
        pass
    return {"supported": False, "muted": False, "volume_pct": 100.0}


def get_windows_mic_status() -> dict[str, Any]:
    """Windows varsayılan mikrofonunun ses seviyesi ve sessize alınma (Mute) durumunu okur."""
    return _run_ps_mic_ctl("GetStatus()")


def unmute_windows_mic() -> dict[str, Any]:
    """Kullanıcı isteğiyle Windows varsayılan mikrofonunun Mute kilidini açar."""
    res = _run_ps_mic_ctl("UnmuteAndEnsureLevel()")
    if not res.get("supported"):
        return get_windows_mic_status()
    return res


def list_input_devices() -> list[dict[str, Any]]:
    """Sistemdeki kullanılabilir mikrofon giriş cihazlarını (varsayılan en üstte) listeler."""
    devices: list[dict[str, Any]] = []
    try:
        hostapis = sd.query_hostapis()
        all_devs = sd.query_devices()
        default_in = sd.default.device[0]
        for idx, dev in enumerate(all_devs):
            if int(dev.get("max_input_channels", 0)) > 0:
                api_idx = int(dev.get("hostapi", 0))
                api_name = (
                    str(hostapis[api_idx].get("name", ""))
                    if 0 <= api_idx < len(hostapis)
                    else ""
                )
                devices.append(
                    {
                        "index": idx,
                        "name": str(dev.get("name", f"Mikrofon {idx}")),
                        "hostapi": api_name,
                        "default_samplerate": int(dev.get("default_samplerate", 44100)),
                        "max_input_channels": int(dev.get("max_input_channels", 1)),
                        "is_default": idx == default_in,
                    }
                )
    except Exception:
        pass
    devices.sort(key=lambda d: (0 if d["is_default"] else 1, d["index"]))
    return devices


def resolve_capture_settings(
    device: int | None,
    target_sr: int = 22050,
) -> tuple[int, int]:
    """Cihazın desteklediği güvenli `(capture_sr, capture_channels)` çiftini bulur.

    Özellikle Windows WASAPI mikrofonları yalnızca 48000 Hz veya 44100 Hz kabul
    ettiğinden, `22050 Hz` reddedilirse cihazın yerel örnekleme hızına otomatik geçer.
    """
    try:
        info = sd.query_devices(device, "input")
        native_sr = int(round(float(info.get("default_samplerate", 44100))))
        max_ch = max(1, int(info.get("max_input_channels", 1)))
    except Exception:
        native_sr = 44100
        max_ch = 1

    sr_candidates = [target_sr]
    for cand in (native_sr, 48000, 44100, 16000):
        if cand not in sr_candidates:
            sr_candidates.append(cand)

    ch_candidates = [1] if max_ch == 1 else [1, 2]

    for sr_try in sr_candidates:
        for ch_try in ch_candidates:
            try:
                sd.check_input_settings(
                    device=device,
                    channels=ch_try,
                    samplerate=sr_try,
                    dtype="float32",
                )
                return sr_try, ch_try
            except Exception:
                continue

    return native_sr, min(2, max_ch)


def record_fixed_window(
    duration_sec: float = 2.0,
    sr: int = 22050,
    device: int | None = None,
) -> np.ndarray:
    """Belirtilen süre boyunca mono float32 ses kaydı alır (WASAPI/48kHz otomatik uyumlu)."""
    capture_sr, capture_ch = resolve_capture_settings(device=device, target_sr=sr)
    frames = int(round(duration_sec * capture_sr))
    rec = sd.rec(
        frames,
        samplerate=capture_sr,
        channels=capture_ch,
        dtype="float32",
        device=device,
    )
    sd.wait()

    if rec.ndim > 1 and rec.shape[1] > 1:
        mono = np.mean(rec, axis=1).astype(np.float32)
    else:
        mono = rec.reshape(-1).astype(np.float32)

    if capture_sr != sr:
        mono = librosa.resample(mono, orig_sr=capture_sr, target_sr=sr).astype(np.float32)

    target_len = int(round(duration_sec * sr))
    if mono.size > target_len:
        mono = mono[:target_len]
    elif mono.size < target_len:
        mono = np.pad(mono, (0, target_len - mono.size))
    return mono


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

    WASAPI (48000 Hz) dahil tüm Windows mikrofonlarını otomatik örnekleyip 22050 Hz'e dönüştürür.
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

        self._capture_sr = sr
        self._capture_ch = 1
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
        self._capture_sr, self._capture_ch = resolve_capture_settings(
            device=self.device, target_sr=self.sr
        )
        self._running = True
        blocksize = int(round(self._capture_sr * 0.1))  # 100 ms bloklar
        self._stream = sd.InputStream(
            samplerate=self._capture_sr,
            channels=self._capture_ch,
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
            if indata.ndim > 1 and indata.shape[1] > 1:
                mono = np.mean(indata, axis=1).astype(np.float32)
            else:
                mono = indata[:, 0].copy()
            self._audio_q.put(mono)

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
                raw_chunk = self._audio_q.get(timeout=0.2)
            except queue.Empty:
                continue

            if self._capture_sr != self.sr:
                chunk = librosa.resample(
                    raw_chunk, orig_sr=self._capture_sr, target_sr=self.sr
                ).astype(np.float32)
            else:
                chunk = raw_chunk

            c_len = chunk.size
            if c_len == 0:
                continue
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
                enough_silence = (
                    samples_since_onset >= int(0.70 * self.sr) and silent_chunks >= 4
                )
                if samples_since_onset >= target_after_onset or enough_silence:
                    total_span = samples_since_onset + preroll_samples
                    if total_span >= win_samples:
                        window = ring[-total_span : -total_span + win_samples].copy()
                    else:
                        window = ring[-win_samples:].copy()

                    full_wad = compute_whistle_activity(
                        window, sr=self.sr, rms_threshold=self.rms_threshold * 0.6
                    )
                    self.on_window_captured(window, full_wad)
                    capturing = False
                    samples_since_onset = 0
                    silent_chunks = 0
                    cooldown_until = time.monotonic() + self.cooldown_sec
