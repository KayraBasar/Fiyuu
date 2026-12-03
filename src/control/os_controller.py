"""Windows bilgisayar kontrol modülü (C DLL + ctypes köprüsü)."""

from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
C_EXT_DIR = PROJECT_ROOT / "c_ext"
DLL_PATH = C_EXT_DIR / "win_control.dll"
BUILD_BAT = C_EXT_DIR / "build_dll.bat"

# Kullanıcı arayüzünde gösterilecek aksiyon kataloğu
AVAILABLE_ACTIONS: dict[str, str] = {
    "volume_up": "Sesi Aç (+%4)",
    "volume_down": "Sesi Kıs (-%4)",
    "volume_mute": "Sesi Kapat / Aç (Mute)",
    "media_play_pause": "Medya Oynat / Duraklat",
    "media_next": "Sonraki Parça",
    "media_prev": "Önceki Parça",
    "show_desktop": "Masaüstünü Göster (Win+D)",
    "switch_window": "Pencere Değiştir (Alt+Tab)",
    "screenshot": "Ekran Alıntısı Aracı (Win+Shift+S)",
    "scroll_down": "Sayfayı Aşağı Kaydır",
    "scroll_up": "Sayfayı Yukarı Kaydır",
    "minimize_window": "Aktif Pencereyi Küçült",
    "maximize_window": "Aktif Pencereyi Büyüt",
    "virtual_desktop_next": "Sonraki Sanal Masaüstü",
    "virtual_desktop_prev": "Önceki Sanal Masaüstü",
    "open_browser": "Web Tarayıcısını Aç",
    "lock_screen": "Ekranı Kilitle (Win+L)",
    "none": "Eylem Yok (Arka Plan / Gürültü)",
}


class OSController:
    """Derlenmiş `win_control.dll` C kütüphanesini `ctypes` ile çağırır.

    Eğer `.dll` bulunamazsa otomatik derlemeyi dener; derleyici olmayan bir
    ortama taşınırsa doğrudan `ctypes.windll.user32` Win32 C API yedek katmanını kullanır.
    """

    def __init__(self, auto_build: bool = True) -> None:
        self._dll: ctypes.CDLL | None = None
        self.backend_name: str = "Başlatılmadı"
        self._load_or_build(auto_build=auto_build)
        self._dispatch: dict[str, Callable[[], bool]] = self._build_dispatch()

    def _load_or_build(self, auto_build: bool = True) -> None:
        if not DLL_PATH.exists() and auto_build and BUILD_BAT.exists():
            try:
                subprocess.run(
                    ["cmd.exe", "/c", str(BUILD_BAT)],
                    cwd=str(C_EXT_DIR),
                    check=False,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
            except Exception:
                pass

        if DLL_PATH.exists():
            try:
                dll = ctypes.CDLL(str(DLL_PATH))
                dll.wc_ping.restype = ctypes.c_int
                dll.wc_volume_up.argtypes = [ctypes.c_int]
                dll.wc_volume_up.restype = ctypes.c_int
                dll.wc_volume_down.argtypes = [ctypes.c_int]
                dll.wc_volume_down.restype = ctypes.c_int
                dll.wc_scroll.argtypes = [ctypes.c_int]
                dll.wc_scroll.restype = ctypes.c_int
                dll.wc_send_vk.argtypes = [ctypes.c_ushort]
                dll.wc_send_vk.restype = ctypes.c_int

                for fn_name in (
                    "wc_volume_mute",
                    "wc_media_play_pause",
                    "wc_media_next",
                    "wc_media_prev",
                    "wc_show_desktop",
                    "wc_switch_window",
                    "wc_screenshot",
                    "wc_lock_screen",
                    "wc_virtual_desktop_next",
                    "wc_virtual_desktop_prev",
                    "wc_minimize_window",
                    "wc_maximize_window",
                    "wc_open_browser",
                ):
                    getattr(dll, fn_name).restype = ctypes.c_int

                if dll.wc_ping() == 200:
                    self._dll = dll
                    self.backend_name = "C Native Modülü (win_control.dll)"
                    return
            except OSError:
                self._dll = None

        self.backend_name = "Win32 ctypes Yedek Katmanı (user32.dll)"

    @property
    def is_native_c_loaded(self) -> bool:
        return self._dll is not None

    def _fallback_tap_vk(self, vk: int) -> bool:
        if not hasattr(ctypes, "windll"):
            return False
        keyeventf_keyup = 0x0002
        ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
        ctypes.windll.user32.keybd_event(vk, 0, keyeventf_keyup, 0)
        return True

    def _build_dispatch(self) -> dict[str, Callable[[], bool]]:
        if self._dll is not None:
            d = self._dll
            return {
                "volume_up": lambda: bool(d.wc_volume_up(2)),
                "volume_down": lambda: bool(d.wc_volume_down(2)),
                "volume_mute": lambda: bool(d.wc_volume_mute()),
                "media_play_pause": lambda: bool(d.wc_media_play_pause()),
                "media_next": lambda: bool(d.wc_media_next()),
                "media_prev": lambda: bool(d.wc_media_prev()),
                "show_desktop": lambda: bool(d.wc_show_desktop()),
                "switch_window": lambda: bool(d.wc_switch_window()),
                "screenshot": lambda: bool(d.wc_screenshot()),
                "scroll_down": lambda: bool(d.wc_scroll(-360)),
                "scroll_up": lambda: bool(d.wc_scroll(360)),
                "minimize_window": lambda: bool(d.wc_minimize_window()),
                "maximize_window": lambda: bool(d.wc_maximize_window()),
                "virtual_desktop_next": lambda: bool(d.wc_virtual_desktop_next()),
                "virtual_desktop_prev": lambda: bool(d.wc_virtual_desktop_prev()),
                "open_browser": lambda: bool(d.wc_open_browser()),
                "lock_screen": lambda: bool(d.wc_lock_screen()),
                "none": lambda: True,
            }

        return {
            "volume_up": lambda: self._fallback_tap_vk(0xAF) and self._fallback_tap_vk(0xAF),
            "volume_down": lambda: self._fallback_tap_vk(0xAE) and self._fallback_tap_vk(0xAE),
            "volume_mute": lambda: self._fallback_tap_vk(0xAD),
            "media_play_pause": lambda: self._fallback_tap_vk(0xB3),
            "media_next": lambda: self._fallback_tap_vk(0xB0),
            "media_prev": lambda: self._fallback_tap_vk(0xB1),
            "show_desktop": lambda: False,
            "switch_window": lambda: False,
            "screenshot": lambda: self._fallback_tap_vk(0x2C),
            "scroll_down": lambda: False,
            "scroll_up": lambda: False,
            "minimize_window": lambda: False,
            "maximize_window": lambda: False,
            "virtual_desktop_next": lambda: False,
            "virtual_desktop_prev": lambda: False,
            "open_browser": lambda: False,
            "lock_screen": lambda: bool(ctypes.windll.user32.LockWorkStation()) if hasattr(ctypes, "windll") else False,
            "none": lambda: True,
        }

    def execute(self, action_key: str) -> tuple[bool, str]:
        """Belirtilen aksiyonu çalıştırır ve `(başarılı_mı, açıklama)` döndürür."""
        label = AVAILABLE_ACTIONS.get(action_key, action_key)
        if action_key == "none":
            return True, "Arka plan sesi algılandı (komut tetiklenmedi)."
        handler = self._dispatch.get(action_key)
        if handler is None:
            return False, f"Bilinmeyen aksiyon: {action_key}"
        ok = handler()
        if ok:
            return True, f"Çalıştırıldı: {label} [{self.backend_name}]"
        return False, f"Aksiyon başarısız oldu: {label}"
