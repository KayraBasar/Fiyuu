"""Saf Python Windows bilgisayar kontrol modülü (Win32 ctypes SendInput + API)."""

from __future__ import annotations

import ctypes
import time
import webbrowser
from ctypes import wintypes
from typing import Callable

# Kullanıcı arayüzünde gösterilecek aksiyon kataloğu (Yönerge C1-C10 + ek aksiyonlar)
AVAILABLE_ACTIONS: dict[str, str] = {
    "volume_up": "Sesi Aç (+%4)",
    "volume_down": "Sesi Kıs (-%4)",
    "volume_mute": "Sesi Kapat / Aç (Mute)",
    "media_play_pause": "Medya Oynat / Duraklat",
    "media_next": "Sonraki Parça",
    "media_prev": "Önceki Parça",
    "scroll_up": "Sayfayı Yukarı Kaydır",
    "scroll_down": "Sayfayı Aşağı Kaydır",
    "arrow_left": "Sol Ok (Left)",
    "arrow_right": "Sağ Ok (Right)",
    "enter_select": "Enter / Seç (Enter)",
    "show_desktop": "Masaüstünü Göster (Win+D)",
    "switch_window": "Pencere Değiştir (Alt+Tab)",
    "screenshot": "Ekran Alıntısı Aracı (Win+Shift+S)",
    "minimize_window": "Aktif Pencereyi Küçült",
    "maximize_window": "Aktif Pencereyi Büyüt",
    "virtual_desktop_next": "Sonraki Sanal Masaüstü",
    "virtual_desktop_prev": "Önceki Sanal Masaüstü",
    "open_browser": "Web Tarayıcısını Aç",
    "lock_screen": "Ekranı Kilitle (Win+L)",
    "none": "Eylem Yok (Arka Plan / Gürültü)",
}

# Win32 sabitleri
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
MOUSEEVENTF_WHEEL = 0x0800
SW_MINIMIZE = 6
SW_MAXIMIZE = 3

# Sanal tuş kodları (Virtual-Key codes)
VK_RETURN = 0x0D
VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12  # Alt
VK_TAB = 0x09
VK_LEFT = 0x25
VK_RIGHT = 0x27
VK_LWIN = 0x5B
VK_VOLUME_MUTE = 0xAD
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_UP = 0xAF
VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_PLAY_PAUSE = 0xB3

ULONG_PTR = ctypes.c_ulonglong if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_ulong


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("_input",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("_input", _INPUT_UNION),
    ]


class OSController:
    """Saf Python ile Windows Win32 `SendInput` API üzerinden bilgisayar kontrolü sağlar.

    Harici C DLL derlemesi gerektirmez; yönergenin Bölüm 3.2 (Tamamen Python)
    kuralına %100 uyumludur.
    """

    def __init__(self, auto_build: bool = False) -> None:
        _ = auto_build  # Geriye dönük imza uyumluluğu için korunur
        self._user32 = getattr(ctypes, "windll", None).user32 if hasattr(ctypes, "windll") else None
        self.backend_name: str = "Saf Python (Win32 ctypes SendInput)"
        self._dispatch: dict[str, Callable[[], bool]] = self._build_dispatch()

    @property
    def is_pure_python(self) -> bool:
        return True

    @property
    def is_native_c_loaded(self) -> bool:
        """Geriye dönük uyumluluk özelliği; saf Python Win32 backend hazır olduğunda True döner."""
        return self._user32 is not None

    def _send_input_items(self, items: list[INPUT]) -> bool:
        if self._user32 is None or not items:
            return False
        arr = (INPUT * len(items))(*items)
        sent = self._user32.SendInput(len(items), arr, ctypes.sizeof(INPUT))
        return sent == len(items)

    def _key_event(self, vk: int, flags: int = 0) -> bool:
        item = INPUT(type=INPUT_KEYBOARD)
        item.ki = KEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags, time=0, dwExtraInfo=0)
        return self._send_input_items([item])

    def _tap_vk(self, vk: int) -> bool:
        down = INPUT(type=INPUT_KEYBOARD)
        down.ki = KEYBDINPUT(wVk=vk, wScan=0, dwFlags=0, time=0, dwExtraInfo=0)
        up = INPUT(type=INPUT_KEYBOARD)
        up.ki = KEYBDINPUT(wVk=vk, wScan=0, dwFlags=KEYEVENTF_KEYUP, time=0, dwExtraInfo=0)
        return self._send_input_items([down, up])

    def _volume_step(self, vk: int, steps: int = 2) -> bool:
        ok = True
        for _ in range(steps):
            ok = self._tap_vk(vk) and ok
            time.sleep(0.01)
        return ok

    def _mouse_scroll(self, delta: int) -> bool:
        item = INPUT(type=INPUT_MOUSE)
        item.mi = MOUSEINPUT(
            dx=0,
            dy=0,
            mouseData=ctypes.c_uint32(delta).value,
            dwFlags=MOUSEEVENTF_WHEEL,
            time=0,
            dwExtraInfo=0,
        )
        return self._send_input_items([item])

    def _combo(self, modifiers: list[int], target_vk: int) -> bool:
        ok = True
        for mod in modifiers:
            ok = self._key_event(mod, 0) and ok
        time.sleep(0.02)
        ok = self._tap_vk(target_vk) and ok
        time.sleep(0.02)
        for mod in reversed(modifiers):
            ok = self._key_event(mod, KEYEVENTF_KEYUP) and ok
        return ok

    def _show_window_fg(self, cmd_show: int) -> bool:
        if self._user32 is None:
            return False
        hwnd = self._user32.GetForegroundWindow()
        if not hwnd:
            return False
        self._user32.ShowWindow(hwnd, cmd_show)
        return True

    def _lock_screen(self) -> bool:
        if self._user32 is None:
            return False
        return bool(self._user32.LockWorkStation())

    def _build_dispatch(self) -> dict[str, Callable[[], bool]]:
        return {
            "volume_up": lambda: self._volume_step(VK_VOLUME_UP, 2),
            "volume_down": lambda: self._volume_step(VK_VOLUME_DOWN, 2),
            "volume_mute": lambda: self._tap_vk(VK_VOLUME_MUTE),
            "media_play_pause": lambda: self._tap_vk(VK_MEDIA_PLAY_PAUSE),
            "media_next": lambda: self._tap_vk(VK_MEDIA_NEXT_TRACK),
            "media_prev": lambda: self._tap_vk(VK_MEDIA_PREV_TRACK),
            "scroll_up": lambda: self._mouse_scroll(360),
            "scroll_down": lambda: self._mouse_scroll(-360),
            "arrow_left": lambda: self._tap_vk(VK_LEFT),
            "arrow_right": lambda: self._tap_vk(VK_RIGHT),
            "enter_select": lambda: self._tap_vk(VK_RETURN),
            "show_desktop": lambda: self._combo([VK_LWIN], ord("D")),
            "switch_window": lambda: self._combo([VK_MENU], VK_TAB),
            "screenshot": lambda: self._combo([VK_LWIN, VK_SHIFT], ord("S")),
            "minimize_window": lambda: self._show_window_fg(SW_MINIMIZE),
            "maximize_window": lambda: self._show_window_fg(SW_MAXIMIZE),
            "virtual_desktop_next": lambda: self._combo([VK_LWIN, VK_CONTROL], VK_RIGHT),
            "virtual_desktop_prev": lambda: self._combo([VK_LWIN, VK_CONTROL], VK_LEFT),
            "open_browser": lambda: bool(webbrowser.open("https://www.google.com")),
            "lock_screen": self._lock_screen,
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
