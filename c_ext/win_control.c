/*
 * Fiyuu - Windows Native OS Control Library (win_control.c)
 * ---------------------------------------------------------
 * Python ana sistemi ile düşük gecikmeli ve sorunsuz Windows entegrasyonu
 * sağlamak için Win32 API (SendInput, ShowWindow, LockWorkStation, ShellExecuteA)
 * kullanan hafif C dinamik kütüphanesi (.dll).
 */

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>

#ifdef _MSC_VER
#pragma comment(lib, "user32.lib")
#pragma comment(lib, "shell32.lib")
#endif

#define FIYUU_API __declspec(dllexport)

static int send_key_event(WORD vk, DWORD flags) {
    INPUT input;
    ZeroMemory(&input, sizeof(INPUT));
    input.type = INPUT_KEYBOARD;
    input.ki.wVk = vk;
    input.ki.dwFlags = flags;
    return (SendInput(1, &input, sizeof(INPUT)) == 1) ? 1 : 0;
}

static int tap_key(WORD vk) {
    INPUT inputs[2];
    ZeroMemory(inputs, sizeof(inputs));

    inputs[0].type = INPUT_KEYBOARD;
    inputs[0].ki.wVk = vk;

    inputs[1].type = INPUT_KEYBOARD;
    inputs[1].ki.wVk = vk;
    inputs[1].ki.dwFlags = KEYEVENTF_KEYUP;

    return (SendInput(2, inputs, sizeof(INPUT)) == 2) ? 1 : 0;
}

/* Sağlık kontrolü: C DLL yüklendi mi? */
FIYUU_API int wc_ping(void) {
    return 200;
}

/* Ses seviyesini artır (her adım Windows'ta ~%2 artış sağlar) */
FIYUU_API int wc_volume_up(int steps) {
    int i, ok = 1;
    if (steps <= 0) steps = 2;
    if (steps > 25) steps = 25;
    for (i = 0; i < steps; ++i) {
        if (!tap_key(VK_VOLUME_UP)) ok = 0;
        Sleep(10);
    }
    return ok;
}

/* Ses seviyesini azalt */
FIYUU_API int wc_volume_down(int steps) {
    int i, ok = 1;
    if (steps <= 0) steps = 2;
    if (steps > 25) steps = 25;
    for (i = 0; i < steps; ++i) {
        if (!tap_key(VK_VOLUME_DOWN)) ok = 0;
        Sleep(10);
    }
    return ok;
}

/* Sesi tamamen kapat / aç (Mute toggle) */
FIYUU_API int wc_volume_mute(void) {
    return tap_key(VK_VOLUME_MUTE);
}

/* Medya oynat / duraklat */
FIYUU_API int wc_media_play_pause(void) {
    return tap_key(VK_MEDIA_PLAY_PAUSE);
}

/* Sonraki medya parçası */
FIYUU_API int wc_media_next(void) {
    return tap_key(VK_MEDIA_NEXT_TRACK);
}

/* Önceki medya parçası */
FIYUU_API int wc_media_prev(void) {
    return tap_key(VK_MEDIA_PREV_TRACK);
}

/* Masaüstünü göster / gizle (Win + D) */
FIYUU_API int wc_show_desktop(void) {
    int ok = 1;
    ok &= send_key_event(VK_LWIN, 0);
    Sleep(20);
    ok &= tap_key('D');
    Sleep(20);
    ok &= send_key_event(VK_LWIN, KEYEVENTF_KEYUP);
    return ok;
}

/* Önceki pencereye geçiş yap (Alt + Tab) */
FIYUU_API int wc_switch_window(void) {
    int ok = 1;
    ok &= send_key_event(VK_MENU, 0);
    Sleep(25);
    ok &= tap_key(VK_TAB);
    Sleep(25);
    ok &= send_key_event(VK_MENU, KEYEVENTF_KEYUP);
    return ok;
}

/* Windows Ekran Alıntısı Aracı'nı aç (Win + Shift + S) */
FIYUU_API int wc_screenshot(void) {
    int ok = 1;
    ok &= send_key_event(VK_LWIN, 0);
    ok &= send_key_event(VK_SHIFT, 0);
    Sleep(20);
    ok &= tap_key('S');
    Sleep(20);
    ok &= send_key_event(VK_SHIFT, KEYEVENTF_KEYUP);
    ok &= send_key_event(VK_LWIN, KEYEVENTF_KEYUP);
    return ok;
}

/* Fare tekerleği kaydırma (pozitif = yukarı, negatif = aşağı; örn. +/-360) */
FIYUU_API int wc_scroll(int delta) {
    INPUT input;
    ZeroMemory(&input, sizeof(INPUT));
    input.type = INPUT_MOUSE;
    input.mi.dwFlags = MOUSEEVENTF_WHEEL;
    input.mi.mouseData = (DWORD)delta;
    return (SendInput(1, &input, sizeof(INPUT)) == 1) ? 1 : 0;
}

/* Bilgisayar ekranını kilitle */
FIYUU_API int wc_lock_screen(void) {
    return LockWorkStation() ? 1 : 0;
}

/* Sonraki sanal masaüstüne geç (Win + Ctrl + Sağ Ok) */
FIYUU_API int wc_virtual_desktop_next(void) {
    int ok = 1;
    ok &= send_key_event(VK_LWIN, 0);
    ok &= send_key_event(VK_CONTROL, 0);
    Sleep(20);
    ok &= tap_key(VK_RIGHT);
    Sleep(20);
    ok &= send_key_event(VK_CONTROL, KEYEVENTF_KEYUP);
    ok &= send_key_event(VK_LWIN, KEYEVENTF_KEYUP);
    return ok;
}

/* Önceki sanal masaüstüne geç (Win + Ctrl + Sol Ok) */
FIYUU_API int wc_virtual_desktop_prev(void) {
    int ok = 1;
    ok &= send_key_event(VK_LWIN, 0);
    ok &= send_key_event(VK_CONTROL, 0);
    Sleep(20);
    ok &= tap_key(VK_LEFT);
    Sleep(20);
    ok &= send_key_event(VK_CONTROL, KEYEVENTF_KEYUP);
    ok &= send_key_event(VK_LWIN, KEYEVENTF_KEYUP);
    return ok;
}

/* Aktif pencereyi simge durumuna küçült */
FIYUU_API int wc_minimize_window(void) {
    HWND hwnd = GetForegroundWindow();
    if (!hwnd) return 0;
    ShowWindow(hwnd, SW_MINIMIZE);
    return 1;
}

/* Aktif pencereyi tam ekran / büyüt */
FIYUU_API int wc_maximize_window(void) {
    HWND hwnd = GetForegroundWindow();
    if (!hwnd) return 0;
    ShowWindow(hwnd, SW_MAXIMIZE);
    return 1;
}

/* Varsayılan tarayıcıyı aç */
FIYUU_API int wc_open_browser(void) {
    HINSTANCE res = ShellExecuteA(NULL, "open", "https://www.google.com", NULL, NULL, SW_SHOWNORMAL);
    return ((INT_PTR)res > 32) ? 1 : 0;
}

/* Genel amaçlı sanal tuş gönderimi */
FIYUU_API int wc_send_vk(unsigned short vk) {
    return tap_key((WORD)vk);
}
