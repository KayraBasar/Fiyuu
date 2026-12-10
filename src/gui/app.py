"""Fiyuu Masaüstü Uygulaması (Kayıt Stüdyosu + ML Eğitici + Canlı Kontrol Paneli)."""

from __future__ import annotations

import json
import queue
import threading
import time
from datetime import datetime
from pathlib import Path
from tkinter import messagebox
from typing import Any

import customtkinter as ctk
import librosa
import matplotlib
import numpy as np
import soundfile as sf
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from src.audio import (
    EXTERNAL_DATASET_DIR,
    TEST_CONFIG_PATH,
    LiveWhistleListener,
    compute_whistle_activity,
    detect_pulses,
    download_all_three_test_datasets,
    extract_pitch_contour,
    get_windows_mic_status,
    list_input_devices,
    play_audio,
    record_fixed_window,
    save_wav_sample,
    unmute_windows_mic,
)
from src.config_manager import CONFIG_PATH, DATASET_DIR, MODELS_DIR, PROJECT_ROOT, ConfigManager
from src.control import AVAILABLE_ACTIONS, OSController
from src.ml import (
    WhistlePredictor,
    set_active_model,
    train_and_compare_models,
)

matplotlib.use("TkAgg")
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class FiyuuApp(ctk.CTk):
    """Islıkla bilgisayar kontrolü için uçtan uca masaüstü stüdyosu."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Fiyuu — Islıkla Bilgisayar Kontrol ve ML Stüdyosu")
        self.geometry("1260x820")
        self.minsize(1100, 740)

        self.dataset_mode: str = "personal"  # "personal" veya "external_test"
        self.config_mgr = ConfigManager(
            config_path=CONFIG_PATH, dataset_dir=DATASET_DIR, models_dir=MODELS_DIR
        )
        self.os_ctrl = OSController(auto_build=True)
        self.predictor = WhistlePredictor(model_path=MODELS_DIR / "active_model.joblib")

        self.ui_queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self.devices = list_input_devices()
        self.selected_device_idx: int | None = None
        self.inspect_sample_cursor: int = 0

        # Durum değişkenleri
        self.selected_cmd_id: str = (
            self.config_mgr.commands[0]["id"] if self.config_mgr.commands else ""
        )
        self.studio_cmd_id: str = self.selected_cmd_id
        self.last_recorded_audio: np.ndarray | None = None
        self.last_saved_path: Path | None = None
        self.is_recording_busy = False
        self.serial_recording_active = False
        self.live_listener: LiveWhistleListener | None = None

        # Aksiyon ters-eşleme sözlüğü (etiket -> anahtar)
        self.action_label_to_key = {v: k for k, v in AVAILABLE_ACTIONS.items()}
        self.action_labels = list(AVAILABLE_ACTIONS.values())

        self._build_header()
        self._build_tabs()
        self._refresh_all_views()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(60, self._poll_ui_queue)

    # ------------------------------------------------------------------
    # Üst Bilgi Çubuğu
    # ------------------------------------------------------------------
    def _build_header(self) -> None:
        header = ctk.CTkFrame(self, height=64, corner_radius=10)
        header.pack(fill="x", padx=14, pady=(12, 6))

        title_lbl = ctk.CTkLabel(
            header,
            text="🎵 Fiyuu — Islıkla Bilgisayar Kontrol",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        title_lbl.pack(side="left", padx=(14, 10), pady=12)

        self.seg_profile = ctk.CTkSegmentedButton(
            header,
            values=[
                "🎙️ Kendi Veri Setim",
                "🌐 Web Test Veri Seti (MLEnd+FSD50K+ESC50)",
            ],
            command=self._on_profile_switched,
        )
        self.seg_profile.set("🎙️ Kendi Veri Setim")
        self.seg_profile.pack(side="left", padx=8, pady=12)

        self.lbl_model_badge = ctk.CTkLabel(
            header,
            text="Model: Yok",
            fg_color="#2b3a4a",
            corner_radius=8,
            padx=12,
            pady=6,
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self.lbl_model_badge.pack(side="right", padx=10, pady=12)

        self.lbl_cmd_count_badge = ctk.CTkLabel(
            header,
            text="Komut: 0",
            fg_color="#1f4e3d",
            corner_radius=8,
            padx=12,
            pady=6,
            font=ctk.CTkFont(size=12, weight="bold"),
        )
        self.lbl_cmd_count_badge.pack(side="right", padx=6, pady=12)

        c_color = "#1f4e3d" if self.os_ctrl.is_pure_python else "#664d1a"
        c_lbl = ctk.CTkLabel(
            header,
            text=f"Kontrol: {self.os_ctrl.backend_name}",
            fg_color=c_color,
            corner_radius=8,
            padx=12,
            pady=6,
            font=ctk.CTkFont(size=12),
        )
        c_lbl.pack(side="right", padx=6, pady=12)

    # ------------------------------------------------------------------
    # Sekmeler
    # ------------------------------------------------------------------
    def _build_tabs(self) -> None:
        self.tabs = ctk.CTkTabview(self, corner_radius=10)
        self.tabs.pack(fill="both", expand=True, padx=14, pady=(0, 12))

        self.tab_cmds = self.tabs.add("1. Komutlar & Islık Kurgusu")
        self.tab_studio = self.tabs.add("2. Kayıt Stüdyosu (Dataset)")
        self.tab_train = self.tabs.add("3. TID & SCM-DL Eğitimi")
        self.tab_live = self.tabs.add("4. Canlı Bilgisayar Kontrolü")

        self._init_tab_commands()
        self._init_tab_studio()
        self._init_tab_train()
        self._init_tab_live()

    # ------------------------------------------------------------------
    # SEKME 1: Komutlar & Islık Kurgusu
    # ------------------------------------------------------------------
    def _init_tab_commands(self) -> None:
        self.tab_cmds.grid_columnconfigure(0, weight=3)
        self.tab_cmds.grid_columnconfigure(1, weight=4)
        self.tab_cmds.grid_rowconfigure(0, weight=1)

        left = ctk.CTkFrame(self.tab_cmds)
        left.grid(row=0, column=0, sticky="nsew", padx=(8, 6), pady=8)

        ctk.CTkLabel(
            left,
            text="Tanımlı Komutlar ve Sınıflar (En Az 10 Islık Komutu)",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(anchor="w", padx=12, pady=(10, 4))

        self.cmd_list_frame = ctk.CTkScrollableFrame(left)
        self.cmd_list_frame.pack(fill="both", expand=True, padx=10, pady=(4, 10))

        btn_add = ctk.CTkButton(
            left,
            text="+ Yeni Islık Komutu Ekle",
            fg_color="#2a7b53",
            hover_color="#216342",
            command=self._on_add_command,
        )
        btn_add.pack(fill="x", padx=10, pady=(0, 10))

        right = ctk.CTkFrame(self.tab_cmds)
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 8), pady=8)

        ctk.CTkLabel(
            right,
            text="Seçili Komutu Düzenle / Islık Deseni Notu Belirle",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(anchor="w", padx=18, pady=(14, 6))

        info_text = (
            "İpucu: Veri setiniz henüz hazır olmadığı için önce 'Kayıt Stüdyosu' sekmesindeki "
            "'Serbest Deneme' butonuyla farklı ıslıkları (yükselen, alçalan, 2 kesik, 3 kesik, tepe vb.) "
            "test edebilir, karar verdiğiniz ıslık tarifini ve Windows aksiyonunu buradan dilediğiniz an değiştirebilirsiniz."
        )
        ctk.CTkLabel(
            right,
            text=info_text,
            wraplength=560,
            justify="left",
            text_color="#a9b7c6",
        ).pack(anchor="w", padx=18, pady=(0, 14))

        self.lbl_edit_id = ctk.CTkLabel(
            right, text="Sınıf Kodu (Klasör): -", font=ctk.CTkFont(size=12, weight="bold")
        )
        self.lbl_edit_id.pack(anchor="w", padx=18, pady=(4, 6))

        ctk.CTkLabel(right, text="Komut Adı:").pack(anchor="w", padx=18)
        self.ent_cmd_name = ctk.CTkEntry(right, height=36)
        self.ent_cmd_name.pack(fill="x", padx=18, pady=(4, 12))

        ctk.CTkLabel(
            right, text="Planlanan Islık Deseni / Hatırlatıcı Not:"
        ).pack(anchor="w", padx=18)
        self.ent_cmd_hint = ctk.CTkEntry(right, height=36)
        self.ent_cmd_hint.pack(fill="x", padx=18, pady=(4, 12))

        ctk.CTkLabel(right, text="Tetiklenecek Windows Aksiyonu (Saf Python Win32):").pack(
            anchor="w", padx=18
        )
        self.opt_cmd_action = ctk.CTkOptionMenu(
            right, values=self.action_labels, height=36
        )
        self.opt_cmd_action.pack(fill="x", padx=18, pady=(4, 18))

        btn_row = ctk.CTkFrame(right, fg_color="transparent")
        btn_row.pack(fill="x", padx=18, pady=6)

        ctk.CTkButton(
            btn_row,
            text="💾 Değişiklikleri Kaydet",
            height=38,
            command=self._on_save_command,
        ).pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            btn_row,
            text="⚡ Aksiyonu Şimdi Test Et (Python)",
            height=38,
            fg_color="#3b5998",
            command=self._on_test_selected_action,
        ).pack(side="left", padx=8)

        ctk.CTkButton(
            btn_row,
            text="🗑️ Sil",
            width=80,
            height=38,
            fg_color="#8b2e2e",
            hover_color="#6e2222",
            command=self._on_delete_command,
        ).pack(side="right")

        self.lbl_cmd_feedback = ctk.CTkLabel(
            right, text="", text_color="#66d9a0", font=ctk.CTkFont(size=13)
        )
        self.lbl_cmd_feedback.pack(anchor="w", padx=18, pady=12)

    # ------------------------------------------------------------------
    # SEKME 2: Kayıt Stüdyosu (Dataset)
    # ------------------------------------------------------------------
    def _init_tab_studio(self) -> None:
        self.tab_studio.grid_columnconfigure(0, weight=2)
        self.tab_studio.grid_columnconfigure(1, weight=5)
        self.tab_studio.grid_rowconfigure(1, weight=1)

        # Üst mikrofon çubuğu
        top_bar = ctk.CTkFrame(self.tab_studio)
        top_bar.grid(row=0, column=0, columnspan=2, sticky="ew", padx=8, pady=(6, 4))

        ctk.CTkLabel(top_bar, text="Mikrofon Girişi:").pack(
            side="left", padx=(12, 6), pady=8
        )
        dev_names = self._get_device_labels()
        self.opt_mic = ctk.CTkOptionMenu(
            top_bar,
            values=dev_names,
            width=360,
            command=self._on_mic_changed,
        )
        self.opt_mic.set(dev_names[0])
        self._on_mic_changed(dev_names[0])
        self.opt_mic.pack(side="left", padx=6, pady=8)

        ctk.CTkButton(
            top_bar,
            text="🔄 Yenile",
            width=85,
            command=self._refresh_mic_list,
        ).pack(side="left", padx=4, pady=8)

        self.btn_unmute_mic = ctk.CTkButton(
            top_bar,
            text="🔊 Mikrofon Sessizini Aç",
            width=165,
            fg_color="#c0392b",
            hover_color="#962d22",
            command=self._on_unmute_mic_clicked,
        )
        self.lbl_mic_state = ctk.CTkLabel(
            top_bar,
            text="Mikrofon kontrol ediliyor...",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#94a3b8",
        )
        self.lbl_mic_state.pack(side="left", padx=8, pady=8)

        self.lbl_total_wavs = ctk.CTkLabel(
            top_bar,
            text="Toplam Veri Seti: 0 WAV",
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self.lbl_total_wavs.pack(side="right", padx=16, pady=8)
        self._check_windows_mic_async()

        # Sol sınıf seçim listesi
        left = ctk.CTkFrame(self.tab_studio)
        left.grid(row=1, column=0, sticky="nsew", padx=(8, 5), pady=6)

        ctk.CTkLabel(
            left,
            text="Kayıt Alınacak Sınıfı Seçin",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(anchor="w", padx=12, pady=(10, 4))

        self.studio_class_frame = ctk.CTkScrollableFrame(left)
        self.studio_class_frame.pack(fill="both", expand=True, padx=8, pady=(2, 8))

        # Sağ kayıt kontrol ve canlı sinyal analizi
        right = ctk.CTkFrame(self.tab_studio)
        right.grid(row=1, column=1, sticky="nsew", padx=(5, 8), pady=6)
        right.grid_rowconfigure(2, weight=1)
        right.grid_columnconfigure(0, weight=1)

        banner = ctk.CTkFrame(right, fg_color="#1d2b3a", corner_radius=8)
        banner.grid(row=0, column=0, sticky="ew", padx=12, pady=(10, 6))

        self.lbl_studio_target = ctk.CTkLabel(
            banner,
            text="Seçili Sınıf: -",
            font=ctk.CTkFont(size=17, weight="bold"),
        )
        self.lbl_studio_target.pack(anchor="w", padx=14, pady=(8, 2))

        self.lbl_studio_hint = ctk.CTkLabel(
            banner,
            text="Islık Deseni: -",
            font=ctk.CTkFont(size=14),
            text_color="#7ec8ff",
        )
        self.lbl_studio_hint.pack(anchor="w", padx=14, pady=(0, 6))

        self.lbl_studio_status = ctk.CTkLabel(
            banner,
            text="Hazır — Kayıt almak veya ıslık denemek için aşağıdaki butonları kullanın.",
            font=ctk.CTkFont(size=14, weight="bold"),
            text_color="#ffd166",
        )
        self.lbl_studio_status.pack(anchor="w", padx=14, pady=(0, 10))

        # Kayıt buton satırı
        ctrl_row = ctk.CTkFrame(right, fg_color="transparent")
        ctrl_row.grid(row=1, column=0, sticky="ew", padx=12, pady=4)

        self.btn_rec_once = ctk.CTkButton(
            ctrl_row,
            text="🔴 Tek Kayıt Al (2.0 sn)",
            height=40,
            fg_color="#c0392b",
            hover_color="#962d22",
            font=ctk.CTkFont(size=13, weight="bold"),
            command=lambda: self._start_studio_record(save_to_dataset=True),
        )
        self.btn_rec_once.pack(side="left", padx=(0, 6))

        self.btn_rec_serial = ctk.CTkButton(
            ctrl_row,
            text="🔁 Seri Kayıt Başlat",
            height=40,
            fg_color="#8e44ad",
            hover_color="#71368a",
            command=self._toggle_serial_recording,
        )
        self.btn_rec_serial.pack(side="left", padx=6)

        self.btn_rec_dry = ctk.CTkButton(
            ctrl_row,
            text="🧪 Serbest Deneme",
            height=40,
            fg_color="#2980b9",
            command=lambda: self._start_studio_record(save_to_dataset=False),
        )
        self.btn_rec_dry.pack(side="left", padx=4)

        self.btn_inspect_sample = ctk.CTkButton(
            ctrl_row,
            text="📂 Örnek İncele & Dinle",
            height=40,
            fg_color="#16a085",
            hover_color="#117a65",
            command=self._inspect_next_class_sample,
        )
        self.btn_inspect_sample.pack(side="left", padx=4)

        self.btn_play_last = ctk.CTkButton(
            ctrl_row,
            text="▶️ Tekrar Çal",
            width=95,
            height=40,
            state="disabled",
            command=self._play_last_recording,
        )
        self.btn_play_last.pack(side="left", padx=4)

        self.btn_del_last = ctk.CTkButton(
            ctrl_row,
            text="🗑️ Son Kaydı Sil",
            width=125,
            height=40,
            fg_color="#6e2c2c",
            state="disabled",
            command=self._delete_last_saved_wav,
        )
        self.btn_del_last.pack(side="right")

        # Matplotlib Dalga Formu + Spektrogram & f0 Perde Eğrisi
        plot_container = ctk.CTkFrame(right)
        plot_container.grid(row=2, column=0, sticky="nsew", padx=12, pady=(4, 10))

        self.studio_fig = Figure(figsize=(7.2, 4.2), dpi=100, facecolor="#1a1a1a")
        self.ax_wave = self.studio_fig.add_subplot(211)
        self.ax_spec = self.studio_fig.add_subplot(212)
        self._style_studio_axes()
        self.studio_fig.tight_layout(pad=1.8)

        self.studio_canvas = FigureCanvasTkAgg(self.studio_fig, master=plot_container)
        self.studio_canvas.get_tk_widget().pack(fill="both", expand=True, padx=4, pady=4)

    def _style_studio_axes(self) -> None:
        for ax in (self.ax_wave, self.ax_spec):
            ax.set_facecolor("#12161f")
            ax.tick_params(colors="#cbd5e1", labelsize=8)
            for spine in ax.spines.values():
                spine.set_color("#334155")
        self.ax_wave.set_title(
            "Dalga Formu ve Algılanan Islık Darbeleri (Pulses)",
            color="#e2e8f0",
            fontsize=10,
        )
        self.ax_spec.set_title(
            "Spektrogram (500–4200 Hz) ve Çıkarılan Perde Eğrisi (f0 Hz - Sarı Çizgi)",
            color="#e2e8f0",
            fontsize=10,
        )

    # ------------------------------------------------------------------
    # SEKME 3: Model Eğitimi ve Karşılaştırma
    # ------------------------------------------------------------------
    def _init_tab_train(self) -> None:
        self.tab_train.grid_columnconfigure(0, weight=4)
        self.tab_train.grid_columnconfigure(1, weight=4)
        self.tab_train.grid_rowconfigure(1, weight=1)

        top = ctk.CTkFrame(self.tab_train)
        top.grid(row=0, column=0, columnspan=2, sticky="ew", padx=8, pady=(8, 4))

        ctk.CTkLabel(top, text="Seçilecek Öznitelik (k):").pack(side="left", padx=(12, 4), pady=10)
        self.opt_k_features = ctk.CTkOptionMenu(
            top, values=["6", "9", "12", "15", "18", "24"], width=75
        )
        self.opt_k_features.set("12")
        self.opt_k_features.pack(side="left", padx=(0, 10), pady=10)

        ctk.CTkLabel(top, text="SCM_DL Epoch:").pack(side="left", padx=(4, 4), pady=10)
        self.opt_scm_epochs = ctk.CTkOptionMenu(
            top, values=["50", "100", "120", "150", "200"], width=80
        )
        self.opt_scm_epochs.set("120")
        self.opt_scm_epochs.pack(side="left", padx=(0, 12), pady=10)

        self.sw_augment = ctk.CTkSwitch(
            top,
            text="Train Çoğaltma (x5)",
        )
        self.sw_augment.select()
        self.sw_augment.pack(side="left", padx=6, pady=10)

        self.sw_pitch_invariant = ctk.CTkSwitch(
            top,
            text="🎯 Desen Odaklı (Frekans-Bağımsız)",
        )
        self.sw_pitch_invariant.select()
        self.sw_pitch_invariant.pack(side="left", padx=8, pady=10)

        self.btn_train = ctk.CTkButton(
            top,
            text="🚀 TID (9 Seçici × SCM-DL) Eğit",
            height=40,
            fg_color="#2a7b53",
            hover_color="#1f5e3e",
            font=ctk.CTkFont(size=14, weight="bold"),
            command=self._on_start_training,
        )
        self.btn_train.pack(side="right", padx=14, pady=10)

        self.lbl_train_status = ctk.CTkLabel(
            top,
            text="Hazır.",
            text_color="#ffd166",
            font=ctk.CTkFont(size=13),
        )
        self.lbl_train_status.pack(side="right", padx=12)

        # Sol: Model karşılaştırma tablosu ve aktif model seçici
        left = ctk.CTkFrame(self.tab_train)
        left.grid(row=1, column=0, sticky="nsew", padx=(8, 5), pady=6)

        ctk.CTkLabel(
            left,
            text="TID Sonuçları: 9 Öznitelik Seçici × 5 Sınıflandırıcı (RFC, ETC, SVC, DTC, SCM_DL)",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).pack(anchor="w", padx=14, pady=(12, 6))

        self.txt_train_results = ctk.CTkTextbox(
            left, font=ctk.CTkFont(family="Consolas", size=12)
        )
        self.txt_train_results.pack(fill="both", expand=True, padx=12, pady=(0, 10))

        sel_row = ctk.CTkFrame(left, fg_color="transparent")
        sel_row.pack(fill="x", padx=12, pady=(0, 12))

        ctk.CTkLabel(sel_row, text="Aktif Kombinasyon:").pack(side="left", padx=(0, 6))
        self.opt_model_choice = ctk.CTkOptionMenu(
            sel_row,
            values=["SCM_DL | RFE_RFC"],
            width=235,
        )
        self.opt_model_choice.pack(side="left", padx=4)

        ctk.CTkButton(
            sel_row,
            text="Canlı Kontrol İçin Aktif Et",
            command=self._on_activate_chosen_model,
        ).pack(side="left", padx=8)

        # Sağ: Confusion Matrix görseli
        right = ctk.CTkFrame(self.tab_train)
        right.grid(row=1, column=1, sticky="nsew", padx=(5, 8), pady=6)

        ctk.CTkLabel(
            right,
            text="Test Verisi Hata Matrisi (Confusion Matrix)",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(anchor="w", padx=14, pady=(12, 4))

        self.cm_fig = Figure(figsize=(5.5, 4.5), dpi=100, facecolor="#1a1a1a")
        self.ax_cm = self.cm_fig.add_subplot(111)
        self.ax_cm.set_facecolor("#12161f")
        self.cm_canvas = FigureCanvasTkAgg(self.cm_fig, master=right)
        self.cm_canvas.get_tk_widget().pack(fill="both", expand=True, padx=10, pady=10)

    # ------------------------------------------------------------------
    # SEKME 4: Canlı Bilgisayar Kontrolü
    # ------------------------------------------------------------------
    def _init_tab_live(self) -> None:
        self.tab_live.grid_columnconfigure(0, weight=4)
        self.tab_live.grid_columnconfigure(1, weight=5)
        self.tab_live.grid_rowconfigure(1, weight=1)

        top = ctk.CTkFrame(self.tab_live)
        top.grid(row=0, column=0, columnspan=2, sticky="ew", padx=8, pady=(8, 6))

        self.btn_live_toggle = ctk.CTkButton(
            top,
            text="🎙️ Canlı Dinlemeyi Başlat",
            height=44,
            width=220,
            fg_color="#2a7b53",
            hover_color="#1f5e3e",
            font=ctk.CTkFont(size=15, weight="bold"),
            command=self._toggle_live_control,
        )
        self.btn_live_toggle.pack(side="left", padx=14, pady=10)

        self.sw_execute_os = ctk.CTkSwitch(
            top,
            text="Bilgisayar Aksiyonlarını Çalıştır (Kapalıyken Sadece Tahmin Gösterir)",
        )
        self.sw_execute_os.select()
        self.sw_execute_os.pack(side="left", padx=14, pady=10)

        # Sol: Hassasiyet ayarları ve anlık tahmin kartı
        left = ctk.CTkFrame(self.tab_live)
        left.grid(row=1, column=0, sticky="nsew", padx=(8, 5), pady=6)

        ctk.CTkLabel(
            left,
            text="Anlık Mikrofon ve Islık Dedektörü",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(anchor="w", padx=16, pady=(14, 6))

        self.pb_mic_level = ctk.CTkProgressBar(left, height=16)
        self.pb_mic_level.set(0.0)
        self.pb_mic_level.pack(fill="x", padx=16, pady=(4, 6))

        self.lbl_wad_state = ctk.CTkLabel(
            left, text="Durum: Dinleme kapalı", text_color="#94a3b8"
        )
        self.lbl_wad_state.pack(anchor="w", padx=16, pady=(0, 14))

        # Güven eşiği
        self.lbl_conf_val = ctk.CTkLabel(left, text="Güven Eşiği (Confidence): %65")
        self.lbl_conf_val.pack(anchor="w", padx=16)
        self.sld_conf = ctk.CTkSlider(
            left,
            from_=0.35,
            to=0.95,
            number_of_steps=60,
            command=self._on_conf_slider,
        )
        init_conf = float(self.config_mgr.settings.get("confidence_threshold", 0.65))
        self.sld_conf.set(init_conf)
        self.lbl_conf_val.configure(text=f"Güven Eşiği (Confidence): %{int(init_conf * 100)}")
        self.sld_conf.pack(fill="x", padx=16, pady=(4, 14))

        # RMS eşiği
        self.lbl_rms_val = ctk.CTkLabel(left, text="Mikrofon Tetikleme Eşiği (RMS): 0.015")
        self.lbl_rms_val.pack(anchor="w", padx=16)
        self.sld_rms = ctk.CTkSlider(
            left,
            from_=0.005,
            to=0.060,
            number_of_steps=55,
            command=self._on_rms_slider,
        )
        self.sld_rms.set(0.015)
        self.sld_rms.pack(fill="x", padx=16, pady=(4, 18))

        # Son tahmin kartı
        card = ctk.CTkFrame(left, fg_color="#1d2b3a", corner_radius=10)
        card.pack(fill="both", expand=True, padx=16, pady=(4, 16))

        ctk.CTkLabel(
            card, text="Son Algılanan Islık Komutu", text_color="#94a3b8"
        ).pack(anchor="w", padx=14, pady=(12, 2))

        self.lbl_live_pred = ctk.CTkLabel(
            card,
            text="Henüz ıslık algılanmadı",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color="#7ec8ff",
        )
        self.lbl_live_pred.pack(anchor="w", padx=14, pady=(4, 4))

        self.lbl_live_action = ctk.CTkLabel(
            card,
            text="Aksiyon: -",
            font=ctk.CTkFont(size=14),
            text_color="#66d9a0",
        )
        self.lbl_live_action.pack(anchor="w", padx=14, pady=(0, 8))

        self.txt_live_topk = ctk.CTkTextbox(
            card, height=130, font=ctk.CTkFont(family="Consolas", size=12)
        )
        self.txt_live_topk.pack(fill="both", expand=True, padx=14, pady=(2, 12))

        # Sağ: Canlı Olay Günlüğü
        right = ctk.CTkFrame(self.tab_live)
        right.grid(row=1, column=1, sticky="nsew", padx=(5, 8), pady=6)

        ctk.CTkLabel(
            right,
            text="Canlı Komut ve İşletim Sistemi Günlüğü",
            font=ctk.CTkFont(size=15, weight="bold"),
        ).pack(anchor="w", padx=14, pady=(14, 6))

        self.txt_live_log = ctk.CTkTextbox(
            right, font=ctk.CTkFont(family="Consolas", size=12)
        )
        self.txt_live_log.pack(fill="both", expand=True, padx=14, pady=(0, 14))

    # ------------------------------------------------------------------
    # Görünüm Yenileme Yardımcıları
    # ------------------------------------------------------------------
    def _on_profile_switched(self, value: str) -> None:
        if self.live_listener and self.live_listener.is_running:
            self._toggle_live_control()

        if value.startswith("🌐"):
            self.dataset_mode = "external_test"
            test_models_dir = PROJECT_ROOT / "models_test"
            self.config_mgr = ConfigManager(
                config_path=TEST_CONFIG_PATH,
                dataset_dir=EXTERNAL_DATASET_DIR,
                models_dir=test_models_dir,
            )
            self.predictor = WhistlePredictor(
                model_path=test_models_dir / "active_model.joblib"
            )
        else:
            self.dataset_mode = "personal"
            self.config_mgr = ConfigManager(
                config_path=CONFIG_PATH,
                dataset_dir=DATASET_DIR,
                models_dir=MODELS_DIR,
            )
            self.predictor = WhistlePredictor(
                model_path=MODELS_DIR / "active_model.joblib"
            )

        if self.config_mgr.commands:
            self.selected_cmd_id = self.config_mgr.commands[0]["id"]
            self.studio_cmd_id = self.selected_cmd_id
        self.inspect_sample_cursor = 0
        self.last_saved_path = None
        self.btn_del_last.configure(state="disabled")
        self._refresh_all_views()

    def _inspect_next_class_sample(self) -> None:
        folder = self.config_mgr.dataset_dir / self.studio_cmd_id
        wavs = sorted(folder.glob("*.wav")) if folder.exists() else []
        if not wavs:
            if self.dataset_mode == "external_test":
                if messagebox.askyesno(
                    "Web Test Veri Seti Boş",
                    "Hazır test veri seti henüz indirilmemiş görünüyor. Şimdi internetten "
                    "(MLEnd + FSD50K + ESC-50 + Nonspeech7k) otomatik indirilsin mi?",
                ):
                    self._download_external_datasets_async()
                return
            messagebox.showinfo(
                "Kayıt Yok",
                f"'{self.studio_cmd_id}' sınıfında henüz incelenecek bir .wav dosyası yok.",
            )
            return

        wav_path = wavs[self.inspect_sample_cursor % len(wavs)]
        self.inspect_sample_cursor = (self.inspect_sample_cursor + 1) % len(wavs)

        y, file_sr = sf.read(str(wav_path), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        sr = int(self.config_mgr.settings.get("sample_rate", 22050))
        if file_sr != sr:
            y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)

        self.last_recorded_audio = y
        self.btn_play_last.configure(state="normal")
        play_audio(y, sr=sr)

        wad = compute_whistle_activity(y, sr=sr)
        num_pulses, _, _, _ = detect_pulses(y, sr=sr)
        self.lbl_studio_status.configure(
            text=(
                f"📂 İncelenen Örnek [{self.inspect_sample_cursor}/{len(wavs)}]: {wav_path.name} | "
                f"Darbe: {num_pulses} | Baskın Frekans: {wad['dominant_freq_hz']:.0f} Hz"
            ),
            text_color="#2ecc71",
        )
        self._draw_studio_plots(y, sr=sr)

    def _download_external_datasets_async(self) -> None:
        self.btn_inspect_sample.configure(state="disabled")

        def worker() -> None:
            try:
                res = download_all_three_test_datasets(
                    out_dir=EXTERNAL_DATASET_DIR,
                    notify=lambda m: self.ui_queue.put(("studio_status", (m, "#ffd166"))),
                )
                self.ui_queue.put(("ext_dl_done", res))
            except Exception as exc:
                self.ui_queue.put(("studio_error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _refresh_all_views(self) -> None:
        active_cnt = len(self.config_mgr.active_whistle_commands())
        ok_mark = "✓" if active_cnt >= 10 else "⚠️ <10"
        self.lbl_cmd_count_badge.configure(
            text=f"Islık Komutu: {active_cnt} ({ok_mark})",
            fg_color="#1f4e3d" if active_cnt >= 10 else "#7a3e1d",
        )

        self.predictor.reload()
        if self.predictor.is_ready:
            self.lbl_model_badge.configure(
                text=f"Aktif Model: {self.predictor.model_name}",
                fg_color="#1f4e3d",
            )
        else:
            self.lbl_model_badge.configure(
                text="Model: Henüz Eğitilmedi",
                fg_color="#5c3a21",
            )

        self._populate_cmd_list()
        self._populate_studio_classes()
        self._load_selected_cmd_into_editor()
        self._update_studio_banner()
        self._load_existing_training_report()

    def _populate_cmd_list(self) -> None:
        for child in self.cmd_list_frame.winfo_children():
            child.destroy()

        for idx, item in enumerate(self.config_mgr.dataset_summary(), start=1):
            is_sel = item["id"] == self.selected_cmd_id
            bg = "#2b4c7e" if is_sel else "#22272e"
            prefix = "[Arka Plan]" if item.get("is_background") else f"{idx}."
            text = (
                f"{prefix} {item['name']}  ({item['sample_count']} kayıt)\n"
                f"   ↳ {item['whistle_hint']}"
            )
            btn = ctk.CTkButton(
                self.cmd_list_frame,
                text=text,
                anchor="w",
                height=52,
                fg_color=bg,
                hover_color="#365880",
                command=lambda cid=item["id"]: self._select_cmd_for_edit(cid),
            )
            btn.pack(fill="x", padx=4, pady=3)

    def _populate_studio_classes(self) -> None:
        for child in self.studio_class_frame.winfo_children():
            child.destroy()

        target = int(self.config_mgr.settings.get("target_samples_per_class", 30))
        total_wavs = 0
        for item in self.config_mgr.dataset_summary():
            cnt = item["sample_count"]
            total_wavs += cnt
            is_sel = item["id"] == self.studio_cmd_id
            bg = "#2b4c7e" if is_sel else "#22272e"

            row = ctk.CTkFrame(self.studio_class_frame, fg_color=bg, corner_radius=6)
            row.pack(fill="x", padx=3, pady=3)

            btn = ctk.CTkButton(
                row,
                text=f"{item['name']}  [{cnt}/{target}]",
                anchor="w",
                fg_color="transparent",
                hover_color="#365880",
                height=30,
                command=lambda cid=item["id"]: self._select_studio_class(cid),
            )
            btn.pack(fill="x", padx=4, pady=(2, 0))

            pb = ctk.CTkProgressBar(row, height=6)
            pb.set(min(1.0, cnt / float(max(1, target))))
            pb.pack(fill="x", padx=8, pady=(2, 6))

        self.lbl_total_wavs.configure(text=f"Toplam Veri Seti: {total_wavs} WAV")

    # ------------------------------------------------------------------
    # Sekme 1 Etkileşimleri
    # ------------------------------------------------------------------
    def _select_cmd_for_edit(self, cmd_id: str) -> None:
        self.selected_cmd_id = cmd_id
        self._populate_cmd_list()
        self._load_selected_cmd_into_editor()

    def _load_selected_cmd_into_editor(self) -> None:
        cmd = self.config_mgr.get_command(self.selected_cmd_id)
        if cmd is None:
            return
        self.lbl_edit_id.configure(text=f"Sınıf Kodu (dataset/{cmd['id']}/)")
        self.ent_cmd_name.delete(0, "end")
        self.ent_cmd_name.insert(0, cmd["name"])
        self.ent_cmd_hint.delete(0, "end")
        self.ent_cmd_hint.insert(0, cmd["whistle_hint"])

        act_label = AVAILABLE_ACTIONS.get(cmd["action"], AVAILABLE_ACTIONS["none"])
        self.opt_cmd_action.set(act_label)

    def _on_save_command(self) -> None:
        action_key = self.action_label_to_key.get(self.opt_cmd_action.get(), "none")
        ok = self.config_mgr.update_command(
            self.selected_cmd_id,
            name=self.ent_cmd_name.get(),
            whistle_hint=self.ent_cmd_hint.get(),
            action=action_key,
        )
        if ok:
            self.lbl_cmd_feedback.configure(text="✓ Komut ayarları kaydedildi.")
            self._refresh_all_views()

    def _on_add_command(self) -> None:
        idx = len(self.config_mgr.active_whistle_commands()) + 1
        new_cmd = self.config_mgr.add_command(
            name=f"Yeni Komut {idx}",
            whistle_hint="Islık desenini buraya yazın",
            action="scroll_up",
            is_background=False,
        )
        self.selected_cmd_id = new_cmd["id"]
        self.lbl_cmd_feedback.configure(
            text=f"✓ '{new_cmd['name']}' eklendi. Sağ panelden düzenleyebilirsiniz."
        )
        self._refresh_all_views()

    def _on_delete_command(self) -> None:
        cmd = self.config_mgr.get_command(self.selected_cmd_id)
        if cmd is None:
            return
        if cmd.get("is_background"):
            messagebox.showwarning(
                "Silinemez",
                "Arka Plan / Gürültü sınıfı yanlış tetiklemeleri önlemek için zorunludur.",
            )
            return
        if not messagebox.askyesno(
            "Komutu Sil",
            f"'{cmd['name']}' komutunu listeden kaldırmak istediğinize emin misiniz?\n"
            "(Mevcut WAV dosyaları diskten silinmez.)",
        ):
            return
        self.config_mgr.remove_command(self.selected_cmd_id)
        if self.config_mgr.commands:
            self.selected_cmd_id = self.config_mgr.commands[0]["id"]
            self.studio_cmd_id = self.selected_cmd_id
        self._refresh_all_views()

    def _on_test_selected_action(self) -> None:
        action_key = self.action_label_to_key.get(self.opt_cmd_action.get(), "none")
        if action_key == "lock_screen":
            if not messagebox.askyesno(
                "Ekran Kilitleme Onayı",
                "Bu aksiyon Windows oturumunuzu gerçekten kilitleyecek. Devam edilsin mi?",
            ):
                return
        ok, msg = self.os_ctrl.execute(action_key)
        self.lbl_cmd_feedback.configure(
            text=msg, text_color="#66d9a0" if ok else "#ff7675"
        )

    # ------------------------------------------------------------------
    # Sekme 2: Kayıt Stüdyosu Etkileşimleri
    # ------------------------------------------------------------------
    def _get_device_labels(self) -> list[str]:
        if not self.devices:
            return ["Varsayılan Mikrofon"]
        labels = []
        for d in self.devices:
            star = " ★(Varsayılan)" if d["is_default"] else ""
            api = f" [{d['hostapi']}]" if d.get("hostapi") else ""
            labels.append(f"[{d['index']}] {d['name']}{api}{star}")
        return labels

    def _refresh_mic_list(self) -> None:
        self.devices = list_input_devices()
        labels = self._get_device_labels()
        self.opt_mic.configure(values=labels)
        self.opt_mic.set(labels[0])
        self._on_mic_changed(labels[0])
        self._check_windows_mic_async()

    def _check_windows_mic_async(self) -> None:
        def worker() -> None:
            st = get_windows_mic_status()
            self.ui_queue.put(("mic_status", st))

        threading.Thread(target=worker, daemon=True).start()

    def _on_unmute_mic_clicked(self) -> None:
        def worker() -> None:
            st = unmute_windows_mic()
            self.ui_queue.put(("mic_status", st))

        threading.Thread(target=worker, daemon=True).start()

    def _on_mic_changed(self, selected_label: str) -> None:
        if selected_label.startswith("[") and "]" in selected_label:
            try:
                self.selected_device_idx = int(
                    selected_label.split("]", 1)[0].lstrip("[")
                )
                return
            except ValueError:
                pass
        self.selected_device_idx = None

    def _select_studio_class(self, cmd_id: str) -> None:
        self.studio_cmd_id = cmd_id
        self.inspect_sample_cursor = 0
        self._populate_studio_classes()
        self._update_studio_banner()

    def _update_studio_banner(self) -> None:
        cmd = self.config_mgr.get_command(self.studio_cmd_id)
        if cmd is None:
            return
        cnt = self.config_mgr.count_samples(cmd["id"])
        self.lbl_studio_target.configure(
            text=f"Seçili Sınıf: {cmd['name']}  ({cnt} kayıt mevcut)"
        )
        self.lbl_studio_hint.configure(text=f"Önerilen / Not Edilen Desen: {cmd['whistle_hint']}")

    def _toggle_serial_recording(self) -> None:
        if self.serial_recording_active:
            self.serial_recording_active = False
            self.btn_rec_serial.configure(
                text="🔁 Seri Kayıt Başlat", fg_color="#8e44ad"
            )
            self.lbl_studio_status.configure(text="Seri kayıt durduruldu.")
            return

        if self.is_recording_busy:
            return
        self.serial_recording_active = True
        self.btn_rec_serial.configure(
            text="⏹️ Seri Kaydı Durdur", fg_color="#d35400"
        )
        self._start_studio_record(save_to_dataset=True)

    def _start_studio_record(self, save_to_dataset: bool) -> None:
        if self.is_recording_busy:
            return
        if self.live_listener and self.live_listener.is_running:
            messagebox.showinfo(
                "Canlı Dinleme Açık",
                "Kayıt almadan önce 4. sekmedeki Canlı Dinlemeyi durdurun.",
            )
            return

        self.is_recording_busy = True
        self.btn_rec_once.configure(state="disabled")
        self.btn_rec_dry.configure(state="disabled")

        target_cmd = self.studio_cmd_id
        sr = int(self.config_mgr.settings.get("sample_rate", 22050))
        dur = float(self.config_mgr.settings.get("record_duration_sec", 2.0))
        dev = self.selected_device_idx

        def worker() -> None:
            try:
                for step_txt in ("Hazırlanın... 2", "Hazırlanın... 1"):
                    self.ui_queue.put(("studio_status", (step_txt, "#ffd166")))
                    time.sleep(0.45)

                self.ui_queue.put(
                    ("studio_status", ("🔴 ŞİMDİ ISLIK ÇALIN! (Kayıt alınıyor...)", "#ff6b6b"))
                )
                y = record_fixed_window(duration_sec=dur, sr=sr, device=dev)
                saved_path = None
                if save_to_dataset:
                    saved_path = save_wav_sample(
                        y,
                        cmd_id=target_cmd,
                        sr=sr,
                        dataset_dir=self.config_mgr.dataset_dir,
                    )

                self.ui_queue.put(
                    ("studio_done", (y, sr, saved_path, target_cmd))
                )
            except Exception as exc:
                self.ui_queue.put(("studio_error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _on_studio_record_done(
        self,
        y: np.ndarray,
        sr: int,
        saved_path: Path | None,
        cmd_id: str,
    ) -> None:
        self.is_recording_busy = False
        self.btn_rec_once.configure(state="normal")
        self.btn_rec_dry.configure(state="normal")

        self.last_recorded_audio = y
        self.btn_play_last.configure(state="normal")

        wad = compute_whistle_activity(y, sr=sr)
        num_pulses, _, _, _ = detect_pulses(y, sr=sr)
        cmd = self.config_mgr.get_command(cmd_id)
        is_bg = bool(cmd and cmd.get("is_background"))

        if saved_path is not None:
            self.last_saved_path = saved_path
            self.btn_del_last.configure(state="normal")
            quality_note = ""
            if wad["peak"] < 0.0004:
                quality_note = (
                    " 🔇 DİKKAT: Mikrofon SESSİZ (0.0000)! Üstten 'Mikrofon Sessizini Aç' butonuna "
                    "basın veya Windows mikrofon sesini açın."
                )
            elif not is_bg and wad["rms"] < 0.008:
                quality_note = " ⚠️ (Ses çok kısık! 'Son Kaydı Sil' ile geri alabilirsiniz)"
            self.lbl_studio_status.configure(
                text=(
                    f"✓ Kaydedildi: {saved_path.name} | Darbe: {num_pulses} | "
                    f"Baskın Frekans: {wad['dominant_freq_hz']:.0f} Hz{quality_note}"
                ),
                text_color="#66d9a0" if not quality_note else "#ff6b6b",
            )
            if wad["peak"] < 0.0004:
                self._check_windows_mic_async()
        else:
            mute_hint = (
                " 🔇 MİKROFON SESSİZDE! Üstten sesi açın." if wad["peak"] < 0.0004 else ""
            )
            self.lbl_studio_status.configure(
                text=(
                    f"🧪 Serbest Deneme (Kaydedilmedi) | Darbe Sayısı: {num_pulses} | "
                    f"Baskın Frekans: {wad['dominant_freq_hz']:.0f} Hz | "
                    f"Islık Benzerliği: {'Evet ✓' if wad['is_whistle_like'] else 'Hayır'}{mute_hint}"
                ),
                text_color="#ff6b6b" if mute_hint else "#7ec8ff",
            )

        self._draw_studio_plots(y, sr=sr)
        self._populate_studio_classes()
        self._populate_cmd_list()
        self._update_studio_banner()

        if self.serial_recording_active and saved_path is not None:
            self.after(900, lambda: self._start_studio_record(save_to_dataset=True))

    def _draw_studio_plots(self, y: np.ndarray, sr: int) -> None:
        self.ax_wave.clear()
        self.ax_spec.clear()
        self._style_studio_axes()

        t_axis = np.linspace(0.0, y.size / float(sr), y.size)
        self.ax_wave.plot(t_axis, y, color="#38bdf8", linewidth=0.9)
        self.ax_wave.set_xlim(0.0, max(0.1, float(t_axis[-1])))
        peak = max(0.15, float(np.max(np.abs(y))) * 1.15)
        self.ax_wave.set_ylim(-peak, peak)

        num_pulses, _, active_mask, _ = detect_pulses(y, sr=sr)
        frame_times = librosa.frames_to_time(
            np.arange(active_mask.size), sr=sr, hop_length=256
        )
        if frame_times.size == active_mask.size and active_mask.size > 0:
            self.ax_wave.fill_between(
                frame_times,
                -peak,
                peak,
                where=active_mask,
                color="#22c55e",
                alpha=0.18,
                label=f"Aktif Darbe ({num_pulses})",
            )
            self.ax_wave.legend(loc="upper right", fontsize=8)

        # Spektrogram + f0 perde eğrisi
        stft_mag = np.abs(librosa.stft(y, n_fft=1024, hop_length=256))
        db_spec = librosa.amplitude_to_db(stft_mag, ref=np.max)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
        band = (freqs >= 400.0) & (freqs <= 4300.0)
        spec_times = librosa.frames_to_time(
            np.arange(db_spec.shape[1]), sr=sr, hop_length=256
        )

        if np.any(band) and spec_times.size > 1:
            self.ax_spec.imshow(
                db_spec[band, :],
                origin="lower",
                aspect="auto",
                extent=[0.0, float(spec_times[-1]), float(freqs[band][0]), float(freqs[band][-1])],
                cmap="magma",
                vmin=-65,
                vmax=0,
            )

        p_times, f0_masked, _ = extract_pitch_contour(y, sr=sr)
        if np.any(np.isfinite(f0_masked)):
            self.ax_spec.plot(
                p_times,
                f0_masked,
                color="#fde047",
                linewidth=2.3,
                label="f0 Perde Eğrisi (Hz)",
            )
            self.ax_spec.legend(loc="upper right", fontsize=8)

        self.ax_spec.set_ylabel("Hz", color="#cbd5e1", fontsize=9)
        self.ax_spec.set_xlabel("Saniye", color="#cbd5e1", fontsize=9)
        self.studio_fig.tight_layout(pad=1.6)
        self.studio_canvas.draw_idle()

    def _play_last_recording(self) -> None:
        if self.last_recorded_audio is not None:
            sr = int(self.config_mgr.settings.get("sample_rate", 22050))
            play_audio(self.last_recorded_audio, sr=sr)

    def _delete_last_saved_wav(self) -> None:
        if self.last_saved_path and self.last_saved_path.exists():
            deleted_name = self.last_saved_path.name
            self.last_saved_path.unlink(missing_ok=True)
            self.last_saved_path = None
            self.btn_del_last.configure(state="disabled")
            self.lbl_studio_status.configure(
                text=f"🗑️ Silindi: {deleted_name}", text_color="#ff9f43"
            )
            self._populate_studio_classes()
            self._populate_cmd_list()
            self._update_studio_banner()

    # ------------------------------------------------------------------
    # Sekme 3: Model Eğitimi
    # ------------------------------------------------------------------
    def _on_start_training(self) -> None:
        self.btn_train.configure(state="disabled")
        use_aug = bool(self.sw_augment.get())
        pitch_inv = bool(self.sw_pitch_invariant.get())
        k_val = int(self.opt_k_features.get())
        ep_val = int(self.opt_scm_epochs.get())

        def worker() -> None:
            try:
                res_base = (
                    PROJECT_ROOT / "test_tid_results"
                    if self.dataset_mode == "external_test"
                    else PROJECT_ROOT
                )
                csv_dir = (
                    PROJECT_ROOT / "DataSetFiyuu_Test"
                    if self.dataset_mode == "external_test"
                    else PROJECT_ROOT / "DataSetFiyuu"
                )
                rep = train_and_compare_models(
                    config=self.config_mgr,
                    dataset_dir=self.config_mgr.dataset_dir,
                    models_dir=self.config_mgr.models_dir,
                    results_base_dir=res_base,
                    tid_csv_dir=csv_dir,
                    num_selected_features=k_val,
                    scm_dl_epochs=ep_val,
                    use_augmentation=use_aug,
                    pitch_invariant_only=pitch_inv,
                    progress_cb=lambda m: self.ui_queue.put(("train_progress", m)),
                )
                self.ui_queue.put(("train_done", rep))
            except Exception as exc:
                self.ui_queue.put(("train_error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _load_existing_training_report(self) -> None:
        rep_path = self.config_mgr.models_dir / "training_report.json"
        if rep_path.exists():
            try:
                with rep_path.open("r", encoding="utf-8") as f:
                    rep = json.load(f)
                self._render_training_report(rep)
                return
            except Exception:
                pass
        self.txt_train_results.delete("1.0", "end")
        self.ax_cm.clear()
        self.cm_canvas.draw_idle()

    def _render_training_report(self, rep: dict[str, Any]) -> None:
        self.txt_train_results.delete("1.0", "end")
        k_sel = rep.get("num_selected_features", "-")
        res_dir = rep.get("results_dir", "-")
        header = (
            f"Ham Kayıt: {rep['num_raw_samples']} | "
            f"Train: {rep['num_train_samples_effective']} | "
            f"Test: {rep['num_test_samples']} | "
            f"Sınıf: {rep['num_classes']} | Seçilen Öznitelik (k): {k_sel}\n"
            f"TID Çıktı Klasörü: {res_dir}\n"
            f"En İyi: {rep['best_model']}  |  Aktif: {rep.get('active_model', rep['best_model'])}\n"
            + "-" * 74
            + "\n"
            f"{'Sınıflandırıcı | Seçici':<30} {'Test Acc':<11} {'Macro-F1':<11} {'Süre'}\n"
            + "-" * 74
            + "\n"
        )
        self.txt_train_results.insert("end", header)

        models_sorted = sorted(
            rep["models"],
            key=lambda x: (x["test_f1_macro"], x["test_accuracy"]),
            reverse=True,
        )
        selectable_names = []
        active_name = rep.get("active_model", rep["best_model"])
        active_entry = models_sorted[0]

        for m in models_sorted:
            star = "★ " if m["model_name"] == active_name else "  "
            line = (
                f"{star}{m['model_name']:<28} "
                f"%{m['test_accuracy'] * 100:>6.1f}     "
                f"%{m['test_f1_macro'] * 100:>6.1f}     "
                f"{m['inference_ms']:.2f} ms\n"
            )
            self.txt_train_results.insert("end", line)
            selectable_names.append(m["model_name"])
            if m["model_name"] == active_name:
                active_entry = m

        sel_feats = active_entry.get("selected_feature_names", [])
        if sel_feats:
            self.txt_train_results.insert(
                "end",
                "\n" + "-" * 74 + f"\nAktif Modelin Seçtiği {len(sel_feats)} Öznitelik:\n"
                + ", ".join(sel_feats) + "\n",
            )

        if selectable_names:
            self.opt_model_choice.configure(values=selectable_names)
            if active_name in selectable_names:
                self.opt_model_choice.set(active_name)

        self._draw_confusion_matrix(
            np.array(active_entry["confusion_matrix"]),
            labels=rep["classes"],
            model_name=active_name,
        )

    def _draw_confusion_matrix(
        self, cm: np.ndarray, labels: list[str], model_name: str
    ) -> None:
        self.ax_cm.clear()
        self.ax_cm.set_facecolor("#12161f")
        if cm.size == 0:
            return

        im = self.ax_cm.imshow(cm, cmap="Blues", aspect="auto")
        self.ax_cm.set_title(
            f"{model_name} — Test Hata Matrisi", color="#e2e8f0", fontsize=11
        )
        ticks = np.arange(len(labels))
        self.ax_cm.set_xticks(ticks)
        self.ax_cm.set_yticks(ticks)
        self.ax_cm.set_xticklabels(labels, rotation=40, ha="right", color="#cbd5e1", fontsize=8)
        self.ax_cm.set_yticklabels(labels, color="#cbd5e1", fontsize=8)

        thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                color = "white" if cm[i, j] > thresh else "#93c5fd"
                self.ax_cm.text(
                    j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=9
                )

        self.cm_fig.tight_layout()
        self.cm_canvas.draw_idle()
        _ = im

    def _on_activate_chosen_model(self) -> None:
        chosen = self.opt_model_choice.get()
        try:
            set_active_model(chosen, models_dir=self.config_mgr.models_dir)
            self._refresh_all_views()
            self.lbl_train_status.configure(
                text=f"✓ Aktif kombinasyon '{chosen}' olarak güncellendi!",
                text_color="#66d9a0",
            )
        except Exception as exc:
            messagebox.showerror("Hata", str(exc))

    # ------------------------------------------------------------------
    # Sekme 4: Canlı Bilgisayar Kontrolü
    # ------------------------------------------------------------------
    def _on_conf_slider(self, val: float) -> None:
        self.lbl_conf_val.configure(
            text=f"Güven Eşiği (Confidence): %{int(round(val * 100))}"
        )
        self.config_mgr.settings["confidence_threshold"] = round(float(val), 2)
        if self.live_listener is not None:
            pass

    def _on_rms_slider(self, val: float) -> None:
        self.lbl_rms_val.configure(
            text=f"Mikrofon Tetikleme Eşiği (RMS): {val:.3f}"
        )
        if self.live_listener is not None:
            self.live_listener.rms_threshold = float(val)

    def _toggle_live_control(self) -> None:
        if self.live_listener and self.live_listener.is_running:
            self.live_listener.stop()
            self.live_listener = None
            self.btn_live_toggle.configure(
                text="🎙️ Canlı Dinlemeyi Başlat", fg_color="#2a7b53"
            )
            self.lbl_wad_state.configure(
                text="Durum: Dinleme durduruldu.", text_color="#94a3b8"
            )
            self.pb_mic_level.set(0.0)
            return

        self.predictor.reload()
        if not self.predictor.is_ready:
            messagebox.showwarning(
                "Eğitilmiş Model Yok",
                "Canlı kontrolü başlatmadan önce Kayıt Stüdyosu'ndan veri toplayıp "
                "3. sekmeden modeli eğitmeniz gerekiyor.",
            )
            return

        sr = int(self.config_mgr.settings.get("sample_rate", 22050))
        win_sec = float(self.config_mgr.settings.get("record_duration_sec", 2.0))
        cooldown = float(self.config_mgr.settings.get("cooldown_sec", 1.2))

        self.live_listener = LiveWhistleListener(
            on_window_captured=lambda w, wad: self.ui_queue.put(
                ("live_window", (w, wad))
            ),
            on_level_update=lambda rms, is_w, hz: self.ui_queue.put(
                ("live_level", (rms, is_w, hz))
            ),
            sr=sr,
            window_sec=win_sec,
            cooldown_sec=cooldown,
            rms_threshold=float(self.sld_rms.get()),
            device=self.selected_device_idx,
        )
        try:
            self.live_listener.start()
            self.btn_live_toggle.configure(
                text="⏹️ Canlı Dinlemeyi Durdur", fg_color="#c0392b"
            )
            self._append_live_log(
                f"Canlı dinleme başlatıldı (Model: {self.predictor.model_name})."
            )
        except Exception as exc:
            self.live_listener = None
            messagebox.showerror("Mikrofon Hatası", str(exc))

    def _handle_live_window(self, window: np.ndarray, wad: dict[str, Any]) -> None:
        sr = int(self.config_mgr.settings.get("sample_rate", 22050))
        pred = self.predictor.predict_audio(window, sr=sr)

        pred_id = pred["predicted_label"]
        conf = pred["confidence"]
        thresh = float(self.sld_conf.get())
        cmd = self.config_mgr.get_command(pred_id)
        cmd_name = cmd["name"] if cmd else pred_id
        is_bg = bool(cmd and cmd.get("is_background"))
        action_key = cmd["action"] if cmd else "none"

        # Top-K görünümü
        self.txt_live_topk.delete("1.0", "end")
        for item in pred["top_k"]:
            c_obj = self.config_mgr.get_command(item["label"])
            c_title = c_obj["name"] if c_obj else item["label"]
            bar_n = int(round(item["prob"] * 18))
            bar = "█" * bar_n + "░" * (18 - bar_n)
            self.txt_live_topk.insert(
                "end", f"{c_title[:22]:<22} {bar} %{item['prob'] * 100:>5.1f}\n"
            )

        if is_bg:
            self.lbl_live_pred.configure(
                text=f"Arka Plan Sesi (%{conf * 100:.1f})", text_color="#94a3b8"
            )
            self.lbl_live_action.configure(text="Aksiyon: Yok (Gürültü filtrelendi)")
            self._append_live_log(
                f"[Filtrelendi] Arka plan / gürültü algılandı (%{conf * 100:.1f})."
            )
            return

        if conf < thresh:
            self.lbl_live_pred.configure(
                text=f"Düşük Güven: {cmd_name} (%{conf * 100:.1f})",
                text_color="#ffb142",
            )
            self.lbl_live_action.configure(
                text=f"Eşik altında kaldı (< %{int(thresh * 100)}), tetiklenmedi."
            )
            self._append_live_log(
                f"[Eşik Altı] {cmd_name} (%{conf * 100:.1f} < %{int(thresh * 100)}) — atlandı."
            )
            return

        self.lbl_live_pred.configure(
            text=f"✓ {cmd_name} (%{conf * 100:.1f})", text_color="#66d9a0"
        )

        if bool(self.sw_execute_os.get()):
            ok, msg = self.os_ctrl.execute(action_key)
            self.lbl_live_action.configure(text=msg)
            self._append_live_log(
                f"[KOMUT] {cmd_name} (%{conf * 100:.1f} | {pred['latency_ms']} ms) -> {msg}"
            )
        else:
            act_lbl = AVAILABLE_ACTIONS.get(action_key, action_key)
            self.lbl_live_action.configure(
                text=f"[Test Modu] Çalıştırılacak aksiyon: {act_lbl}"
            )
            self._append_live_log(
                f"[TEST] {cmd_name} (%{conf * 100:.1f} | {pred['latency_ms']} ms) -> {act_lbl}"
            )

    def _append_live_log(self, text: str) -> None:
        stamp = datetime.now().strftime("%H:%M:%S")
        self.txt_live_log.insert("end", f"[{stamp}] {text}\n")
        self.txt_live_log.see("end")

    # ------------------------------------------------------------------
    # Thread-Safe Kuyruk Tüketici
    # ------------------------------------------------------------------
    def _poll_ui_queue(self) -> None:
        try:
            while True:
                kind, payload = self.ui_queue.get_nowait()
                if kind == "studio_status":
                    msg, color = payload
                    self.lbl_studio_status.configure(text=msg, text_color=color)
                elif kind == "studio_done":
                    y, sr, saved_path, cmd_id = payload
                    self._on_studio_record_done(y, sr, saved_path, cmd_id)
                elif kind == "mic_status":
                    if payload.get("supported"):
                        vol = payload.get("volume_pct", 0.0)
                        if payload.get("muted") or vol < 1.0:
                            self.lbl_mic_state.configure(
                                text=f"🔇 Windows Mikrofonu SESSİZDE! (%{vol:.0f})",
                                text_color="#ff6b6b",
                            )
                            self.btn_unmute_mic.pack(side="left", padx=4, pady=8)
                        else:
                            self.lbl_mic_state.configure(
                                text=f"🎤 Mikrofon Açık (%{vol:.0f})",
                                text_color="#66d9a0",
                            )
                            self.btn_unmute_mic.pack_forget()
                    else:
                        self.lbl_mic_state.configure(text="")
                elif kind == "ext_dl_done":
                    self.btn_inspect_sample.configure(state="normal")
                    self._refresh_all_views()
                    self.lbl_studio_status.configure(
                        text=f"✓ Web test veri seti indirildi ({payload['total_wavs']} WAV)! 'Örnek İncele & Dinle' ile dinleyebilirsiniz.",
                        text_color="#66d9a0",
                    )
                elif kind == "studio_error":
                    self.is_recording_busy = False
                    self.serial_recording_active = False
                    self.btn_rec_once.configure(state="normal")
                    self.btn_rec_dry.configure(state="normal")
                    self.btn_inspect_sample.configure(state="normal")
                    messagebox.showerror("Kayıt Hatası", str(payload))
                elif kind == "train_progress":
                    self.lbl_train_status.configure(
                        text=str(payload), text_color="#ffd166"
                    )
                elif kind == "train_done":
                    self.btn_train.configure(state="normal")
                    self.lbl_train_status.configure(
                        text=f"✓ Eğitim tamamlandı! En iyi model: {payload['best_model']}",
                        text_color="#66d9a0",
                    )
                    self._refresh_all_views()
                    self._render_training_report(payload)
                elif kind == "train_error":
                    self.btn_train.configure(state="normal")
                    self.lbl_train_status.configure(
                        text="Eğitim durduruldu.", text_color="#ff7675"
                    )
                    messagebox.showwarning("Eğitim Uyarısı", str(payload))
                elif kind == "live_level":
                    rms, is_w, hz = payload
                    self.pb_mic_level.set(min(1.0, float(rms) * 8.0))
                    if is_w:
                        self.lbl_wad_state.configure(
                            text=f"🎵 Islık yakalanıyor! (~{hz:.0f} Hz)",
                            text_color="#66d9a0",
                        )
                    else:
                        self.lbl_wad_state.configure(
                            text=f"Dinleniyor... (RMS: {rms:.4f})",
                            text_color="#94a3b8",
                        )
                elif kind == "live_window":
                    w, wad = payload
                    self._handle_live_window(w, wad)
        except queue.Empty:
            pass
        self.after(60, self._poll_ui_queue)

    def _on_close(self) -> None:
        self.serial_recording_active = False
        if self.live_listener is not None:
            self.live_listener.stop()
        self.config_mgr.save()
        self.destroy()
