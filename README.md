# 🎵 Project Fiyu! × TID (SCM-DL) — Islıkla Bilgisayar Kontrol Sistemi

**Fiyuu**, mikrofondan kaydedeceğiniz ıslık komutlarını **100% saf Python** mimarisiyle işleyip hocanızın **TID (`SCM-DL: Split-Combine-Merge Deep Learning`)** çerçevesi üzerinden sınıflandıran ve düşük gecikmeli **saf Python (`Win32 ctypes SendInput`)** katmanı ile Windows bilgisayarınızı kontrol eden uçtan uca bir Makine Öğrenmesi projesidir.

---

## 🚀 Hızlı Başlangıç

Masaüstü stüdyosunu başlatmak için klasördeki **`baslat.bat`** dosyasına çift tıklayabilir veya terminalden çalıştırabilirsiniz:

```powershell
.\.venv\Scripts\python.exe main.py
```

Komut satırından deney çalıştırma seçenekleri:

```powershell
# Experiment A (Mixed-User, Frekans-Bağımsız Desen Modu, K=12)
.\.venv\Scripts\python.exe run_tid_whistle.py 12

# Çoklu K Taraması (K = 6, 9, 12, 15, 18) -> Results_Sweep/
.\.venv\Scripts\python.exe run_tid_whistle.py --sweep 6 9 12 15 18

# Experiment B (Katılımcı Ayrık / Unseen-User Değerlendirmesi)
.\.venv\Scripts\python.exe run_tid_whistle.py 12 --exp-b
```

---

## 🧠 Yönergeyle Birebir Uyumlu Teknik Mimari

1. **%100 Saf Python Bilgisayar Kontrolü (`src/control/os_controller.py`)**:
   - Yönergenin *Bölüm 3.2 (Tamamen Python)* kuralına uygun olarak tüm aksiyonlar doğrudan Python `ctypes` Win32 `SendInput` API ile çalıştırılır.
   - Yönerge *Bölüm 5*'teki `C1`–`C10` komutlarının tamamı (`Volume Up`, `Volume Down`, `Play/Pause`, `Next`, `Previous`, `Scroll Up`, `Scroll Down`, `Left`, `Right`, `Enter / Select`) desteklenir; hazır şablon `config/handout_commands.json` dosyasındadır.
2. **Frekans-Bağımsız Desen Öznitelikleri (`src/ml/features.py`)**:
   - Modelin aynı ıslığı biraz kalın veya ince çaldığınızda mutlak Hz'e takılmasını önlemek için **`PATTERN_FEATURE_NAMES`** (bağıl yarım-ton kontur dilimleri `rel_f0_bin_1..8`, yarım-ton eğim/eğrilik, darbe sayısı ve duraklama süreleri) varsayılan olarak aktiftir.
   - Eğitim verisi çoğaltmada (`augment_training_audio`) yalnızca train ayrımına `±1.5` ila `±4.5` yarım-ton geniş perde kaydırma uygulanır.
3. **TID 9 Öznitelik Seçici × 5 Sınıflandırıcı = 45 Deney (`src/ml/trainer.py`)**:
   - `SelKBest_chi2`, `SelKBest_ANOVA`, `SelKBest_MI`, `LassoKBest`, `BorutaKBest_RF`, `RFE_RFC`, `RFE_ETC`, `RFE_SVC`, `RFE_DTC`
   - `RFC`, `ETC`, `SVC`, `DTC` ve 3 paralel dallı **`SCM_DL`** derin öğrenme ağı
   - Her model için `Accuracy`, `Macro Precision`, `Macro Recall`, `Macro F1`, `Weighted F1`, `Confusion Matrix` ve `CinsRocRecPrec` raporlanır.
4. **Experiment A (Mixed-User), Experiment B (Unseen-User) & Multi-K Sweep**:
   - Katılımcı kimliği içeren (`P01_*`, `P02_*`...) kayıtlar varsa `run_experiment_b_unseen_user()` ile test katılımcıları eğitim/ölçekleme/öznitelik seçiminden tamamen dışlanır.
   - `src/ml/experiments.py` ile tek sabit sızıntısız ayrımda birden fazla `K` için karşılaştırma tablosu ve grafiği üretilir.

---

## 🌐 Hazır Web Test Veri Setleri Entegrasyonu (`external_test_dataset/`)

1. **MLEnd Hums and Whistles (QMUL)**: 8 insan ıslığı melodisi sınıfı (`96 WAV`).
2. **FSD50K (`arka_plan`)**: Konuşma, klavye, yazma ve nefes klipleri (`16 WAV`).
3. **ESC-50 & Nonspeech7k (`arka_plan`)**: Mouse, klavye, öksürük, gülme, nefes sesleri (`30 WAV`).

---

## 📊 Araştırma Makalesi Analiz Defteri

```powershell
.\.venv\Scripts\jupyter.exe notebook notebooks/ml_analiz_ve_karsilastirma.ipynb
```

Notebook; **Bölüm 6 (Zaman + FFT + Spektrogram sinyal analizi)**, **Frekans-Bağımsız EDA & PCA**, **Çoklu `K` taraması**, **Experiment A vs. Experiment B** ve **Hata Analizi** hücrelerini içerir.

---

## 📚 Akademik Referans

- Abidin, D., & Erdem, M. G. (2025). *SCM-DL: Split-Combine-Merge Deep Learning Model Integrated With Feature Selection in Sports for Talent Identification*. IEEE Access, 13, 71148-71172. `doi: 10.1109/ACCESS.2025.3562551`
