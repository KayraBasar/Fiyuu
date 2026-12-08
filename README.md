# 🎵 Fiyuu × TID (SCM-DL) — Islıkla Bilgisayar Kontrol Sistemi

**Fiyuu**, mikrofondan kaydedeceğiniz kendi ıslık veri setinizle **en az 10 farklı ıslık komutunu** sınıflandırıp düşük gecikmeli **C (`win_control.dll`) + Python (`ctypes`)** köprüsü üzerinden Windows bilgisayarınızı kontrol eden, makine öğrenmesi tarafında ise hocanızın **TID (`SCM-DL: Split-Combine-Merge Deep Learning`)** mimarisini (`TID-main`) kullanan uçtan uca bir projedir.

---

## 🚀 Hızlı Başlangıç

Masaüstü stüdyosunu başlatmak için klasördeki **`baslat.bat`** dosyasına çift tıklayabilir veya terminalden çalıştırabilirsiniz:

```powershell
.\.venv\Scripts\python.exe main.py
```

Hocanızın `TID-main` komut satırı akışıyla birebir aynı biçimde (`k` seçilecek öznitelik sayısı ile) çalıştırmak isterseniz:

```powershell
.\.venv\Scripts\python.exe run_tid_whistle.py 12
```

---

## 🧠 TID (`SCM-DL`) Entegrasyonu Nasıl Çalışır?

1. **Akustik Öznitelik Çıkarımı (`src/ml/features.py`)**:
   Her 2.0 saniyelik ıslık penceresinden **darbe ritmi (10)**, **başlangıç kaymasına duyarsız $f_0$ perde eğrisi (14)**, **spektral tonalite (9)** ve **MFCC + Delta-MFCC (52)** olmak üzere toplam **85 öznitelik** çıkarılır ve `DataSetFiyuu/FiyuuWhistle_TID.csv` (`Branch` hedef sütunuyla) olarak dışa aktarılır.
2. **TID Ön-İşleme ve 9 Öznitelik Seçme Yöntemi (`TID-main/feature_selection/`)**:
   Veri sızıntısını önlemek için önce katmanlı eğitim/test ayrımı yapılır, `MinMaxScaler` yalnızca eğitim verisinde fit edilir ve aşağıdaki **9 seçici** ile en iyi `k` öznitelik (varsayılan `k = 12`) seçilir:
   - `SelKBest_chi2`, `SelKBest_ANOVA`, `SelKBest_MI`
   - `LassoKBest`
   - `BorutaKBest_RF`
   - `RFE_RFC`, `RFE_ETC`, `RFE_SVC`, `RFE_DTC`
3. **5 Sınıflandırıcı × 9 Öznitelik Seçici = 45 Deney (`TID-main/classifiers/` & `models/SCM_DL_BaseModel.py`)**:
   - **`SCM_DL`** (*Split-Combine-Merge Deep Learning*: `k` özniteliği 3 paralel dala bölen, ikili birleştirme katmanları ve birleşik yoğun katmanla sınıflandıran özel derin öğrenme ağı)
   - **`RFC`** (Random Forest), **`ETC`** (Extra Trees), **`SVC`** (Support Vector Classifier), **`DTC`** (Decision Tree)
4. **Otomatik TID Rapor Çıktıları (`Results_<k>/`)**:
   - `Figures<timestamp>/`: 9 öznitelik sıralama grafiği
   - `Confusions<timestamp>/`: 45 kombinasyonun Confusion Matrix `.png`/`.csv` ve `CinsRocRecPrec` ROC grafikleri
   - `FE_Results_<timestamp>.txt`: Seçilen öznitelikler, `Ortak Feature Set` ve `Bileske Feature Set`
   - `ResultDF_<k>_Features_<timestamp>.csv`: `9 × 5` özet doğruluk tablosu

---

## 🧭 Masaüstü Uygulaması İş Akışı

- **1. Sekme — Komutlar & Islık Kurgusu**: 10+ ıslık komutu ve `arka_plan` sınıfını düzenleyin, yeni komut ekleyin ve C DLL aksiyonlarını tek tıkla test edin.
- **2. Sekme — Kayıt Stüdyosu**: `🧪 Serbest Deneme` ile ıslıkların $f_0$ perde eğrisini ve darbe sayısını görerek desenlerinize karar verin; `🔁 Seri Kayıt` ile hızlıca veri setinizi oluşturun.
- **3. Sekme — TID & SCM-DL Eğitimi**: Seçilecek öznitelik sayısını (`k = 6, 9, 12, 15, 18, 24`) ve `SCM_DL` epoch değerini seçip 45 kombinasyonu eğitin; istediğiniz `(Sınıflandırıcı | Öznitelik Seçici)` çiftini canlı kontrol için aktif edin.
- **4. Sekme — Canlı Bilgisayar Kontrolü**: Seçilen `k` öznitelik ve aktif `SCM_DL` / `Sklearn` modeliyle gerçek zamanlı ıslıklarınızı algılayıp `win_control.dll` ile bilgisayarınızı yönetin.

---

## 🌐 Hazır Web Test Veri Setleri Entegrasyonu (MLEnd + FSD50K + ESC-50/Nonspeech7k)

Kendi ıslık veri setinizi kaydetmeden önce gerçek insan ıslıkları ve arka plan seslerini dinleyip spektrogram/$f_0$ eğrilerini incelemek ve `TID × SCM-DL` boru hattını test etmek için 3 açık kaynak entegre edilmiştir (`external_test_dataset/`, kişisel `dataset/` klasörünüzden tamamen izoledir):

1. **MLEnd Hums and Whistles (QMUL)**: Yalnızca `Whistle` etiketli 8 farklı insan ıslığı melodisi sınıfı (`Potter`, `StarWars`, `Panther`, `Rain`, `Hakuna`, `Mamma`, `Showman`, `Frozen`).
2. **FSD50K (`arka_plan` - Zenodo 4060432)**: Çok parçalı arşivden tüm 6 GB indirilmeden `HTTP Range` ile çekilen konuşma, klavye, yazma ve nefes klipleri.
3. **ESC-50 & Nonspeech7k (`arka_plan` - GitHub & Zenodo 6967442)**: Klavye, mouse tıklaması, nefes, öksürük ve gülme sesleri.

- **Arayüzden Kullanım**: Üst çubuktaki **`🌐 Web Test Veri Seti (MLEnd+FSD50K+ESC50)`** moduna geçip **2. Sekmede `📂 Örnek İncele & Dinle`** butonuyla gerçek ıslıkları dinleyebilir, **3. Sekmeden** 45'li `TID × SCM-DL` eğitimini test veri seti üzerinde çalıştırabilirsiniz.
- **Terminalden İndirme / Yenileme**:
  ```powershell
  .\.venv\Scripts\python.exe scripts\fetch_external_test_datasets.py
  ```

---

## 📊 Ders Raporu Notebook'u

```powershell
.\.venv\Scripts\jupyter.exe notebook notebooks/ml_analiz_ve_karsilastirma.ipynb
```

---

## 📚 Akademik Referans (`TID-main`)

- Abidin, D., & Erdem, M. G. (2025). *SCM-DL: Split-Combine-Merge Deep Learning Model Integrated With Feature Selection in Sports for Talent Identification*. IEEE Access, 13, 71148-71172. `doi: 10.1109/ACCESS.2025.3562551`
