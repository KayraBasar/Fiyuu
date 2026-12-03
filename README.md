# 🎵 Fiyuu — Islıkla Bilgisayar Kontrol Sistemi (Machine Learning Projesi)

**Fiyuu**, mikrofondan kaydedeceğiniz kendi ıslık veri setinizle yerel olarak eğitilen, **en az 10 farklı ıslık komutunu** sınıflandırıp düşük gecikmeli **C (`win_control.dll`) + Python (`ctypes`)** köprüsü üzerinden Windows bilgisayarınızı kontrol eden uçtan uca bir Makine Öğrenmesi projesidir.

---

## 🚀 Hızlı Başlangıç

Masaüstü stüdyosunu başlatmak için klasördeki **`baslat.bat`** dosyasına çift tıklayabilir veya terminalden çalıştırabilirsiniz:

```powershell
.\.venv\Scripts\python.exe main.py
```

---

## 🧭 Adım Adım İş Akışı (Veri Setiniz Henüz Hazır Olmadığı İçin)

Uygulama 4 ardışık sekmeden oluşur:

### 1. Sekme: Komutlar & Islık Kurgusu (`config/commands.json`)
- Başlangıç şablonu olarak **10 farklı ıslık komutu + 1 `Arka Plan / Gürültü` negatif sınıfı** (toplam 11 sınıf) hazır tanımlanmıştır.
- Veri setinize ve kendi ıslık kabiliyetinize göre her komutun **adını**, **ıslık desen notunu** (örn. yükselen `↗`, alçalan `↘`, 2 kesik `• •`, 3 kesik `• • •`, tepe `↗↘`) ve **tetikleyeceği Windows aksiyonunu** dilediğiniz an değiştirebilir veya yeni komutlar ekleyebilirsiniz.
- **`⚡ Aksiyonu Şimdi Test Et (C DLL)`** butonuyla C modülünün ses, medya ve pencere kontrollerini anında doğrulayabilirsiniz.

### 2. Sekme: Kayıt Stüdyosu (`dataset/<komut_id>/`)
- **`🧪 Serbest Deneme (Kaydetmez)`**: Veri setine başlamadan önce farklı ıslık şekillerini deneyip alt grafikte **Spektrogram + $f_0$ Perde Eğrisi (Sarı Çizgi)** ve **Darbe (Pulse) Sayısı** çıktısını incelemenizi sağlar. Birbirinden en kolay ayrışan 10 ıslık desenini böylece görerek seçebilirsiniz!
- **`🔴 Tek Kayıt Al`** ve **`🔁 Seri Kayıt Başlat`**: Seçtiğiniz sınıf için arka arkaya hızlıca 2.0 saniyelik `.wav` kayıtları alır. Hatalı kaydı **`🗑️ Son Kaydı Sil`** ile tek tıkla geri alabilirsiniz.
- **Öneri**: Her ıslık komutu için **25–40 kayıt** ve `Arka Plan / Gürültü` sınıfı için konuşma, klavye tıklaması, nefes ve oda sessizliği içeren **35–50 kayıt** almanız yanlış tetiklemeleri (false positive) neredeyse sıfıra indirir.

### 3. Sekme: Model Eğitimi ve Karşılaştırma (`src/ml/`)
- Veri sızıntısını (*data leakage*) önlemek için önce **Stratified Train/Test** ayrımı yapılır, ardından yalnızca eğitim verisine isteğe bağlı **Ses Çoğaltma (Augmentation: zaman kaydırma, kazanç, ortam gürültüsü, mikro perde kayması)** ve `StandardScaler` uygulanır.
- Her ses penceresinden **85 boyutlu yorumlanabilir öznitelik vektörü** çıkarılır:
  - **Ritim & Zarf (10)**: Darbe sayısı (`num_pulses`), aktif süre, ilk/son darbe oranı, zamansal ağırlık merkezi.
  - **Perde Eğrisi / $f_0$ Dinamikleri (14)**: Başlangıç zamanından bağımsız (shift-invariant) doğrusal eğim (`f0_slope_hz`), parabolik eğrilik (`f0_curvature_hz`), baş/orta/son üçlü ortalamalar, vibrato oranı.
  - **Spektral Tonalite (9)**: Islık bandı enerji oranı (`480–4200 Hz`), spektral tepe keskinliği (`spectral_crest`), düzlük (`flatness`), kütle merkezi (`centroid`), ZCR.
  - **Cepstral Temsil (52)**: 13 MFCC + 13 Delta-MFCC ortalama ve standart sapmaları.
- Tek tıkla **7 farklı model** (`Dummy_Baseline`, `Logistic_Regression`, `KNN`, `SVM_RBF`, `Random_Forest`, `Extra_Trees`, `MLP_NeuralNet`) eğitilir, çapraz doğrulama (Stratified K-Fold CV) ve test hata matrisi (Confusion Matrix) karşılaştırılır. İstediğiniz modeli canlı kontrol için aktif edebilirsiniz.

### 4. Sekme: Canlı Bilgisayar Kontrolü
- Gerçek zamanlı mikrofondan halka tampon (*ring buffer*) ve `0.18 sn` ön-kayıt (*pre-roll*) ile ıslığı başından sonuna bölmeden yakalar, aktif ML modeliyle sınıflandırır ve güven eşiğini (`Confidence Threshold`) geçen komutları `win_control.dll` üzerinden anında çalıştırır.

---

## 📊 Machine Learning Ders Raporu Notebook'u

Veri setinizi kaydettikten sonra ders sunumu ve raporunuz için hazırlanan analiz defterini çalıştırabilirsiniz:

```powershell
.\.venv\Scripts\jupyter.exe notebook notebooks/ml_analiz_ve_karsilastirma.ipynb
```

Notebook içerisinde veri şeması kontrolü, eksik/aykırı değer analizi, sınıf dağılımı, akustik öznitelik görselleştirmeleri, **PCA 2B izdüşümü**, **Stratified K-Fold + %95 Bootstrap güven aralıkları**, **7 model karşılaştırması**, **Confusion Matrix** ve **Öznitelik Önem Düzeyi (Feature Importance)** analizleri yer alır.

---

## 🛠️ C Modülünü Yeniden Derleme (İsteğe Bağlı)

`c_ext/win_control.dll` hazır derlenmiş durumdadır. C kaynak kodunda (`c_ext/win_control.c`) değişiklik yaparsanız Visual Studio MSVC veya MinGW GCC ile yeniden derlemek için:

```powershell
cmd.exe /c c_ext\build_dll.bat
```
