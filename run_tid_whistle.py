"""TID-main Komut Satırı Çalıştırıcısı (Hocanın `python main.py <k>` kullanımıyla birebir uyumlu).

Kullanım:
    python run_tid_whistle.py 12
"""

from __future__ import annotations

import sys

from src.ml.trainer import train_and_compare_models


def main() -> None:
    if len(sys.argv) < 2:
        num_features = 12
        print(f"Öznitelik sayısı belirtilmedi, varsayılan kullanılıyor: k={num_features}")
    else:
        num_features = int(sys.argv[1])

    epochs = int(sys.argv[2]) if len(sys.argv) >= 3 else 120
    print(f"[Fiyuu x TID-SCM-DL] Seçilecek Öznitelik Sayısı (k): {num_features} | SCM_DL Epochs: {epochs}")

    report = train_and_compare_models(
        num_selected_features=num_features,
        scm_dl_epochs=epochs,
        progress_cb=lambda m: print(f">> {m}"),
    )
    print("\n" + "=" * 70)
    print(f"Sonuç Klasörü : {report['results_dir']}")
    print(f"Özet Tablo CSV: {report['summary_csv']}")
    print(f"En İyi Model  : {report['best_model']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
