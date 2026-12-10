"""TID-main Komut Satırı Çalıştırıcısı (Experiment A, Experiment B ve Multi-K Sweep).

Kullanım Örnekleri:
    python run_tid_whistle.py 12
    python run_tid_whistle.py 12 --epochs 150
    python run_tid_whistle.py --sweep 6 9 12 15 18
    python run_tid_whistle.py 12 --exp-b
    python run_tid_whistle.py 12 --full-features
"""

from __future__ import annotations

import argparse

from src.ml.experiments import run_multi_k_sweep
from src.ml.trainer import run_experiment_b_unseen_user, train_and_compare_models


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fiyuu x TID (SCM-DL + 9 Öznitelik Seçici) Deney Çalıştırıcısı"
    )
    parser.add_argument(
        "k",
        nargs="?",
        type=int,
        default=12,
        help="Seçilecek öznitelik sayısı K (varsayılan: 12)",
    )
    parser.add_argument("--epochs", type=int, default=120, help="SCM_DL epoch sayısı")
    parser.add_argument(
        "--full-features",
        action="store_true",
        help="Desen odaklı filtre yerine mutlak frekans dahil tüm öznitelikleri kullanır",
    )
    parser.add_argument(
        "--sweep",
        nargs="+",
        type=int,
        default=None,
        help="Çoklu K taraması çalıştırır (örn. --sweep 6 9 12 15 18)",
    )
    parser.add_argument(
        "--exp-b",
        action="store_true",
        help="Katılımcı bazlı ayrık Experiment B (Unseen-User) çalıştırır",
    )
    args = parser.parse_args()
    pitch_invariant = not args.full_features

    if args.sweep:
        print(f"[Multi-K Sweep] K={args.sweep} | Epochs={args.epochs} | Pitch-Invariant={pitch_invariant}")
        sweep_res = run_multi_k_sweep(
            k_values=args.sweep,
            scm_dl_epochs=args.epochs,
            pitch_invariant_only=pitch_invariant,
            progress_cb=lambda m: print(f">> {m}"),
        )
        print("\n=== ÇOKLU K TARAMASI TAMAMLANDI ===")
        print(f"CSV Özeti  : {sweep_res['csv_path']}")
        print(f"Grafik     : {sweep_res['plot_path']}")
        print(f"En İyi     : {sweep_res['best']}")
        return

    if args.exp_b:
        print(f"[Experiment B: Unseen-User] K={args.k} | Epochs={args.epochs} | Pitch-Invariant={pitch_invariant}")
        exp_b = run_experiment_b_unseen_user(
            num_selected_features=args.k,
            scm_dl_epochs=args.epochs,
            pitch_invariant_only=pitch_invariant,
            progress_cb=lambda m: print(f">> {m}"),
        )
        print("\n=== EXPERIMENT B SONUCU ===")
        print(exp_b)
        return

    print(
        f"[Experiment A: Fiyuu x TID-SCM-DL] K={args.k} | Epochs={args.epochs} | Pitch-Invariant={pitch_invariant}"
    )
    report = train_and_compare_models(
        num_selected_features=args.k,
        scm_dl_epochs=args.epochs,
        pitch_invariant_only=pitch_invariant,
        progress_cb=lambda m: print(f">> {m}"),
    )
    print("\n" + "=" * 70)
    print(f"Sonuç Klasörü : {report['results_dir']}")
    print(f"Özet Tablo CSV: {report['summary_csv']}")
    print(f"En İyi Model  : {report['best_model']}")
    print("=" * 70)


if __name__ == "__main__":
    main()
