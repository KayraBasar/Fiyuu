"""Fiyuu — Islıkla Bilgisayar Kontrol Sistemi Başlangıç Noktası."""

from __future__ import annotations

from src.gui.app import FiyuuApp


def main() -> None:
    app = FiyuuApp()
    app.mainloop()


if __name__ == "__main__":
    main()
