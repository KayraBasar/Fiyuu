"""MLEnd + FSD50K + (ESC-50 & Nonspeech7k) hazır test veri seti indirici."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.audio.external_datasets import download_all_three_test_datasets  # noqa: E402


def main() -> None:
    res = download_all_three_test_datasets(
        notify=lambda m: print(m, flush=True),
    )
    print("\n=== İNDİRİLEN TEST VERİ SETİ ÖZETİ ===")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
