"""Komut tanımları ve uygulama ayarlarının yönetimi."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "commands.json"
DATASET_DIR = PROJECT_ROOT / "dataset"
MODELS_DIR = PROJECT_ROOT / "models"


def slugify_tr(text: str) -> str:
    """Türkçe karakterleri güvenli klasör/sınıf kimliğine dönüştürür."""
    tr_map = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    cleaned = text.translate(tr_map).lower().strip()
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned).strip("_")
    return cleaned or "komut"


class ConfigManager:
    """`config/commands.json` dosyasını okur, günceller ve doğrular."""

    def __init__(
        self,
        config_path: Path = CONFIG_PATH,
        dataset_dir: Path = DATASET_DIR,
        models_dir: Path = MODELS_DIR,
    ) -> None:
        self.config_path = config_path
        self.dataset_dir = dataset_dir
        self.models_dir = models_dir
        self.data: dict[str, Any] = self._load()
        self.ensure_directories()

    def _load(self) -> dict[str, Any]:
        if not self.config_path.exists():
            raise FileNotFoundError(f"Yapılandırma dosyası bulunamadı: {self.config_path}")
        with self.config_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def save(self) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        with self.config_path.open("w", encoding="utf-8") as f:
            json.dump(self.data, f, ensure_ascii=False, indent=2)
        self.ensure_directories()

    def ensure_directories(self) -> None:
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        for cmd in self.commands:
            (self.dataset_dir / cmd["id"]).mkdir(parents=True, exist_ok=True)

    @property
    def settings(self) -> dict[str, Any]:
        return self.data.setdefault("settings", {})

    @property
    def commands(self) -> list[dict[str, Any]]:
        return self.data.setdefault("commands", [])

    def get_command(self, cmd_id: str) -> dict[str, Any] | None:
        for cmd in self.commands:
            if cmd["id"] == cmd_id:
                return cmd
        return None

    def active_whistle_commands(self) -> list[dict[str, Any]]:
        return [c for c in self.commands if not c.get("is_background", False)]

    def update_command(
        self,
        cmd_id: str,
        name: str,
        whistle_hint: str,
        action: str,
    ) -> bool:
        cmd = self.get_command(cmd_id)
        if cmd is None:
            return False
        cmd["name"] = name.strip() or cmd["name"]
        cmd["whistle_hint"] = whistle_hint.strip()
        cmd["action"] = action
        self.save()
        return True

    def add_command(
        self,
        name: str,
        whistle_hint: str,
        action: str,
        is_background: bool = False,
    ) -> dict[str, Any]:
        base_id = slugify_tr(name)
        existing_ids = {c["id"] for c in self.commands}
        cmd_id = base_id
        idx = 2
        while cmd_id in existing_ids:
            cmd_id = f"{base_id}_{idx}"
            idx += 1

        new_cmd = {
            "id": cmd_id,
            "name": name.strip(),
            "whistle_hint": whistle_hint.strip(),
            "action": "none" if is_background else action,
            "is_background": is_background,
        }
        # Arka plan sınıfı her zaman en sonda kalsın
        bg_items = [c for c in self.commands if c.get("is_background", False)]
        fg_items = [c for c in self.commands if not c.get("is_background", False)]
        if is_background:
            bg_items.append(new_cmd)
        else:
            fg_items.append(new_cmd)
        self.data["commands"] = fg_items + bg_items
        self.save()
        return new_cmd

    def remove_command(self, cmd_id: str) -> bool:
        before = len(self.commands)
        self.data["commands"] = [c for c in self.commands if c["id"] != cmd_id]
        if len(self.commands) < before:
            self.save()
            return True
        return False

    def count_samples(self, cmd_id: str) -> int:
        folder = self.dataset_dir / cmd_id
        if not folder.exists():
            return 0
        return len(list(folder.glob("*.wav")))

    def dataset_summary(self) -> list[dict[str, Any]]:
        summary = []
        for cmd in self.commands:
            summary.append(
                {
                    **cmd,
                    "sample_count": self.count_samples(cmd["id"]),
                }
            )
        return summary
