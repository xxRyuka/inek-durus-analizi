"""Kullanıcı çalışma zamanı ayarları için kalıcı JSON deposu."""

from __future__ import annotations

import json
import os
from pathlib import Path

from cattle_vision.domain.config import PipelineConfig


def default_settings_path() -> Path:
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "CattleVision" / "settings.json"
    return Path.home() / ".cattle_vision" / "settings.json"


class SettingsStore:
    def __init__(self, path: Path | None = None) -> None:
        self._path = path or default_settings_path()

    @property
    def path(self) -> Path:
        return self._path

    def load(self, defaults: PipelineConfig | None = None) -> PipelineConfig:
        base = defaults or PipelineConfig()
        if not self._path.is_file():
            return base
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            merged = {**base.to_dict(), **data}
            return PipelineConfig.from_dict(merged)
        except (OSError, ValueError, TypeError):
            return base

    def save(self, config: PipelineConfig) -> Path:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps(config.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return self._path
