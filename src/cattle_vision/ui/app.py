"""CattleVision masaüstü uygulaması giriş noktası."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QMessageBox

from cattle_vision.application.factory import (
    create_analysis_service,
    default_config_for_manifest,
    default_manifest_path,
    resolve_project_root,
)
from cattle_vision.domain.config import ModelManifest
from cattle_vision.domain.events import CattleVisionError
from cattle_vision.infrastructure.logging_setup import configure_logging, install_global_exception_hook
from cattle_vision.infrastructure.settings_store import SettingsStore
from cattle_vision.ui.main_window import MainWindow
from cattle_vision.ui.theme import build_stylesheet

logger = logging.getLogger("cattle_vision.app")


def _resolve_app_icon() -> QIcon | None:
    root = resolve_project_root()
    for rel in ("assets/cattle_vision.ico", "assets/cattle_vision.png"):
        icon_path = root / rel
        if icon_path.is_file():
            return QIcon(str(icon_path))
    return None


def main(manifest_path: Path | None = None) -> int:
    log_file = configure_logging()
    app = QApplication(sys.argv)
    app.setApplicationName("CattleVision")
    app.setOrganizationName("CattleVision")
    app.setStyleSheet(build_stylesheet())

    icon = _resolve_app_icon()
    if icon is not None:
        app.setWindowIcon(icon)

    def _on_unhandled_crash(message: str) -> None:
        QMessageBox.critical(None, "CattleVision — Beklenmeyen Hata", message)

    install_global_exception_hook(on_error=_on_unhandled_crash)

    resolved_manifest = manifest_path or default_manifest_path()
    manifest_defaults = None
    if resolved_manifest.is_file():
        try:
            manifest_defaults = default_config_for_manifest(ModelManifest.from_file(resolved_manifest))
        except Exception:
            manifest_defaults = None

    settings_store = SettingsStore()
    config = settings_store.load(defaults=manifest_defaults)

    try:
        service, manifest = create_analysis_service(manifest_path=resolved_manifest, config=config)
    except CattleVisionError as exc:
        logger.error("Model yükleme hatası: %s", exc)
        QMessageBox.critical(None, "Model Yükleme Hatası", str(exc))
        return 1

    logger.info(
        "Uygulama başlatıldı (v%s, profil=%s, sağlayıcı=%s, log=%s)",
        manifest.version,
        config.model_profile,
        service.active_execution_provider(),
        log_file,
    )
    window = MainWindow(service=service, manifest=manifest, settings_store=settings_store)
    if icon is not None:
        window.setWindowIcon(icon)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
