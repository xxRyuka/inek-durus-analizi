"""Dönen uygulama loglama yapılandırması ve global beklenmeyen hata yakalayıcı."""

from __future__ import annotations

import logging
import os
import sys
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable


def default_log_dir() -> Path:
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "CattleVision" / "logs"
    return Path.home() / ".cattle_vision" / "logs"


def configure_logging(log_dir: Path | None = None, level: int = logging.INFO) -> Path:
    target_dir = log_dir or default_log_dir()
    target_dir.mkdir(parents=True, exist_ok=True)
    log_file = target_dir / "cattle_vision.log"

    root_logger = logging.getLogger("cattle_vision")
    root_logger.setLevel(level)
    if root_logger.handlers:
        return log_file

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = RotatingFileHandler(
        log_file, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    console = logging.StreamHandler()
    console.setLevel(logging.WARNING)
    console.setFormatter(formatter)
    root_logger.addHandler(console)
    root_logger.info("CattleVision günlükleme başlatıldı: %s", log_file)
    return log_file


def install_global_exception_hook(on_error: Callable[[str], None] | None = None) -> None:
    logger = logging.getLogger("cattle_vision.crash")

    def _hook(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        details = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logger.critical("Yakalanmamış uygulama hatası:\n%s", details)
        if on_error is not None:
            try:
                on_error(f"{exc_type.__name__}: {exc_value}")
            except Exception:
                pass

    sys.excepthook = _hook
