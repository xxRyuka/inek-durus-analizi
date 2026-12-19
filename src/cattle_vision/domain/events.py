"""Analiz akışı olayları ve özel istisnalar."""

from __future__ import annotations

from dataclasses import dataclass


class CattleVisionError(Exception):
    """Uygulama genelindeki tüm kontrollü hataların taban sınıfı."""


class ModelLoadError(CattleVisionError):
    """Model veya manifest yüklenemediğinde fırlatılır."""


class MediaIOError(CattleVisionError):
    """Fotoğraf, video veya kamera akışı okunamadığında/yazılamadığında fırlatılır."""


class AnalysisCancelledError(CattleVisionError):
    """Kullanıcı devam eden bir analizi iptal ettiğinde fırlatılır."""


@dataclass(frozen=True)
class AnalysisProgress:
    """Video veya toplu analiz sırasında üst katmanlara iletilen ilerleme bilgisi."""

    current: int
    total: int
    message: str = ""
    fps: float = 0.0

    @property
    def percent(self) -> float:
        if self.total <= 0:
            return 0.0
        return min(100.0, max(0.0, (self.current / self.total) * 100.0))
