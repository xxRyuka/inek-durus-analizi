"""Anlık sürü duruş metriklerini gösteren KPI kart bileşeni."""

from __future__ import annotations

from PySide6.QtWidgets import QFrame, QGridLayout, QLabel, QVBoxLayout, QWidget

from cattle_vision.domain.models import FrameAnalysis
from cattle_vision.ui.theme import COLORS


class _MetricTile(QFrame):
    def __init__(self, title: str, accent_hex: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("KpiCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 9, 12, 9)
        layout.setSpacing(2)

        self._title = QLabel(title)
        self._title.setStyleSheet(f"color: {accent_hex}; font-size: 11px; font-weight: 700; background: transparent;")
        self._value = QLabel("—")
        self._value.setStyleSheet("color: #F8FAFC; font-size: 20px; font-weight: 700; background: transparent;")
        self._sub = QLabel("")
        self._sub.setStyleSheet("color: #94A3B8; font-size: 11px; background: transparent;")

        layout.addWidget(self._title)
        layout.addWidget(self._value)
        layout.addWidget(self._sub)

    def set_data(self, value: str, sub: str = "") -> None:
        self._value.setText(value)
        self._sub.setText(sub)


class SummaryCards(QWidget):
    """2x2 ızgara halinde Toplam / Ayakta / Yatıyor / Belirsiz KPI kartları."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(8)

        self._total = _MetricTile("TOPLAM SIĞIR", "#E2E8F0")
        self._standing = _MetricTile("AYAKTA", COLORS["standing"])
        self._lying = _MetricTile("YATIYOR", COLORS["lying"])
        self._uncertain = _MetricTile("BELİRSİZ / GÜVEN", COLORS["uncertain"])

        grid.addWidget(self._total, 0, 0)
        grid.addWidget(self._standing, 0, 1)
        grid.addWidget(self._lying, 1, 0)
        grid.addWidget(self._uncertain, 1, 1)

    def clear(self) -> None:
        self._total.set_data("—", "")
        self._standing.set_data("—", "")
        self._lying.set_data("—", "")
        self._uncertain.set_data("—", "")

    def update_from_frame(self, frame: FrameAnalysis | None) -> None:
        if frame is None:
            self.clear()
            return
        total = frame.cow_count
        if total == 0:
            self._total.set_data("0", f"{frame.inference_ms:.0f} ms")
            self._standing.set_data("0", "%0")
            self._lying.set_data("0", "%0")
            self._uncertain.set_data("0", "Tespit yok")
            return

        st_pct = round(frame.standing_count / total * 100)
        ly_pct = round(frame.lying_count / total * 100)
        conf_pct = round(frame.mean_confidence * 100)

        self._total.set_data(str(total), f"{frame.inference_ms:.0f} ms")
        self._standing.set_data(str(frame.standing_count), f"%{st_pct}")
        self._lying.set_data(str(frame.lying_count), f"%{ly_pct}")
        self._uncertain.set_data(str(frame.uncertain_count), f"Ort. %{conf_pct}")
