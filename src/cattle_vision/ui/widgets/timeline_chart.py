"""Video boyunca Ayakta / Yatıyor sayısını gösteren hover ipuçlu etkileşimli QPainter zaman çizelgesi."""

from __future__ import annotations

from typing import Sequence

from PySide6.QtCore import QEvent, QPointF, Qt, Signal
from PySide6.QtGui import QColor, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QToolTip, QWidget

from cattle_vision.domain.models import FrameAnalysis
from cattle_vision.ui.widgets.video_controls import format_timestamp


class TimelineChart(QWidget):
    """Zaman ekseninde sürü duruş dağılımını çizer; hover'da anlık değerleri gösterir, tıklanınca o kareye atlar."""

    index_clicked = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(112)
        self.setMaximumHeight(130)
        self.setMouseTracking(True)
        self._frames: list[FrameAnalysis] = []
        self._active_index: int = 0
        self._hover_index: int | None = None

    def set_frames(self, frames: Sequence[FrameAnalysis]) -> None:
        self._frames = list(frames)
        self._active_index = 0
        self._hover_index = None
        self.update()

    def set_active_index(self, index: int) -> None:
        if 0 <= index < len(self._frames):
            self._active_index = index
            self.update()

    def _plot_margins(self) -> tuple[int, int, int, int]:
        return (36, 22, 16, 22)

    def _x_to_index(self, x: float) -> int:
        ml, _mt, mr, _mb = self._plot_margins()
        pw = max(1, self.width() - ml - mr)
        ratio = max(0.0, min(1.0, (x - ml) / pw))
        return round(ratio * (len(self._frames) - 1))

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        painter.fillRect(self.rect(), QColor("#111B2E"))
        painter.setPen(QPen(QColor("#24334C"), 1))
        painter.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 8, 8)

        painter.setPen(QColor("#94A3B8"))
        painter.drawText(12, 16, "Zaman Çizelgesi")
        painter.setPen(QColor("#10B981"))
        painter.drawText(self.width() - 168, 16, "● Ayakta")
        painter.setPen(QColor("#3B82F6"))
        painter.drawText(self.width() - 92, 16, "● Yatıyor")

        if len(self._frames) < 2:
            painter.setPen(QColor("#64748B"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Zaman grafiği için video analizi gerekir")
            return

        ml, mt, mr, mb = self._plot_margins()
        pw = max(1, self.width() - ml - mr)
        ph = max(1, self.height() - mt - mb)
        max_val = max(1, max(f.cow_count for f in self._frames))

        painter.setPen(QPen(QColor("#1E2C42"), 1))
        for step in (0.0, 0.5, 1.0):
            y = mt + ph * (1.0 - step)
            painter.drawLine(QPointF(ml, y), QPointF(ml + pw, y))
        painter.setPen(QColor("#64748B"))
        painter.drawText(6, mt + 5, str(max_val))
        painter.drawText(6, mt + ph + 3, "0")

        n = len(self._frames)

        def build_path(values: list[int]) -> QPainterPath:
            path = QPainterPath()
            for i, val in enumerate(values):
                x = ml + (i / (n - 1)) * pw
                y = mt + ph * (1.0 - val / max_val)
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            return path

        standing_vals = [f.standing_count for f in self._frames]
        lying_vals = [f.lying_count for f in self._frames]

        for values, hex_color, fill_alpha in (
            (lying_vals, "#3B82F6", 42),
            (standing_vals, "#10B981", 42),
        ):
            line = build_path(values)
            area = QPainterPath(line)
            area.lineTo(ml + pw, mt + ph)
            area.lineTo(ml, mt + ph)
            area.closeSubpath()
            fill = QColor(hex_color)
            fill.setAlpha(fill_alpha)
            painter.fillPath(area, fill)
            painter.setPen(QPen(QColor(hex_color), 2.0))
            painter.drawPath(line)

        # Hover kılavuz çizgisi
        if self._hover_index is not None and 0 <= self._hover_index < n:
            hx = ml + (self._hover_index / (n - 1)) * pw
            painter.setPen(QPen(QColor("#64748B"), 1.0, Qt.PenStyle.DotLine))
            painter.drawLine(QPointF(hx, mt), QPointF(hx, mt + ph))

        # Aktif kare imleci
        cur_x = ml + (self._active_index / (n - 1)) * pw
        painter.setPen(QPen(QColor("#F8FAFC"), 1.5, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(cur_x, mt), QPointF(cur_x, mt + ph))

        painter.setPen(QColor("#64748B"))
        end_sec = self._frames[-1].timestamp_sec
        painter.drawText(ml, self.height() - 6, "0.0s")
        painter.drawText(ml + pw - 36, self.height() - 6, f"{end_sec:.1f}s")

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if len(self._frames) < 2:
            return
        idx = self._x_to_index(event.position().x())
        if idx != self._hover_index:
            self._hover_index = idx
            self.update()
        fr = self._frames[idx]
        tip = (
            f"{format_timestamp(fr.timestamp_sec)} (Kare #{fr.frame_index})\n"
            f"Toplam: {fr.cow_count}  ·  Ayakta: {fr.standing_count}  ·  Yatıyor: {fr.lying_count}"
        )
        if fr.uncertain_count:
            tip += f"  ·  Belirsiz: {fr.uncertain_count}"
        QToolTip.showText(event.globalPosition().toPoint(), tip, self)

    def leaveEvent(self, event: QEvent) -> None:
        if self._hover_index is not None:
            self._hover_index = None
            self.update()
        QToolTip.hideText()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if len(self._frames) < 2:
            return
        idx = self._x_to_index(event.position().x())
        self.set_active_index(idx)
        self.index_clicked.emit(idx)
