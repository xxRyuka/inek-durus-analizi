"""Sürükle-bırak, yakınlaştırma/kaydırma, hover ipucu, sağ tık düzeltme, manuel ROI ve İzleme Alanı tuvali."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QImage,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import QMenu, QToolTip, QWidget

from cattle_vision.application.services import MediaAnalysisService
from cattle_vision.domain.models import BoundingBox, CowObservation, FrameAnalysis


def bgr_to_qpixmap(frame_bgr: np.ndarray) -> QPixmap:
    h, w = frame_bgr.shape[:2]
    rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
    image = QImage(rgb.data, w, h, w * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(image.copy())


class MediaCanvas(QWidget):
    """Fotoğraf ve video karelerini yakınlaştırma, kaydırma, İzleme Alanı ve sağ-tık düzeltmeyle çizer."""

    file_dropped = Signal(Path)
    observation_clicked = Signal(object)  # track_id (int | None)
    observation_correction_requested = Signal(object, str)  # CowObservation, corrected_label
    manual_roi_changed = Signal(object)  # BoundingBox | None
    watch_zone_changed = Signal(object)  # BoundingBox | None
    zoom_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMouseTracking(True)
        self.setMinimumSize(460, 340)
        self._pixmap: QPixmap | None = None
        self._frame_size: tuple[int, int] = (0, 0)
        self._target_rect = QRectF()
        self._analysis: FrameAnalysis | None = None
        self._draw_mode: str = "none"  # "none" | "manual_roi" | "watch_zone"
        self._manual_roi: BoundingBox | None = None
        self._watch_zone: BoundingBox | None = None
        self._drag_start: QPointF | None = None
        self._drag_current: QPointF | None = None
        self._zoom = 1.0
        self._pan_offset = QPointF(0.0, 0.0)
        self._panning = False
        self._pan_last: QPointF | None = None
        self._did_pan_move = False
        self._overlay_badge: str = ""
        self._placeholder = (
            "Fotoğraf veya videoyu buraya sürükleyip bırakın\n"
            "veya üstten Dosya Aç / Örnekler'i seçin"
        )

    def set_placeholder(self, text: str) -> None:
        self._placeholder = text
        self.update()

    def set_overlay_badge(self, text: str) -> None:
        self._overlay_badge = text
        self.update()

    def set_manual_mode(self, enabled: bool) -> None:
        self._draw_mode = "manual_roi" if enabled else ("none" if self._draw_mode == "manual_roi" else self._draw_mode)
        self._sync_draw_cursor()

    def set_zone_mode(self, enabled: bool) -> None:
        self._draw_mode = "watch_zone" if enabled else ("none" if self._draw_mode == "watch_zone" else self._draw_mode)
        self._sync_draw_cursor()

    def _sync_draw_cursor(self) -> None:
        is_drawing = self._draw_mode != "none"
        self.setCursor(Qt.CursorShape.CrossCursor if is_drawing else Qt.CursorShape.ArrowCursor)
        if not is_drawing:
            self._drag_start = None
            self._drag_current = None
        self.update()

    def set_manual_roi(self, roi: BoundingBox | None) -> None:
        self._manual_roi = roi
        self.update()

    def set_watch_zone(self, zone: BoundingBox | None) -> None:
        self._watch_zone = zone
        self.update()

    @property
    def manual_roi(self) -> BoundingBox | None:
        return self._manual_roi

    @property
    def watch_zone(self) -> BoundingBox | None:
        return self._watch_zone

    @property
    def zoom_factor(self) -> float:
        return self._zoom

    def reset_zoom(self) -> None:
        self._zoom = 1.0
        self._pan_offset = QPointF(0.0, 0.0)
        self.zoom_changed.emit(self._zoom)
        self.update()

    def adjust_zoom(self, multiplier: float, anchor: QPointF | None = None) -> None:
        if self._pixmap is None:
            return
        old_zoom = self._zoom
        new_zoom = max(1.0, min(6.0, old_zoom * multiplier))
        if abs(new_zoom - old_zoom) < 1e-4:
            return
        if new_zoom <= 1.001:
            self.reset_zoom()
            return
        if anchor is None:
            anchor = QPointF(self.width() / 2.0, self.height() / 2.0)
        center = QPointF(self.width() / 2.0, self.height() / 2.0)
        ratio = new_zoom / old_zoom
        rel = anchor - center - self._pan_offset
        self._pan_offset = anchor - center - rel * ratio
        self._zoom = new_zoom
        self._clamp_pan()
        self.zoom_changed.emit(self._zoom)
        self.update()

    def set_frame(
        self,
        frame_bgr: np.ndarray | None,
        analysis: FrameAnalysis | None = None,
        *,
        reset_view: bool = False,
    ) -> None:
        self._analysis = analysis
        if frame_bgr is None:
            self._pixmap = None
            self._frame_size = (0, 0)
            self._zoom = 1.0
            self._pan_offset = QPointF(0.0, 0.0)
        else:
            new_size = (int(frame_bgr.shape[1]), int(frame_bgr.shape[0]))
            if reset_view or new_size != self._frame_size:
                self._zoom = 1.0
                self._pan_offset = QPointF(0.0, 0.0)
                self.zoom_changed.emit(self._zoom)
            self._frame_size = new_size
            self._pixmap = bgr_to_qpixmap(frame_bgr)
        self.update()

    def _base_size(self) -> tuple[float, float]:
        if self._pixmap is None or self._pixmap.isNull():
            return (0.0, 0.0)
        cw, ch = max(1, self.width() - 16), max(1, self.height() - 16)
        pw, ph = self._pixmap.width(), self._pixmap.height()
        scale = min(cw / max(1, pw), ch / max(1, ph))
        return (pw * scale, ph * scale)

    def _clamp_pan(self) -> None:
        bw, bh = self._base_size()
        dw, dh = bw * self._zoom, bh * self._zoom
        max_x = max(0.0, (dw - self.width() + 24) / 2.0)
        max_y = max(0.0, (dh - self.height() + 24) / 2.0)
        self._pan_offset = QPointF(
            max(-max_x, min(max_x, self._pan_offset.x())),
            max(-max_y, min(max_y, self._pan_offset.y())),
        )

    def _compute_target_rect(self) -> QRectF:
        if self._pixmap is None or self._pixmap.isNull():
            return QRectF()
        bw, bh = self._base_size()
        dw, dh = bw * self._zoom, bh * self._zoom
        cx = self.width() / 2.0 + self._pan_offset.x()
        cy = self.height() / 2.0 + self._pan_offset.y()
        return QRectF(cx - dw / 2.0, cy - dh / 2.0, dw, dh)

    def _widget_to_image(self, pos: QPointF) -> tuple[float, float] | None:
        if self._target_rect.isEmpty() or self._frame_size[0] <= 0:
            return None
        fw, fh = self._frame_size
        rx = (pos.x() - self._target_rect.left()) / max(1e-6, self._target_rect.width())
        ry = (pos.y() - self._target_rect.top()) / max(1e-6, self._target_rect.height())
        if not (-0.02 <= rx <= 1.02 and -0.02 <= ry <= 1.02):
            return None
        return (max(0.0, min(float(fw), rx * fw)), max(0.0, min(float(fh), ry * fh)))

    def _image_to_widget_rect(self, box: BoundingBox) -> QRectF:
        fw, fh = self._frame_size
        if fw <= 0 or fh <= 0 or self._target_rect.isEmpty():
            return QRectF()
        sx = self._target_rect.width() / fw
        sy = self._target_rect.height() / fh
        return QRectF(
            self._target_rect.left() + box.x1 * sx,
            self._target_rect.top() + box.y1 * sy,
            box.width * sx,
            box.height * sy,
        )

    def _find_observation_at(self, pos: QPointF) -> CowObservation | None:
        img_pt = self._widget_to_image(pos)
        if img_pt is None or self._analysis is None:
            return None
        matches = [
            obs for obs in self._analysis.observations
            if obs.detection.bbox.contains_point(img_pt[0], img_pt[1])
        ]
        if not matches:
            return None
        return min(matches, key=lambda o: o.detection.bbox.area)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        painter.fillRect(self.rect(), QColor("#090F1A"))
        painter.setPen(QPen(QColor("#24334C"), 1))
        painter.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 10, 10)

        if self._pixmap is None:
            painter.setPen(QColor("#64748B"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._placeholder)
            return

        painter.save()
        painter.setClipRect(self.rect().adjusted(4, 4, -4, -4))
        self._target_rect = self._compute_target_rect()
        painter.drawPixmap(self._target_rect.toRect(), self._pixmap)

        # Kayıtlı İzleme Alanı (Watch Zone) çerçevesi (cam göbeği kesikli çizgi)
        if self._watch_zone is not None and self._watch_zone.width >= 8 and self._watch_zone.height >= 8:
            zrect = self._image_to_widget_rect(self._watch_zone)
            painter.fillRect(zrect, QColor(56, 189, 248, 18))
            painter.setPen(QPen(QColor("#38BDF8"), 2, Qt.PenStyle.DashDotLine))
            painter.drawRect(zrect)
            tag_rect = QRectF(zrect.left() + 4, zrect.top() + 4, 96, 20)
            painter.fillRect(tag_rect, QColor(12, 24, 42, 210))
            painter.setPen(QColor("#7DD3FC"))
            painter.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, "İzleme Alanı")

        # Aktif sürükleme veya manuel ROI çerçevesi
        drag_box: BoundingBox | None = None
        if self._drag_start is not None and self._drag_current is not None:
            p1 = self._widget_to_image(self._drag_start)
            p2 = self._widget_to_image(self._drag_current)
            if p1 and p2:
                drag_box = BoundingBox(
                    min(p1[0], p2[0]),
                    min(p1[1], p2[1]),
                    max(p1[0], p2[0]),
                    max(p1[1], p2[1]),
                )

        if drag_box is not None and drag_box.width >= 4 and drag_box.height >= 4:
            rect = self._image_to_widget_rect(drag_box)
            if self._draw_mode == "watch_zone":
                painter.fillRect(rect, QColor(56, 189, 248, 30))
                painter.setPen(QPen(QColor("#38BDF8"), 2, Qt.PenStyle.DashDotLine))
            else:
                painter.fillRect(rect, QColor(16, 185, 129, 32))
                painter.setPen(QPen(QColor("#34D399"), 2, Qt.PenStyle.DashLine))
            painter.drawRect(rect)
        elif self._manual_roi is not None and self._manual_roi.width >= 4 and self._manual_roi.height >= 4:
            rect = self._image_to_widget_rect(self._manual_roi)
            painter.fillRect(rect, QColor(16, 185, 129, 32))
            painter.setPen(QPen(QColor("#34D399"), 2, Qt.PenStyle.DashLine))
            painter.drawRect(rect)
        painter.restore()

        if self._overlay_badge:
            badge = QRectF(14, 14, 178, 26)
            painter.fillRect(badge, QColor(15, 23, 38, 220))
            painter.setPen(QPen(QColor("#F59E0B"), 1))
            painter.drawRoundedRect(badge, 6, 6)
            painter.setPen(QColor("#FDE68A"))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, self._overlay_badge)

        if self._zoom > 1.02:
            pill = QRectF(self.width() - 168, self.height() - 34, 156, 24)
            painter.fillRect(pill, QColor(15, 23, 32, 210))
            painter.setPen(QPen(QColor("#334155"), 1))
            painter.drawRoundedRect(pill, 6, 6)
            painter.setPen(QColor("#CBD5E1"))
            painter.drawText(
                pill,
                Qt.AlignmentFlag.AlignCenter,
                f"%{round(self._zoom * 100)} · Sıfırla: Çift tıkla",
            )

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._pixmap is None:
            return
        delta = event.angleDelta().y()
        if delta > 0:
            self.adjust_zoom(1.18, event.position())
        elif delta < 0:
            self.adjust_zoom(1.0 / 1.18, event.position())
        event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self._pixmap is not None and self._zoom > 1.01:
            self.reset_zoom()
            event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._pixmap is None:
            return
        if event.button() == Qt.MouseButton.RightButton or (
            event.button() == Qt.MouseButton.LeftButton and self._draw_mode == "none" and self._zoom > 1.02
        ):
            self._panning = True
            self._did_pan_move = False
            self._pan_last = event.position()
            if self._zoom > 1.02:
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._draw_mode != "none":
            self._drag_start = event.position()
            self._drag_current = event.position()
            self.update()
            return

        self._emit_click_observation(event.position())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._panning and self._pan_last is not None:
            delta = event.position() - self._pan_last
            if abs(delta.x()) > 3 or abs(delta.y()) > 3:
                self._did_pan_move = True
            if self._zoom > 1.02:
                self._pan_offset += delta
                self._clamp_pan()
                self.update()
            self._pan_last = event.position()
            return

        if self._draw_mode != "none" and self._drag_start is not None:
            self._drag_current = event.position()
            self.update()
            return

        if self._draw_mode == "none" and self._analysis is not None and self._pixmap is not None:
            obs = self._find_observation_at(event.position())
            if obs is not None:
                tid = f"#{obs.track_id}" if obs.track_id is not None else "Sığır"
                tip = (
                    f"{tid} · {obs.posture.label.display_name} (%{obs.posture.confidence * 100:.0f})\n"
                    f"Yatıyor: %{obs.posture.lying_prob * 100:.0f}  |  Ayakta: %{obs.posture.standing_prob * 100:.0f}\n"
                    f"Tespit güveni: %{obs.detection.confidence * 100:.0f}  ·  Sağ tık: Etiketi düzelt"
                )
                self.setCursor(Qt.CursorShape.PointingHandCursor)
                QToolTip.showText(event.globalPosition().toPoint(), tip, self)
                return
            self.setCursor(Qt.CursorShape.OpenHandCursor if self._zoom > 1.02 else Qt.CursorShape.ArrowCursor)
            QToolTip.hideText()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            was_drag = self._did_pan_move
            self._panning = False
            self._pan_last = None
            self.setCursor(Qt.CursorShape.OpenHandCursor if self._zoom > 1.02 else Qt.CursorShape.ArrowCursor)
            if not was_drag:
                if event.button() == Qt.MouseButton.LeftButton:
                    self._emit_click_observation(event.position())
                elif event.button() == Qt.MouseButton.RightButton and self._draw_mode == "none":
                    self._show_correction_menu(event.position(), event.globalPosition().toPoint())
            return

        if self._draw_mode == "none" or self._drag_start is None:
            return
        p1 = self._widget_to_image(self._drag_start)
        p2 = self._widget_to_image(event.position())
        self._drag_start = None
        self._drag_current = None
        if p1 and p2:
            box = BoundingBox(
                min(p1[0], p2[0]),
                min(p1[1], p2[1]),
                max(p1[0], p2[0]),
                max(p1[1], p2[1]),
            )
            if box.width >= 16 and box.height >= 16:
                if self._draw_mode == "watch_zone":
                    self._watch_zone = box
                    self.watch_zone_changed.emit(box)
                else:
                    self._manual_roi = box
                    self.manual_roi_changed.emit(box)
        self.update()

    def _emit_click_observation(self, pos: QPointF) -> None:
        obs = self._find_observation_at(pos)
        self.observation_clicked.emit(obs.track_id if obs is not None else None)

    def _show_correction_menu(self, pos: QPointF, global_pos: QPoint) -> None:
        obs = self._find_observation_at(pos)
        if obs is None:
            return
        self.observation_clicked.emit(obs.track_id)
        tid = f"İnek #{obs.track_id}" if obs.track_id is not None else "Seçili Sığır"
        menu = QMenu(self)
        header = menu.addAction(f"{tid} — Etiketi Düzelt (Geri Bildirim)")
        header.setEnabled(False)
        menu.addSeparator()
        act_lying = menu.addAction("Doğrusu: Yatıyor")
        act_standing = menu.addAction("Doğrusu: Ayakta")
        act_not_cow = menu.addAction("Hatalı Tespit: Sığır Değil")
        chosen = menu.exec(global_pos)
        if chosen == act_lying:
            self.observation_correction_requested.emit(obs, "lying")
        elif chosen == act_standing:
            self.observation_correction_requested.emit(obs, "standing")
        elif chosen == act_not_cow:
            self.observation_correction_requested.emit(obs, "not_cow")

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    path = Path(url.toLocalFile())
                    if MediaAnalysisService.is_supported_media(path):
                        event.acceptProposedAction()
                        return

    def dropEvent(self, event: QDropEvent) -> None:
        for url in event.mimeData().urls():
            if url.isLocalFile():
                path = Path(url.toLocalFile())
                if MediaAnalysisService.is_supported_media(path):
                    self.file_dropped.emit(path)
                    return
