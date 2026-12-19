"""Seçili İnek Kırpım Denetçisi — Yakın kırpım, olasılık çubukları ve tek tıkla geri bildirim düzeltme."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from cattle_vision.domain.models import CowObservation
from cattle_vision.ui.theme import COLORS
from cattle_vision.ui.widgets.media_canvas import bgr_to_qpixmap


class CropInspector(QFrame):
    """Seçilen ineğin yakınlaştırılmış kırpımını, Yatıyor/Ayakta olasılıklarını ve düzeltme düğmelerini gösterir."""

    correction_requested = Signal(object, str)  # CowObservation, corrected_label

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("KpiCard")
        self._observation: CowObservation | None = None
        self._build_ui()
        self.setVisible(False)

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 9, 10, 9)
        outer.setSpacing(7)

        top = QHBoxLayout()
        top.setSpacing(10)

        self._thumb = QLabel()
        self._thumb.setFixedSize(92, 92)
        self._thumb.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._thumb.setStyleSheet(
            "background-color: #090F1A; border: 1px solid #26354D; border-radius: 7px;"
        )
        top.addWidget(self._thumb)

        info = QVBoxLayout()
        info.setSpacing(4)

        head_row = QHBoxLayout()
        self._title_lbl = QLabel("İnek #—")
        self._title_lbl.setStyleSheet("font-size: 13px; font-weight: 700; color: #F8FAFC; background: transparent;")
        self._badge_lbl = QLabel("—")
        self._badge_lbl.setStyleSheet(
            "font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 6px; background: #1E293B;"
        )
        head_row.addWidget(self._title_lbl)
        head_row.addStretch(1)
        head_row.addWidget(self._badge_lbl)
        info.addLayout(head_row)

        self._det_lbl = QLabel("Tespit: —")
        self._det_lbl.setObjectName("MutedLabel")
        self._det_lbl.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
        info.addWidget(self._det_lbl)

        # Yatıyor olasılık çubuğu
        ly_row = QHBoxLayout()
        ly_row.setSpacing(6)
        self._ly_txt = QLabel("Yatıyor %0")
        self._ly_txt.setFixedWidth(78)
        self._ly_txt.setStyleSheet(f"font-size: 11px; color: {COLORS['lying']}; font-weight: 600; background: transparent;")
        self._ly_bar = QProgressBar()
        self._ly_bar.setRange(0, 100)
        self._ly_bar.setFixedHeight(8)
        self._ly_bar.setStyleSheet(
            f"QProgressBar {{ background:#0B1220; border:1px solid #24334C; border-radius:4px; }}"
            f"QProgressBar::chunk {{ background:{COLORS['lying']}; border-radius:3px; }}"
        )
        ly_row.addWidget(self._ly_txt)
        ly_row.addWidget(self._ly_bar, stretch=1)
        info.addLayout(ly_row)

        # Ayakta olasılık çubuğu
        st_row = QHBoxLayout()
        st_row.setSpacing(6)
        self._st_txt = QLabel("Ayakta %0")
        self._st_txt.setFixedWidth(78)
        self._st_txt.setStyleSheet(f"font-size: 11px; color: {COLORS['standing']}; font-weight: 600; background: transparent;")
        self._st_bar = QProgressBar()
        self._st_bar.setRange(0, 100)
        self._st_bar.setFixedHeight(8)
        self._st_bar.setStyleSheet(
            f"QProgressBar {{ background:#0B1220; border:1px solid #24334C; border-radius:4px; }}"
            f"QProgressBar::chunk {{ background:{COLORS['standing']}; border-radius:3px; }}"
        )
        st_row.addWidget(self._st_txt)
        st_row.addWidget(self._st_bar, stretch=1)
        info.addLayout(st_row)

        top.addLayout(info, stretch=1)
        outer.addLayout(top)

        # Hızlı etiket düzeltme (yerel geri bildirim kaydı)
        fb_row = QHBoxLayout()
        fb_row.setSpacing(5)
        fb_lbl = QLabel("Hatalıysa düzelt:")
        fb_lbl.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
        fb_row.addWidget(fb_lbl)

        for lbl_text, code in (("Yatıyor", "lying"), ("Ayakta", "standing"), ("Sığır Değil", "not_cow")):
            btn = QPushButton(lbl_text)
            btn.setObjectName("MicroButton")
            btn.setToolTip(f"Bu gözlemi '{lbl_text}' olarak yerel geri bildirim veri setine kaydet")
            btn.clicked.connect(lambda _c=False, c=code: self._emit_correction(c))
            fb_row.addWidget(btn)
        outer.addLayout(fb_row)

    def show_observation(self, obs: CowObservation | None, crop_bgr: np.ndarray | None) -> None:
        self._observation = obs
        if obs is None:
            self.setVisible(False)
            return

        tid = f"İnek #{obs.track_id}" if obs.track_id is not None else "Seçili Sığır"
        self._title_lbl.setText(tid)

        color = obs.posture.label.color_hex
        self._badge_lbl.setText(f"{obs.posture.label.display_name} · %{obs.posture.confidence * 100:.0f}")
        self._badge_lbl.setStyleSheet(
            f"font-size: 11px; font-weight: 700; padding: 2px 7px; border-radius: 6px; "
            f"color: {color}; background-color: #0E1726; border: 1px solid {color};"
        )

        box = obs.detection.bbox
        src_tag = "Manuel" if obs.detection.is_manual else f"%{obs.detection.confidence * 100:.0f}"
        self._det_lbl.setText(f"Tespit: {src_tag}  ·  Kutu: {int(box.width)}×{int(box.height)} px")

        ly_pct = int(round(obs.posture.lying_prob * 100))
        st_pct = int(round(obs.posture.standing_prob * 100))
        self._ly_txt.setText(f"Yatıyor %{ly_pct}")
        self._ly_bar.setValue(ly_pct)
        self._st_txt.setText(f"Ayakta %{st_pct}")
        self._st_bar.setValue(st_pct)

        if crop_bgr is not None and crop_bgr.size > 0:
            pix = bgr_to_qpixmap(crop_bgr).scaled(
                88,
                88,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self._thumb.setPixmap(pix)
        else:
            self._thumb.clear()

        self.setVisible(True)

    def _emit_correction(self, corrected_label: str) -> None:
        if self._observation is not None:
            self.correction_requested.emit(self._observation, corrected_label)
