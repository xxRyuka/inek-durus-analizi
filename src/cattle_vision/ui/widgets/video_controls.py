"""Uygulama içi video oynatma, kare gezintisi ve hız kontrol çubuğu."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QSlider, QWidget


def format_timestamp(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    minutes, rem = divmod(sec, 60)
    return f"{minutes:02d}:{rem:02d}"


class VideoControls(QWidget):
    play_toggled = Signal(bool)
    frame_selected = Signal(int)
    step_requested = Signal(int)
    speed_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._playing = False
        self._total_steps = 0
        self._duration_sec = 0.0

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(8)

        self._prev_btn = QPushButton("◀")
        self._prev_btn.setObjectName("IconButton")
        self._prev_btn.setFixedWidth(36)
        self._prev_btn.setToolTip("Önceki analiz karesi")
        self._prev_btn.clicked.connect(lambda: self.step_requested.emit(-1))

        self._play_btn = QPushButton("▶ Oynat")
        self._play_btn.setObjectName("IconButton")
        self._play_btn.setFixedWidth(96)
        self._play_btn.clicked.connect(self._on_play_clicked)

        self._next_btn = QPushButton("▶")
        self._next_btn.setObjectName("IconButton")
        self._next_btn.setFixedWidth(36)
        self._next_btn.setToolTip("Sonraki analiz karesi")
        self._next_btn.clicked.connect(lambda: self.step_requested.emit(1))

        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setMinimum(0)
        self._slider.setMaximum(0)
        self._slider.valueChanged.connect(self._on_slider_moved)

        self._time_label = QLabel("00:00 / 00:00")
        self._time_label.setObjectName("MutedLabel")
        self._time_label.setMinimumWidth(92)
        self._time_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self._speed = QComboBox()
        self._speed.addItems(["0.5x", "1x", "2x"])
        self._speed.setCurrentIndex(1)
        self._speed.setFixedWidth(68)
        self._speed.currentTextChanged.connect(self._on_speed_text)

        layout.addWidget(self._prev_btn)
        layout.addWidget(self._play_btn)
        layout.addWidget(self._next_btn)
        layout.addWidget(self._slider, stretch=1)
        layout.addWidget(self._time_label)
        layout.addWidget(self._speed)

    def configure(self, total_steps: int, duration_sec: float) -> None:
        self._total_steps = max(0, total_steps)
        self._duration_sec = max(0.0, duration_sec)
        self._slider.blockSignals(True)
        self._slider.setMaximum(max(0, self._total_steps - 1))
        self._slider.setValue(0)
        self._slider.blockSignals(False)
        self.set_playing(False)
        self.update_position(0, 0.0)

    def set_playing(self, playing: bool) -> None:
        self._playing = playing
        self._play_btn.setText("⏸ Duraklat" if playing else "▶ Oynat")

    def update_position(self, step_index: int, timestamp_sec: float) -> None:
        self._slider.blockSignals(True)
        self._slider.setValue(max(0, min(step_index, self._slider.maximum())))
        self._slider.blockSignals(False)
        self._time_label.setText(f"{format_timestamp(timestamp_sec)} / {format_timestamp(self._duration_sec)}")

    def _on_play_clicked(self) -> None:
        self.set_playing(not self._playing)
        self.play_toggled.emit(self._playing)

    def _on_slider_moved(self, value: int) -> None:
        self.frame_selected.emit(value)

    def _on_speed_text(self, text: str) -> None:
        try:
            self.speed_changed.emit(float(text.rstrip("x")))
        except ValueError:
            pass
