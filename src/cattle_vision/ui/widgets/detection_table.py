"""Tespit edilen anlık sığırlar ve video takip özeti tabloları."""

from __future__ import annotations

from typing import Sequence

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget, QTableWidgetItem, QWidget

from cattle_vision.domain.models import CowObservation, TrackSummary


class ObservationTable(QTableWidget):
    """Mevcut karede tespit edilen tüm sığırları listeler; tıklanınca ID yayar."""

    track_selected = Signal(object)  # int | None

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(0, 4, parent)
        self.setHorizontalHeaderLabels(["ID", "Duruş", "Güven", "Olasılık (Y/A)"])
        self.setAlternatingRowColors(True)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.itemSelectionChanged.connect(self._on_selection_changed)
        self._row_track_ids: list[int | None] = []

    def set_observations(self, observations: Sequence[CowObservation]) -> None:
        self.blockSignals(True)
        self.setRowCount(0)
        self._row_track_ids.clear()

        for idx, obs in enumerate(observations):
            row = self.rowCount()
            self.insertRow(row)
            tid = obs.track_id
            self._row_track_ids.append(tid)

            id_item = QTableWidgetItem(f"#{tid}" if tid is not None else f"#{idx + 1}")
            id_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            posture_item = QTableWidgetItem(obs.posture.label.display_name)
            posture_item.setForeground(QColor(obs.posture.label.color_hex))

            conf_item = QTableWidgetItem(f"%{obs.posture.confidence * 100:.0f}")
            conf_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            prob_text = f"%{obs.posture.lying_prob * 100:.0f} / %{obs.posture.standing_prob * 100:.0f}"
            prob_item = QTableWidgetItem(prob_text)
            prob_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            self.setItem(row, 0, id_item)
            self.setItem(row, 1, posture_item)
            self.setItem(row, 2, conf_item)
            self.setItem(row, 3, prob_item)
        self.blockSignals(False)

    def select_track(self, track_id: int | None) -> None:
        self.blockSignals(True)
        self.clearSelection()
        if track_id is not None and track_id in self._row_track_ids:
            row = self._row_track_ids.index(track_id)
            self.selectRow(row)
        self.blockSignals(False)

    def _on_selection_changed(self) -> None:
        rows = self.selectionModel().selectedRows()
        if not rows:
            self.track_selected.emit(None)
            return
        idx = rows[0].row()
        tid = self._row_track_ids[idx] if 0 <= idx < len(self._row_track_ids) else None
        self.track_selected.emit(tid)


class TrackSummaryTable(QTableWidget):
    """Video boyunca takip edilen her ineğin baskın duruşunu, süresini ve geçiş sayısını listeler."""

    track_selected = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(0, 5, parent)
        self.setHorizontalHeaderLabels(["ID", "Baskın", "Süre", "Yatıyor", "Geçiş"])
        self.setAlternatingRowColors(True)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.verticalHeader().setVisible(False)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.itemSelectionChanged.connect(self._on_selection_changed)
        self._track_ids: list[int] = []

    def set_summaries(self, summaries: Sequence[TrackSummary]) -> None:
        self.blockSignals(True)
        self.setRowCount(0)
        self._track_ids.clear()

        for item in summaries:
            row = self.rowCount()
            self.insertRow(row)
            self._track_ids.append(item.track_id)

            id_cell = QTableWidgetItem(f"#{item.track_id}")
            id_cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            dom_cell = QTableWidgetItem(item.dominant_posture.display_name)
            dom_cell.setForeground(QColor(item.dominant_posture.color_hex))

            dur_cell = QTableWidgetItem(f"{item.duration_sec:.1f}s")
            dur_cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            ly_cell = QTableWidgetItem(f"%{item.lying_ratio * 100:.0f}")
            ly_cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            tr_cell = QTableWidgetItem(str(item.transitions))
            tr_cell.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            self.setItem(row, 0, id_cell)
            self.setItem(row, 1, dom_cell)
            self.setItem(row, 2, dur_cell)
            self.setItem(row, 3, ly_cell)
            self.setItem(row, 4, tr_cell)
        self.blockSignals(False)

    def _on_selection_changed(self) -> None:
        rows = self.selectionModel().selectedRows()
        if not rows:
            self.track_selected.emit(None)
            return
        idx = rows[0].row()
        if 0 <= idx < len(self._track_ids):
            self.track_selected.emit(self._track_ids[idx])
