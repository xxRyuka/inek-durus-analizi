"""Toplu Analiz ekranı — Sürükle-bırak, özet KPI şeridi, işaretli çıktı klasörü ve CSV dışa aktarımı."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cattle_vision.application.services import MediaAnalysisService
from cattle_vision.domain.events import AnalysisProgress
from cattle_vision.domain.models import MediaAnalysisReport
from cattle_vision.ui.theme import COLORS
from cattle_vision.ui.workers import BatchAnalysisWorker


class _BatchKpi(QFrame):
    def __init__(self, title: str, accent: str) -> None:
        super().__init__()
        self.setObjectName("KpiCard")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(2)
        t = QLabel(title)
        t.setStyleSheet(f"color: {accent}; font-size: 11px; font-weight: 700; background: transparent;")
        self._val = QLabel("—")
        self._val.setStyleSheet("color: #F8FAFC; font-size: 18px; font-weight: 700; background: transparent;")
        lay.addWidget(t)
        lay.addWidget(self._val)

    def set_value(self, text: str) -> None:
        self._val.setText(text)


class BatchView(QWidget):
    """Klasör veya çoklu dosya sürükle-bırak kuyruğu ile toplu sürü duruş analizi."""

    open_in_studio = Signal(Path, object)  # path, cached MediaAnalysisReport | None
    toast_requested = Signal(str, str)

    def __init__(self, service: MediaAnalysisService, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self._service = service
        self._files: list[Path] = []
        self._reports: list[MediaAnalysisReport] = []
        self._reports_by_path: dict[Path, MediaAnalysisReport] = {}
        self._worker: BatchAnalysisWorker | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 14, 20, 14)
        root.setSpacing(10)

        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        title = QLabel("Toplu Analiz")
        title.setObjectName("PageTitle")
        sub = QLabel(
            "Fotoğraf, video veya klasörleri buraya sürükleyip bırakın; tamamlanan satıra çift tıklayarak Stüdyo'da inceleyin."
        )
        sub.setObjectName("MutedLabel")
        title_box.addWidget(title)
        title_box.addWidget(sub)
        root.addLayout(title_box)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)
        self._add_files_btn = QPushButton("Dosya Ekle")
        self._add_files_btn.clicked.connect(self._add_files)
        self._add_folder_btn = QPushButton("Klasör Ekle")
        self._add_folder_btn.clicked.connect(self._add_folder)
        self._clear_btn = QPushButton("Temizle")
        self._clear_btn.clicked.connect(self._clear_queue)
        self._save_annotated_chk = QCheckBox("İşaretli PNG/MP4 çıktıları kaydet")
        self._run_btn = QPushButton("Toplu Analizi Başlat")
        self._run_btn.setObjectName("PrimaryButton")
        self._run_btn.setEnabled(False)
        self._run_btn.clicked.connect(self._start_batch)
        self._stop_btn = QPushButton("Durdur")
        self._stop_btn.setObjectName("DangerButton")
        self._stop_btn.setVisible(False)
        self._stop_btn.clicked.connect(self._stop_batch)
        self._csv_btn = QPushButton("Özet CSV Kaydet")
        self._csv_btn.setEnabled(False)
        self._csv_btn.clicked.connect(self._export_csv)

        toolbar.addWidget(self._add_files_btn)
        toolbar.addWidget(self._add_folder_btn)
        toolbar.addWidget(self._clear_btn)
        toolbar.addWidget(self._save_annotated_chk)
        toolbar.addStretch(1)
        toolbar.addWidget(self._run_btn)
        toolbar.addWidget(self._stop_btn)
        toolbar.addWidget(self._csv_btn)
        root.addLayout(toolbar)

        # Özet KPI şeridi
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        self._kpi_files = _BatchKpi("TAMAMLANAN DOSYA", "#E2E8F0")
        self._kpi_cows = _BatchKpi("TOPLAM SIĞIR GÖZLEMİ", "#E2E8F0")
        self._kpi_standing = _BatchKpi("GENEL AYAKTA", COLORS["standing"])
        self._kpi_lying = _BatchKpi("GENEL YATIYOR", COLORS["lying"])
        for tile in (self._kpi_files, self._kpi_cows, self._kpi_standing, self._kpi_lying):
            kpi_row.addWidget(tile)
        root.addLayout(kpi_row)

        card = QFrame()
        card.setObjectName("Card")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 12, 12, 12)
        card_layout.setSpacing(10)

        self._table = QTableWidget(0, 7)
        self._table.setHorizontalHeaderLabels(
            ["Dosya", "Tür", "Durum", "Sığır (Maks)", "Ayakta", "Yatıyor", "Belirsiz"]
        )
        self._table.setAlternatingRowColors(True)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._table.verticalHeader().setVisible(False)
        self._table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self._table.cellDoubleClicked.connect(self._on_row_double_clicked)
        card_layout.addWidget(self._table, stretch=1)

        footer = QHBoxLayout()
        self._status = QLabel("Kuyruk boş · Dosya veya klasör sürükleyip bırakabilirsiniz.")
        self._status.setObjectName("MutedLabel")
        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setFixedWidth(220)
        footer.addWidget(self._status, stretch=1)
        footer.addWidget(self._progress)
        card_layout.addLayout(footer)

        root.addWidget(card, stretch=1)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        if self._worker and self._worker.isRunning():
            return
        collected: list[Path] = []
        for url in event.mimeData().urls():
            if not url.isLocalFile():
                continue
            p = Path(url.toLocalFile())
            if p.is_dir():
                collected.extend(sorted(c for c in p.iterdir() if c.is_file() and self._service.is_supported_media(c)))
            elif p.is_file() and self._service.is_supported_media(p):
                collected.append(p)
        if collected:
            self._enqueue(collected)

    def _add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Medya Dosyaları Seç",
            "",
            "Medya Dosyaları (*.jpg *.jpeg *.png *.bmp *.webp *.mp4 *.mov *.avi *.mkv *.webm)",
        )
        self._enqueue([Path(p) for p in paths])

    def _add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Medya Klasörü Seç")
        if not folder:
            return
        found = sorted(
            p for p in Path(folder).iterdir() if p.is_file() and self._service.is_supported_media(p)
        )
        self._enqueue(found)

    def _enqueue(self, candidates: list[Path]) -> None:
        existing = {p.resolve() for p in self._files}
        added = 0
        for p in candidates:
            if not self._service.is_supported_media(p):
                continue
            if p.resolve() in existing:
                continue
            existing.add(p.resolve())
            self._files.append(p)
            row = self._table.rowCount()
            self._table.insertRow(row)
            kind = "Video" if self._service.is_video_file(p) else "Fotoğraf"
            for col, text in enumerate((p.name, kind, "Bekliyor", "—", "—", "—", "—")):
                item = QTableWidgetItem(text)
                if col >= 1:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self._table.setItem(row, col, item)
            added += 1

        self._run_btn.setEnabled(bool(self._files))
        self._status.setText(f"{len(self._files)} dosya kuyrukta ({added} yeni eklendi).")

    def _clear_queue(self) -> None:
        if self._worker and self._worker.isRunning():
            return
        self._files.clear()
        self._reports.clear()
        self._reports_by_path.clear()
        self._table.setRowCount(0)
        self._progress.setValue(0)
        self._run_btn.setEnabled(False)
        self._csv_btn.setEnabled(False)
        for tile in (self._kpi_files, self._kpi_cows, self._kpi_standing, self._kpi_lying):
            tile.set_value("—")
        self._status.setText("Kuyruk temizlendi.")

    def _start_batch(self) -> None:
        if not self._files or (self._worker and self._worker.isRunning()):
            return

        output_dir: Path | None = None
        if self._save_annotated_chk.isChecked():
            chosen = QFileDialog.getExistingDirectory(self, "İşaretli Çıktı Klasörü Seç")
            if not chosen:
                return
            output_dir = Path(chosen)

        self._reports.clear()
        self._reports_by_path.clear()
        self._refresh_kpis()
        for row in range(self._table.rowCount()):
            self._table.item(row, 2).setText("Bekliyor")
        self._set_busy(True)

        worker = BatchAnalysisWorker(self._service, self._files, output_dir=output_dir)
        worker.progress.connect(self._on_progress)
        worker.item_completed.connect(self._on_item_done)
        worker.finished_ok.connect(self._on_finished)
        worker.cancelled.connect(self._on_cancelled)
        worker.failed.connect(self._on_failed)
        self._worker = worker
        worker.start()

    def _stop_batch(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.request_cancel()
            self._stop_btn.setEnabled(False)
            self._status.setText("Durduruluyor…")

    def _on_progress(self, prog: AnalysisProgress) -> None:
        self._progress.setValue(int(prog.percent))
        self._status.setText(prog.message)

    def _on_item_done(self, row: int, report: MediaAnalysisReport) -> None:
        self._reports.append(report)
        if 0 <= row < len(self._files):
            self._reports_by_path[self._files[row].resolve()] = report
        values = (
            "Tamamlandı",
            str(report.peak_cow_count),
            f"{report.total_standing_observations} (%{report.standing_ratio * 100:.0f})",
            f"{report.total_lying_observations} (%{report.lying_ratio * 100:.0f})",
            str(report.total_uncertain_observations),
        )
        for offset, text in enumerate(values, start=2):
            item = QTableWidgetItem(text)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self._table.setItem(row, offset, item)
        self._refresh_kpis()

    def _refresh_kpis(self) -> None:
        done = len(self._reports)
        total_obs = sum(r.total_observations for r in self._reports)
        st = sum(r.total_standing_observations for r in self._reports)
        ly = sum(r.total_lying_observations for r in self._reports)
        self._kpi_files.set_value(f"{done} / {len(self._files)}")
        self._kpi_cows.set_value(str(total_obs))
        self._kpi_standing.set_value(f"%{st / total_obs * 100:.0f}" if total_obs else "—")
        self._kpi_lying.set_value(f"%{ly / total_obs * 100:.0f}" if total_obs else "—")

    def _on_finished(self, reports: list[MediaAnalysisReport]) -> None:
        self._set_busy(False)
        self._reports = reports
        self._refresh_kpis()
        self._csv_btn.setEnabled(bool(reports))
        msg = f"Toplu analiz tamamlandı: {len(reports)} dosya işlendi."
        self._status.setText(msg)
        self.toast_requested.emit(msg, "success")

    def _on_cancelled(self) -> None:
        self._set_busy(False)
        self._csv_btn.setEnabled(bool(self._reports))
        self._status.setText(f"İptal edildi ({len(self._reports)} dosya tamamlandı).")

    def _on_failed(self, error: str) -> None:
        self._set_busy(False)
        self._status.setText(f"Hata: {error}")
        QMessageBox.warning(self, "Toplu Analiz Hatası", error)

    def _on_row_double_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._files):
            p = self._files[row]
            cached = self._reports_by_path.get(p.resolve())
            self.open_in_studio.emit(p, cached)

    def _export_csv(self) -> None:
        if not self._reports:
            return
        dst, _ = QFileDialog.getSaveFileName(
            self, "Toplu Özet CSV Kaydet", "suru_toplu_analiz.csv", "CSV Dosyası (*.csv)"
        )
        if dst:
            self._service.export_batch_csv(self._reports, Path(dst))
            msg = f"CSV kaydedildi: {Path(dst).name}"
            self._status.setText(msg)
            self.toast_requested.emit(msg, "success")

    def _set_busy(self, busy: bool) -> None:
        self._add_files_btn.setEnabled(not busy)
        self._add_folder_btn.setEnabled(not busy)
        self._clear_btn.setEnabled(not busy)
        self._save_annotated_chk.setEnabled(not busy)
        self._run_btn.setEnabled(not busy and bool(self._files))
        self._stop_btn.setVisible(busy)
        self._stop_btn.setEnabled(True)
        if not busy:
            self._worker = None

    def shutdown(self) -> None:
        if self._worker and self._worker.isRunning():
            self._worker.request_cancel()
            self._worker.wait(3000)
